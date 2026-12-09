"""The denoising network: 3x3 conv, a two-level HRNet of local and global attention cells, 3x3 conv, and
the input image added back. in_ch = 1 (image) or 3 (image and two guides)."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

WIDTH, HEADS, PATCH, WINDOW, MAX_GRID = 96, 16, 4, 16, 32
MULTIPLE = 32                                  # the window at the lower level (16 px at half resolution)


def conv3x3(c_in: int, c_out: int) -> nn.Conv2d:
    return nn.Conv2d(c_in, c_out, 3, 1, 1, padding_mode="reflect")


def pad_to_multiple(x: torch.Tensor, m: int) -> torch.Tensor:
    """Reflect-pad the bottom and right so H and W divide by m."""
    ph, pw = (-x.shape[-2]) % m, (-x.shape[-1]) % m
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect" if (ph < x.shape[-2] and pw < x.shape[-1]) else "replicate")
    return x


class RelativePositionBias(nn.Module):
    """A learned bias per head for the (dy, dx) between two tokens on a grid of up to max_h x max_w tokens."""

    def __init__(self, heads: int, max_h: int, max_w: int):
        super().__init__()
        self.max_h, self.max_w = max_h, max_w
        self.table = nn.Parameter(torch.zeros((2 * max_h - 1) * (2 * max_w - 1), heads))
        nn.init.trunc_normal_(self.table, std=0.02)
        self._index: dict[tuple[int, int], torch.Tensor] = {}

    def forward(self, h: int, w: int) -> torch.Tensor:
        """(1, heads, h*w, h*w), added to the attention logits."""
        idx = self._index.get((h, w))
        if idx is None or idx.device != self.table.device:
            if h > self.max_h or w > self.max_w:
                raise ValueError(f"a grid of {h} x {w} windows is larger than {self.max_h} x {self.max_w}")
            coords = torch.stack(torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")).flatten(1)
            rel = (coords[:, :, None] - coords[:, None, :]).permute(1, 2, 0)
            rel = rel + torch.tensor([self.max_h - 1, self.max_w - 1])
            idx = (rel[..., 0] * (2 * self.max_w - 1) + rel[..., 1]).to(self.table.device)
            self._index[(h, w)] = idx
        n = h * w
        return self.table[idx.reshape(-1)].reshape(n, n, -1).permute(2, 0, 1).unsqueeze(0)


class Attention(nn.Module):
    """Local (within each window) or global (across windows) attention over 4 x 4-pixel tokens."""

    def __init__(self, c: int, kind: str):
        super().__init__()
        self.kind, self.n = kind, WINDOW // PATCH
        self.q, self.k, self.v, self.out = conv3x3(c, c), conv3x3(c, c), conv3x3(c, c), conv3x3(c, c)
        grid = (self.n, self.n) if kind == "local" else (MAX_GRID, MAX_GRID)
        self.bias = RelativePositionBias(HEADS, *grid)
        self.logit_scale = nn.Parameter(torch.full((HEADS, 1, 1), math.log(10.0)))

    def group(self, t: torch.Tensor) -> torch.Tensor:
        """(B, C, H, W) -> (groups, heads, tokens, values per token)."""
        b, c, h, w = t.shape
        nh, nw, n, p = h // WINDOW, w // WINDOW, self.n, PATCH
        t = t.view(b, HEADS, c // HEADS, nh, n, p, nw, n, p)          # b g d nh wh ph nw ww pw
        if self.kind == "local":                                      # (b nh nw) g (wh ww) (d ph pw)
            return t.permute(0, 3, 6, 1, 4, 7, 2, 5, 8).reshape(b * nh * nw, HEADS, n * n, -1)
        return t.permute(0, 4, 7, 1, 3, 6, 2, 5, 8).reshape(b * n * n, HEADS, nh * nw, -1)   # (b wh ww) g (nh nw) (...)

    def ungroup(self, t: torch.Tensor, b: int, c: int, h: int, w: int) -> torch.Tensor:
        nh, nw, n, p = h // WINDOW, w // WINDOW, self.n, PATCH
        if self.kind == "local":
            t = t.view(b, nh, nw, HEADS, n, n, c // HEADS, p, p).permute(0, 3, 6, 1, 4, 7, 2, 5, 8)
        else:
            t = t.view(b, n, n, HEADS, nh, nw, c // HEADS, p, p).permute(0, 3, 6, 4, 1, 7, 5, 2, 8)
        return t.reshape(b, c, h, w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0, w0 = x.shape[-2:]
        x = pad_to_multiple(x, WINDOW)
        b, c, h, w = x.shape
        q, k, v = self.group(self.q(x)), self.group(self.k(x)), self.group(self.v(x))
        bias = self.bias(self.n, self.n) if self.kind == "local" else self.bias(h // WINDOW, w // WINDOW)
        q = F.normalize(q, dim=-1) * torch.clamp(self.logit_scale, max=math.log(100.0)).exp().to(q.dtype)
        y = F.scaled_dot_product_attention(q, F.normalize(k, dim=-1), v, attn_mask=bias.to(q.dtype), scale=1.0)
        return self.out(self.ungroup(y, b, c, h, w))[..., :h0, :w0]


class Cell(nn.Module):
    def __init__(self, c: int, kind: str):
        super().__init__()
        self.norm1 = nn.GroupNorm(1, c)
        self.layer = Attention(c, kind)
        self.norm2 = nn.GroupNorm(1, c)
        self.mixer = nn.Sequential(conv3x3(c, 4 * c), nn.PReLU(num_parameters=1, init=0.25), conv3x3(4 * c, c))

    def forward(self, x):
        x = x + self.layer(self.norm1(x))
        return x + self.mixer(self.norm2(x))


class Block(nn.Module):
    """A local attention cell, then a global attention cell."""

    def __init__(self, c: int):
        super().__init__()
        self.cells = nn.Sequential(Cell(c, "local"), Cell(c, "global"))

    def forward(self, x):
        return self.cells(x)


class DownSample(nn.Module):
    """2x2 space-to-depth, then a 1x1 convolution."""

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv2d(4 * c_in, c_out, 1)])

    def forward(self, x):
        return self.convs[0](F.pixel_unshuffle(x, 2))


class UpSample(nn.Module):
    """x2 bilinear, then a 3x3 convolution."""

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.convs = nn.ModuleList([conv3x3(c_in, c_out)])

    def forward(self, x):
        return self.convs[0](F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False))


class HRNet(nn.Module):
    """A full- and a half-resolution stream that exchange features before the output; 3 x width channels out."""

    def __init__(self, c: int):
        super().__init__()
        self.B00, self.B01 = Block(c), Block(c)
        self.down_00_11 = DownSample(c, 2 * c)
        self.B11 = Block(2 * c)
        self.up_1_0 = UpSample(2 * c, c)
        self.down_0_1 = DownSample(c, 2 * c)
        self.out0, self.out1 = Block(c), Block(2 * c)
        self.up_1 = UpSample(2 * c, 2 * c)

    def forward(self, x):
        x00 = self.B00(x)
        x01 = self.B01(x00)
        x11 = self.B11(self.down_00_11(x00))
        y0 = x01 + self.up_1_0(x11)
        y1 = x11 + self.down_0_1(x01)
        return torch.cat((self.out0(y0), self.up_1(self.out1(y1))), dim=1)


class Net(nn.Module):
    def __init__(self, in_ch: int):
        super().__init__()
        self.pre = conv3x3(in_ch, WIDTH)
        self.backbone = HRNet(WIDTH)
        self.post = conv3x3(3 * WIDTH, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0, w0 = x.shape[-2:]
        h = self.pre(pad_to_multiple(x, MULTIPLE))
        y = self.backbone(h)
        y = torch.cat((y[:, :WIDTH] + h, y[:, WIDTH:]), dim=1)
        return x[:, :1] + self.post(y)[..., :h0, :w0]
