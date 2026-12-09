"""Learned phase model: draws a phase map for a magnitude image and a scanner condition (conditional flow
matching, used to make the phase banks of the PS and PSC models)."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# Condition vector layout (19 values):
#   [0]      gradient echo (1) or spin echo (0)
#   [1:3]    field < 1 T, field > 2 T (1.5 T = both 0)
#   [3:6]    anatomy: brain, msk, body
#   [6:14]   dataset, one-hot (8 channels; the last three are never set here)
#   [14:19]  contrast t1, t2, pd, flair, and fat saturation
DATASETS = ["fastmri_brain", "fastmri_knee", "fastmri_prostate", "m4raw", "m4raw_abdomen"]
CONTRASTS = ["t1", "t2", "pd", "flair"]
N_COND = 6 + 8 + len(CONTRASTS) + 1
LOG101 = math.log(101.0)
WIDTH, MULTS = 48, (1, 2, 4, 8)
GUIDANCE, STEPS = 1.75, 32


def cond_vector(rec: dict) -> list[float]:
    """Condition record {"gre", "field", "anat", "dataset", "con", "fs"} -> list of N_COND floats."""
    field = rec["field"]
    v = [float(rec["gre"]), float(field < 1.0), float(field > 2.0),
         float(rec["anat"] == "brain"), float(rec["anat"] == "msk"), float(rec["anat"] == "body")]
    v += [float(rec["dataset"] == d) for d in DATASETS] + [0.0, 0.0, 0.0]
    v += [float(rec.get("con") == c) for c in CONTRASTS] + [float(rec.get("fs", 0) or 0)]
    return v


def mag_channels(mag: torch.Tensor) -> torch.Tensor:
    """(B, H, W) magnitude in SNR units -> (B, 2, H, W): log SNR and shape (|x| / its 99.5th percentile)."""
    q = torch.quantile(mag.flatten(1), 0.995, dim=1).clamp_min(1e-3)[:, None, None]
    return torch.stack([torch.log1p(mag) / LOG101, (mag / q).clamp(0, 2)], 1)


def _gn(c):
    return nn.GroupNorm(min(8, c), c)


class Block(nn.Module):
    """Residual block with a scale / shift from the time embedding."""

    def __init__(self, cin, cout, temb):
        super().__init__()
        self.n1, self.c1 = _gn(cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.n2, self.c2 = _gn(cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.t = nn.Linear(temb, 2 * cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, t):
        h = self.n2(self.c1(F.silu(self.n1(x))))
        s, b = self.t(t)[:, :, None, None].chunk(2, 1)
        h = self.c2(F.silu(h * (1 + s) + b))
        return h + self.skip(x)


class UNet(nn.Module):
    """in_ch -> out_ch, widths c * mults, two blocks per level, sinusoidal embedding of t in [0, 1]."""

    def __init__(self, in_ch, out_ch, c, mults, temb=64):
        super().__init__()
        self.temb = temb
        self.tmlp = nn.Sequential(nn.Linear(temb, 4 * temb), nn.SiLU(), nn.Linear(4 * temb, temb))
        ch = [c * m for m in mults]
        self.inp = nn.Conv2d(in_ch, ch[0], 3, padding=1)
        self.down = nn.ModuleList()
        prev = ch[0]
        for cc in ch:
            self.down.append(nn.ModuleList([Block(prev, cc, temb), Block(cc, cc, temb)]))
            prev = cc
        self.mid = nn.ModuleList([Block(prev, prev, temb), Block(prev, prev, temb)])
        self.up = nn.ModuleList()
        for cc in reversed(ch):
            self.up.append(nn.ModuleList([Block(prev + cc, cc, temb), Block(cc, cc, temb)]))
            prev = cc
        self.out = nn.Sequential(_gn(prev), nn.SiLU(), nn.Conv2d(prev, out_ch, 3, padding=1))

    def embed(self, t):
        half = self.temb // 2
        f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        e = t[:, None] * 1000 * f[None]
        return self.tmlp(torch.cat([e.sin(), e.cos()], 1))

    def forward(self, x, t):
        te = self.embed(t)
        h = self.inp(x)
        skips = []
        for i, (b1, b2) in enumerate(self.down):
            h = b2(b1(h, te), te)
            skips.append(h)
            if i < len(self.down) - 1:
                h = F.avg_pool2d(h, 2)
        for b in self.mid:
            h = b(h, te)
        for b1, b2 in self.up:
            s = skips.pop()
            if h.shape[-1] != s.shape[-1]:
                h = F.interpolate(h, size=s.shape[-2:], mode="nearest")
            h = b2(b1(torch.cat([h, s], 1), te), te)
        return self.out(h)


class PhaseModel(nn.Module):
    def __init__(self):
        super().__init__()
        # input: 2 magnitude channels, N_COND condition channels, 2 phasor state channels
        self.net = UNet(2 + N_COND + 2, 2, WIDTH, MULTS)

    @classmethod
    def from_file(cls, path, device="cuda") -> "PhaseModel":
        m = cls()
        m.net.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        return m.to(device).eval().requires_grad_(False)

    def _inp(self, c2, sv, xt):
        h, w = c2.shape[-2:]
        return torch.cat([c2, sv[:, :, None, None].expand(-1, -1, h, w), xt], 1)

    @torch.no_grad()
    def sample(self, mag, cond):
        """mag (B, H, W) in SNR units, cond (B, N_COND) -> phase (B, H, W) in radians."""
        net, dev = self.net, mag.device
        c = mag_channels(mag)
        sv = torch.as_tensor(cond, dtype=torch.float32, device=dev)
        x = torch.randn(c.shape[0], 2, *c.shape[-2:], device=dev)

        def vel(x, t):
            s = torch.full((c.shape[0],), t, device=dev)
            v = net(self._inp(c, sv, x), s)
            # unconditional branch: every channel blanked except the gradient echo flag
            su = torch.cat([sv[:, :1], torch.zeros_like(sv[:, 1:])], 1)
            vu = net(self._inp(c, su, x), s)
            return vu + GUIDANCE * (v - vu)

        for i in range(STEPS):                     # Heun, the last step plain Euler
            t0, t1 = i / STEPS, (i + 1) / STEPS
            v0 = vel(x, t0)
            xe = x + (t1 - t0) * v0
            x = x + (t1 - t0) * 0.5 * (v0 + vel(xe, t1)) if i < STEPS - 1 else xe
        return torch.atan2(x[:, 0], x[:, 1])        # phasor (sin, cos) -> angle
