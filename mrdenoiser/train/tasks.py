"""Photo steps: clean photographs -> noisy input and target in SNR units, on the GPU."""
from __future__ import annotations

import math

import torch

SNR = (6.0, 40.0)
GUIDE_SHIFT = 1.5      # largest shift of a synthetic guide, px (registration error)
GUIDE_DROP = 0.4       # probability that a guide is left out (zeros)


def sigma_for(y: torch.Tensor, snr: torch.Tensor) -> torch.Tensor:
    """The noise std for a target SNR: (90th percentile of the image above 0.1) / SNR."""
    out = []
    for i in range(y.shape[0]):
        v = y[i][y[i] > 0.1]
        if v.numel() < 16:
            v = y[i].flatten()
        out.append(torch.quantile(v.float(), 0.9) / snr[i])
    return torch.stack(out).clamp_min(1e-3)


def noisy(y: torch.Tensor) -> dict:
    """Magnitude (B, 1, p, p), optionally with a phase map as a second plane -> complex image + white noise at a
    random SNR: x, t (B, 2, p, p) in SNR units and the noise std s (B,)."""
    b, dev, p = y.shape[0], y.device, y.shape[-1]
    phase = None
    if y.shape[1] == 2:
        y, phase = y[:, :1], y[:, 1:]
    snr = torch.exp(torch.empty(b, device=dev).uniform_(math.log(SNR[0]), math.log(SNR[1])))
    s = sigma_for(y, snr)
    sv = s.view(-1, 1, 1, 1)
    c0 = torch.polar(y, phase if phase is not None else torch.zeros_like(y))
    c1 = c0 + torch.view_as_complex(torch.randn(b, 1, p, p, 2, device=dev)) * sv
    as2 = lambda z: torch.view_as_real(z[:, 0]).permute(0, 3, 1, 2).contiguous()
    return {"x": as2(c1 / sv), "t": as2(c0 / sv), "s": s}


def pick_plane(n: int, plane: str, device) -> torch.Tensor:
    """Which plane each example uses: 0 (real) always, or 0/1 at random (plane == "random")."""
    if plane == "random":
        return torch.randint(0, 2, (n,), device=device)
    return torch.zeros(n, dtype=torch.long, device=device)


def photo(y: torch.Tensor, plane: str) -> dict:
    d = noisy(y)
    k = pick_plane(y.shape[0], plane, y.device)
    i = torch.arange(y.shape[0], device=y.device)
    return {"x": d["x"][i, k][:, None], "t": d["t"][i, k][:, None], "s": d["s"]}


def contrasts(rgb: torch.Tensor) -> torch.Tensor:
    """Three random channel weightings of colour photographs (B, 3, p, p) in 0..1: shared edges, different grey
    levels, as the contrasts of one MR slice."""
    b = rgb.shape[0]
    dev = rgb.device
    w = torch.randn(b, 3, 3, device=dev)
    pos = (torch.rand(b, 3, 1, device=dev) < 0.5).float()
    w = pos * w.abs() + (1 - pos) * w
    w = w / w.abs().sum(2, keepdim=True).clamp_min(1e-6)
    c = torch.einsum("bkj,bjhw->bkhw", w, rgb)
    flat = c.flatten(2)
    lo = torch.quantile(flat, 0.01, dim=2)[..., None, None]
    hi = torch.quantile(flat, 0.995, dim=2)[..., None, None]
    lo = torch.where(pos[..., None] > 0, torch.zeros_like(lo), lo)        # tinted pictures keep their black
    c = ((c - lo) / (hi - lo).clamp_min(1e-3)).clamp(0.0, 1.6)
    gamma = torch.exp(torch.empty(b, 3, 1, 1, device=dev).uniform_(math.log(0.5), math.log(2.0)))
    return c.clamp_min(1e-6) ** gamma


def shift(img: torch.Tensor) -> torch.Tensor:
    """Each image (B, 1, p, p) moved by its own sub-pixel Fourier shift, up to GUIDE_SHIFT px per axis."""
    b, _, p, _ = img.shape
    d = torch.empty(b, 2, device=img.device).uniform_(-GUIDE_SHIFT, GUIDE_SHIFT)
    f = torch.fft.fftfreq(p, device=img.device)
    ph = torch.exp(-2j * math.pi * (d[:, 0, None, None] * f[None, :, None] + d[:, 1, None, None] * f[None, None, :]))
    return torch.fft.ifft2(torch.fft.fft2(img[:, 0]) * ph).real[:, None].clamp_min(0)


def photo_guides(rgb: torch.Tensor, plane: str) -> dict:
    """Target contrast and two shifted guides (each left out with probability GUIDE_DROP) from colour
    photographs, optionally with a phase map as a fourth plane."""
    phase = None
    if rgb.shape[1] == 4:
        rgb, phase = rgb[:, :3], rgb[:, 3:4]
    with_phase = (lambda z: z) if phase is None else (lambda z: torch.cat([z, phase], 1))
    con = contrasts(rgb)
    d = noisy(with_phase(con[:, :1]))
    n = rgb.shape[0]
    k = pick_plane(n, plane, rgb.device)
    i = torch.arange(n, device=rgb.device)
    sel = lambda z: z[i, k][:, None]
    planes = [sel(d["x"])]
    for j in (1, 2):
        g = sel(noisy(with_phase(shift(con[:, j:j + 1])))["x"])
        planes.append(g * (torch.rand(n, 1, 1, 1, device=rgb.device) >= GUIDE_DROP).float())
    return {"x": torch.cat(planes, 1), "t": sel(d["t"]), "s": d["s"]}
