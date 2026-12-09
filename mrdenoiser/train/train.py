"""Train one of the six models:

    python -m mrdenoiser.train.train --model PSC --data DATA --out runs/PSC"""
from __future__ import annotations

import argparse
import copy
import math
import queue
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..net import Net
from . import tasks
from .tasks import GUIDE_DROP

#            photos: grey | colour | None; phase: simulated phase on the photos; plane: re | random;
#            scans: share of R2R steps; guides: two guide channels
MODELS = {
    "P":   dict(photos="grey", phase=False, plane="re", scans=0.0, guides=False),
    "S":   dict(photos=None, phase=False, plane="re", scans=1.0, guides=False),
    "PS":  dict(photos="grey", phase=True, plane="random", scans=0.7, guides=False),
    "PC":  dict(photos="colour", phase=False, plane="re", scans=0.0, guides=True),
    "SC":  dict(photos=None, phase=False, plane="re", scans=1.0, guides=True),
    "PSC": dict(photos="colour", phase=True, plane="random", scans=0.7, guides=True),
}
STEPS, BATCH, PATCH, SCAN_PATCH = 80000, 8, 256, 192
LR, WD, EMA, CLIP, SEED = 2e-4, 0.01, 0.999, 1.0, 0
R2R_ALPHA = (0.4, 3.0)


class PhotoBank:
    """Random crops of a photo bank (with its phase maps as a last plane), prefetched by a thread."""

    def __init__(self, path: Path, seed: int, phase: Path | None = None):
        self.arr = np.load(path, mmap_mode="r")
        self.ph = np.load(phase, mmap_mode="r") if phase else None
        self.planes = (self.arr.shape[1] if self.arr.ndim == 4 else 1) + (self.ph is not None)
        self.rng = np.random.default_rng(seed)
        self.q: queue.Queue = queue.Queue(maxsize=6)
        threading.Thread(target=self._fill, daemon=True).start()

    def _fill(self):
        h, w = self.arr.shape[-2:]
        while True:
            out = np.empty((BATCH, self.planes, PATCH, PATCH), np.float32)
            for j, i in enumerate(self.rng.integers(0, len(self.arr), BATCH)):
                t, l = self.rng.integers(0, h - PATCH + 1), self.rng.integers(0, w - PATCH + 1)
                c = np.asarray(self.arr[i, ..., t:t + PATCH, l:l + PATCH], np.float32)
                if self.ph is not None:
                    phi = np.asarray(self.ph[i, t:t + PATCH, l:l + PATCH], np.float32)
                    c = np.concatenate([c, phi[None]]) if c.ndim == 3 else np.stack([c, phi])
                out[j] = c
            self.q.put(torch.from_numpy(out))

    def next(self) -> torch.Tensor:
        return self.q.get()


class ScanBank:
    """Random crops of the M4Raw bank (with its guides), prefetched by a thread."""

    def __init__(self, path: Path, seed: int, guides: Path | None = None):
        self.arr = np.load(path, mmap_mode="r")
        self.ctx = np.load(guides, mmap_mode="r") if guides else None
        self.rng = np.random.default_rng(seed + 1)
        self.q: queue.Queue = queue.Queue(maxsize=6)
        threading.Thread(target=self._fill, daemon=True).start()

    def _fill(self):
        h, w = self.arr.shape[-2:]
        p = SCAN_PATCH
        while True:
            out = np.empty((BATCH, 2, p, p), np.float32)
            ctx = np.empty((BATCH, 2, 2, p, p), np.float32) if self.ctx is not None else None
            for j, i in enumerate(self.rng.integers(0, len(self.arr), BATCH)):
                t, l = self.rng.integers(0, h - p + 1), self.rng.integers(0, w - p + 1)
                out[j] = self.arr[i, :, t:t + p, l:l + p]
                if ctx is not None:
                    ctx[j] = self.ctx[i, :, :, t:t + p, l:l + p]
            self.q.put(torch.from_numpy(out) if ctx is None else (torch.from_numpy(out), torch.from_numpy(ctx)))

    def next(self):
        return self.q.get()


def r2r_pair(x: torch.Tensor):
    """Recorrupted-to-Recorrupted pair of a unit-noise image x: u = (x + a z) / c, v = (x - z / a) / c,
    c = sqrt(1 + a^2), z ~ N(0, 1), a uniform in R2R_ALPHA."""
    a = torch.empty(x.shape[0], 1, 1, 1, device=x.device).uniform_(*R2R_ALPHA)
    z = torch.randn_like(x)
    c = torch.sqrt(1 + a * a)
    return (x + a * z) / c, (x - z / a) / c, c


class GradientLoss(torch.nn.Module):
    """L1 between Gaussian derivatives (sigma 0.5, 1, 1.25 px) of prediction and target, along H and W."""

    def __init__(self):
        super().__init__()
        self.kernels = []
        for i, s in enumerate((0.5, 1.0, 1.25)):
            r = max(int(round(3 * s)), 1)
            t = torch.arange(-r, r + 1, dtype=torch.float32)
            gauss = torch.exp(-t ** 2 / (2 * s ** 2))
            deriv = -t / s ** 2 * gauss
            gauss, deriv = gauss / gauss.abs().sum(), deriv / deriv.abs().sum()
            self.register_buffer(f"kh{i}", (deriv[:, None] * gauss[None, :])[None, None])
            self.register_buffer(f"kw{i}", (gauss[:, None] * deriv[None, :])[None, None])
            self.kernels.append(r)

    def forward(self, p, t):
        total = 0.0
        for i, r in enumerate(self.kernels):
            kh, kw = getattr(self, f"kh{i}"), getattr(self, f"kw{i}")
            g = lambda x, k: F.conv2d(x, k, padding=r)
            total = total + ((g(p, kh) - g(t, kh)).abs() + (g(p, kw) - g(t, kw)).abs()).mean()
        return total / len(self.kernels)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--data", required=True, type=Path, help="folder with the banks")
    ap.add_argument("--out", required=True, type=Path, help="run folder")
    a = ap.parse_args()
    m = MODELS[a.model]
    a.out.mkdir(parents=True, exist_ok=True)
    log_f = open(a.out / "train.log", "a")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    torch.manual_seed(SEED)
    dev = torch.device("cuda")
    net = Net(3 if m["guides"] else 1).to(dev)
    ema = copy.deepcopy(net).eval()
    grad_loss = GradientLoss().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    phase = lambda bank: a.data / f"phase_{bank}.npy" if m["phase"] else None
    photos = photos2 = scans = None
    if m["photos"] == "grey":
        photos = PhotoBank(a.data / "lsdir_grey.npy", SEED, phase("lsdir_grey"))
        photos2 = PhotoBank(a.data / "coco_grey.npy", SEED + 11, phase("coco_grey"))
    elif m["photos"] == "colour":
        photos = PhotoBank(a.data / "lsdir_colour.npy", SEED, phase("lsdir_colour"))
    if m["scans"] > 0:
        scans = ScanBank(a.data / "m4raw_train.npy", SEED, a.data / "m4raw_train_guides.npy" if m["guides"] else None)
    pick = np.random.default_rng(SEED + 7)
    make = tasks.photo_guides if m["guides"] else tasks.photo
    log(f"{a.model}-model: {m}, {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M parameters")

    t0, run = time.time(), 0.0
    for step in range(STEPS):
        frac = step / STEPS
        for g in opt.param_groups:
            g["lr"] = LR * min(1.0, frac / 0.03) * 0.5 * (1 + math.cos(math.pi * frac))
        if scans is not None and pick.random() < m["scans"]:              # an R2R step on real scans
            with torch.no_grad():
                if m["guides"]:
                    xr, cr = scans.next()
                    xr, cr = xr.to(dev, non_blocking=True), cr.to(dev, non_blocking=True)
                    b = cr.shape[0]
                    present = (cr.abs().flatten(2).amax(2) > 0).float()                # (b, 2): the scan has it
                    present = present * (torch.rand(b, 2, device=dev) >= GUIDE_DROP).float()
                    xr = xr.reshape(-1, 1, *xr.shape[-2:])                              # planes as separate images
                    cr = cr.permute(0, 2, 1, 3, 4).reshape(b * 2, 2, *cr.shape[-2:])    # each with its guides' plane
                    present = present.repeat_interleave(2, 0)[..., None, None]
                    u, v, cc = r2r_pair(xr)
                    # the guides get what the input got: signal / c, noise back to std 1
                    cr = present * (cr / cc + torch.sqrt(1 - 1 / cc ** 2) * torch.randn_like(cr))
                    u = torch.cat([u, cr], 1)
                else:
                    xr = scans.next().to(dev, non_blocking=True)
                    u, v, _ = r2r_pair(xr.reshape(-1, 1, *xr.shape[-2:]))
            with torch.autocast("cuda", torch.bfloat16):
                pred = net(u)
            loss = ((pred.float() - v) ** 2).mean()
        else:                                                                 # a photo step
            bank = photos2 if photos2 is not None and pick.random() < 0.5 else photos
            y = bank.next().to(dev, non_blocking=True)
            with torch.no_grad():
                d = make(y, m["plane"])
            with torch.autocast("cuda", torch.bfloat16):
                pred = net(d["x"])
            sv = d["s"].view(-1, 1, 1, 1)
            p, t = pred.float() * sv, d["t"] * sv                             # on the photo's own scale
            loss = (p - t).abs().mean() + 4 * grad_loss(p, t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP)
        opt.step()
        with torch.no_grad():
            for pe, pn in zip(ema.parameters(), net.parameters()):
                pe.lerp_(pn, 1 - EMA)
        run += loss.item()
        if (step + 1) % 200 == 0:
            log(f"step {step + 1} loss {run / 200:.5f} {(time.time() - t0) / (step + 1):.3f} s/step")
            run = 0.0
    torch.save({"model": a.model, "guides": 2 if m["guides"] else 0, "offset": m["scans"] == 0.0,
                "state": ema.state_dict()}, a.out / "model.pt")
    log(f"done in {(time.time() - t0) / 3600:.1f} h -> {a.out / 'model.pt'}")


if __name__ == "__main__":
    main()
