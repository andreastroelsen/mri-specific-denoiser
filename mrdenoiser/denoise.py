"""Denoiser: one of the six released models applied to a matched-filter image, the real and imaginary
part as two separate images."""
from __future__ import annotations

import numpy as np
import torch

from .net import Net


class Denoiser:
    def __init__(self, weights, device: str | None = None):
        ck = torch.load(weights, map_location="cpu", weights_only=True)
        self.name, self.guides, self.offset = ck["model"], ck["guides"], ck["offset"]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = Net(1 + self.guides)
        self.net.load_state_dict(ck["state"])
        self.net.requires_grad_(False).to(self.device).eval()

    @torch.no_grad()
    def __call__(self, x: np.ndarray, guides=None) -> np.ndarray:
        """x (H, W) complex -> (H, W) complex. guides: up to two complex (H, W) images on x's matrix and aligned
        (mrdenoiser.guides.prepare), None for a missing one; ignored by models without guides."""
        x = np.asarray(x, np.complex64)
        c = np.zeros((self.guides, *x.shape), np.complex64)
        for j, g in enumerate((guides or [])[: self.guides]):
            if g is not None:
                c[j] = g
        # (2, 1 + guides, H, W): the real part with the guides' real parts, the imaginary part with theirs
        planes = np.stack([np.concatenate([x.real[None], c.real]), np.concatenate([x.imag[None], c.imag])])
        lift = np.zeros((2, planes.shape[1], 1, 1), np.float32)
        if self.offset:
            lift = planes.min(axis=(2, 3), keepdims=True) - 1e-6
            planes = planes - lift
        y = self.net(torch.from_numpy(np.ascontiguousarray(planes, np.float32)).to(self.device)).float().cpu().numpy()
        y = y + lift[:, :1]
        return (y[0, 0] + 1j * y[1, 0]).astype(np.complex64)
