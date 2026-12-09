"""Guides for the C-models: another contrast of the slice, resampled onto the input's matrix and aligned."""
from __future__ import annotations

import numpy as np


def resample(x: np.ndarray, shape) -> np.ndarray:
    """Fourier resampling of a complex image onto another matrix over the same field of view."""
    if x.shape == tuple(shape):
        return x
    h, w = x.shape
    k = np.fft.fftshift(np.fft.fft2(x))
    out = np.zeros(shape, np.complex128)
    hh, ww = min(h, shape[0]), min(w, shape[1])
    src = (slice(h // 2 - hh // 2, h // 2 - hh // 2 + hh), slice(w // 2 - ww // 2, w // 2 - ww // 2 + ww))
    dst = (slice(shape[0] // 2 - hh // 2, shape[0] // 2 - hh // 2 + hh),
           slice(shape[1] // 2 - ww // 2, shape[1] // 2 - ww // 2 + ww))
    out[dst] = k[src]
    return (np.fft.ifft2(np.fft.ifftshift(out)) * (shape[0] * shape[1] / (h * w))).astype(np.complex64)


def align(target: np.ndarray, guide: np.ndarray) -> np.ndarray:
    """Shift the guide onto the target (phase correlation of edge maps, 1/10 px); shifts above 8 px are ignored."""
    from scipy.ndimage import gaussian_gradient_magnitude
    from skimage.registration import phase_cross_correlation
    edges = lambda z: gaussian_gradient_magnitude(np.abs(z).astype(np.float32), 1.5)
    d = phase_cross_correlation(edges(target), edges(guide), upsample_factor=10)[0]
    if np.hypot(*d) > 8:
        return guide
    fy = np.fft.fftfreq(guide.shape[0])[:, None]
    fx = np.fft.fftfreq(guide.shape[1])[None, :]
    return np.fft.ifft2(np.fft.fft2(guide) * np.exp(-2j * np.pi * (d[0] * fy + d[1] * fx))).astype(np.complex64)


def prepare(target: np.ndarray, guide: np.ndarray | None) -> np.ndarray | None:
    """One guide ready for the network: resampled onto the target's matrix and aligned (None stays None)."""
    if guide is None:
        return None
    return align(target, resample(np.asarray(guide, np.complex64), target.shape))
