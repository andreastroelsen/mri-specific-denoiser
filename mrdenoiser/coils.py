"""Noise covariance and matched-filter coil combination: coil images -> the models' input, a complex
image in SNR units (noise std 1 in the real and in the imaginary part)."""
from __future__ import annotations

import numpy as np

RADIUS = 12.0          # low-pass radius of the coil direction, cycles per field of view
MARGIN, EDGE, MIN_AIR, KEEP = 20, 8, 500, 1.3


def noise_cov(coils: np.ndarray, air: np.ndarray) -> np.ndarray:
    """Psi (L, L) complex: mean of c c^H over the air pixels of the coil images (L, H, W)."""
    a = coils[:, air]
    return (a @ a.conj().T) / a.shape[1]


def head_mask(image: np.ndarray) -> np.ndarray:
    """The object's outline in a magnitude image: a brightness threshold, closing, holes filled, largest piece."""
    from scipy.ndimage import binary_closing, binary_fill_holes, label
    from skimage.filters import threshold_otsu

    finite = image[np.isfinite(image)]
    if finite.size == 0 or finite.max() <= 0:
        return np.zeros(image.shape, bool)
    m = image > threshold_otsu(finite)
    m = binary_fill_holes(binary_closing(m, np.ones((5, 5), bool)))
    if not m.any():
        return m
    lab, n = label(m)
    if n > 1:
        counts = np.bincount(lab.ravel())
        counts[0] = 0
        m = lab == int(counts.argmax())
    return binary_fill_holes(m)


def air_mask(mask: np.ndarray) -> np.ndarray:
    """Pixels at least MARGIN px outside the convex hull of `mask` and EDGE px inside the frame; all False when
    fewer than MIN_AIR."""
    from scipy.ndimage import binary_dilation
    from skimage.morphology import convex_hull_image

    if not mask.any():
        return np.zeros(mask.shape, bool)
    air = ~binary_dilation(convex_hull_image(mask), iterations=MARGIN)
    air[:EDGE], air[-EDGE:], air[:, :EDGE], air[:, -EDGE:] = False, False, False, False
    return air if air.sum() >= MIN_AIR else np.zeros(mask.shape, bool)


def estimate_psi(coils) -> np.ndarray:
    """One noise covariance for a scan (slices, coils, H, W): the mean over the slices' air of those whose
    trace is at most KEEP x the 25th percentile."""
    psis, tr = {}, {}
    for s, c in enumerate(coils):
        air = air_mask(head_mask(np.sqrt(np.sum(np.abs(c) ** 2, axis=0))))
        if air.any():
            psis[s] = noise_cov(c, air)
            tr[s] = float(np.real(np.trace(psis[s])))
    if len(psis) < 2:
        raise ValueError(f"only {len(psis)} slice(s) with enough air to measure the noise")
    cut = KEEP * np.percentile(np.array(list(tr.values())), 25)
    return np.mean([psis[s] for s in psis if tr[s] <= cut], axis=0)


def lowpass(coils: np.ndarray, centre) -> np.ndarray:
    """Hann low-pass of images (L, H, W) in k-space: zero beyond RADIUS cycles per field of view around `centre`
    (samples from the middle of k-space)."""
    h, w = coils.shape[-2:]
    k = np.fft.fftshift(np.fft.fft2(coils, norm="ortho"), axes=(-2, -1))
    r = np.hypot((np.arange(h) - h // 2 - centre[0])[:, None], (np.arange(w) - w // 2 - centre[1])[None, :])
    win = np.where(r < RADIUS, 0.5 * (1.0 + np.cos(np.pi * r / RADIUS)), 0.0)
    return np.fft.ifft2(np.fft.ifftshift(k * win, axes=(-2, -1)), norm="ortho")


def combine(coils: np.ndarray, psi: np.ndarray) -> dict:
    """Matched-filter image of one slice (coils, H, W): {"x": complex, SNR units; "gain": |x| * gain is on
    the root-sum-of-squares scale}."""
    cw = np.einsum("ij,jhw->ihw", np.sqrt(2.0) * np.linalg.inv(np.linalg.cholesky(psi)), coils)
    p = (np.abs(np.fft.fftshift(np.fft.fft2(cw, norm="ortho"), axes=(-2, -1))) ** 2).sum(0)
    iy, ix = np.unravel_index(int(p.argmax()), p.shape)
    centre = (int(iy - p.shape[0] // 2), int(ix - p.shape[1] // 2))
    low_w = lowpass(cw, centre)
    norm_w = np.sqrt(np.sum(np.abs(low_w) ** 2, axis=0))
    x = np.sum((low_w / np.maximum(norm_w, 1e-12)).conj() * cw, axis=0)
    gain = np.sqrt(np.sum(np.abs(lowpass(coils, centre)) ** 2, axis=0)) / np.maximum(norm_w, 1e-12)
    return {"x": x.astype(np.complex64), "gain": gain.astype(np.float32)}
