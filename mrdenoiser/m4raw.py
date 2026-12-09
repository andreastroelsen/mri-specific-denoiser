"""M4Raw raw k-space -> coil images, from the measured readout columns only."""
from __future__ import annotations

import numpy as np


def measured_columns(kspace: np.ndarray) -> slice:
    """The k-space columns (last axis) the scanner filled; the rest is zero-filling."""
    filled = np.nonzero(np.abs(kspace).reshape(-1, kspace.shape[-1]).any(axis=0))[0]
    if filled.size == 0:
        raise ValueError("k-space is empty")
    if filled.size != filled[-1] - filled[0] + 1:
        raise ValueError("the measured k-space columns are not one block")
    return slice(int(filled[0]), int(filled[-1]) + 1)


def coil_images(path) -> np.ndarray:
    """(slices, coils, 256, N) complex coil images of one M4Raw file, from its measured columns."""
    import h5py
    with h5py.File(path, "r") as h:
        k = h["kspace"][()]
    cols = measured_columns(k)
    centre = k.shape[-1] // 2 - cols.start
    kk = np.roll(np.fft.ifftshift(k[..., cols], axes=-2), -centre, axis=-1)
    return np.fft.fftshift(np.fft.ifft2(kk, axes=(-2, -1), norm="ortho"), axes=(-2, -1))

