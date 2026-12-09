"""The M4Raw banks of the R2R steps, from the slices and noise covariances in manifests/m4raw_train.json.gz:

    python scripts/build_m4raw_banks.py --m4raw M4RAW_TRAIN --out DATA     -> m4raw_train.npy, m4raw_train_guides.npy"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mrdenoiser import coils as C  # noqa: E402
from mrdenoiser.guides import prepare  # noqa: E402
from mrdenoiser.m4raw import coil_images  # noqa: E402

W = 192
MANIFEST = Path(__file__).resolve().parents[1] / "manifests" / "m4raw_train.json.gz"
_M: dict = {}


def crop(x: np.ndarray) -> np.ndarray:
    lo = (x.shape[1] - W) // 2
    return x[:, lo:lo + W]


def psi(name: str, rule: str) -> np.ndarray:
    p = _M["psi"][name][rule]
    return np.array(p[0]) + 1j * np.array(p[1])


def volume(name: str | None):
    """Matched-filter images (complex, SNR units, full width) of every slice of one scan, as a guide."""
    if name is None:
        return None
    c = coil_images(Path(_M["root"]) / name)
    return [C.combine(c[s], psi(name, "guide"))["x"] for s in range(c.shape[0])]


def one(args):
    name, items = args                               # items: [(row, slice)]
    c = coil_images(Path(_M["root"]) / name)
    p = psi(name, "input")
    out = []
    for row, s in items:
        x = crop(C.combine(c[s], p)["x"])
        out.append((row, np.stack([x.real, x.imag]).astype(np.float32)))
    tgt = volume(name)
    guides = [volume(g) for g in _M["guides"][name]]
    res = []
    for (row, s), (_, x) in zip(items, out):
        ctx = np.zeros((2, 2, 256, W), np.float16)
        for j, g in enumerate(guides):
            if g is not None and s < len(g):
                z = crop(prepare(tgt[s], g[s]))
                ctx[j] = np.stack([z.real, z.imag])
        res.append((row, x, ctx))
    return res


def init(m):
    _M.update(m)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--m4raw", type=Path, required=True, help="M4Raw v1.5 multicoil train folder")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    with gzip.open(MANIFEST, "rt") as fh:
        m = json.load(fh)
    m["root"] = str(a.m4raw)
    groups: dict[str, list] = {}
    for row, (name, s) in enumerate(m["images"]):
        groups.setdefault(name, []).append((row, s))
    n = len(m["images"])
    a.out.mkdir(parents=True, exist_ok=True)
    bank = np.lib.format.open_memmap(a.out / "m4raw_train.npy", mode="w+", dtype=np.float32, shape=(n, 2, 256, W))
    gbank = np.lib.format.open_memmap(a.out / "m4raw_train_guides.npy", mode="w+", dtype=np.float16,
                                      shape=(n, 2, 2, 256, W))
    t0 = time.time()
    with Pool(a.workers, initializer=init, initargs=(m,)) as pool:
        jobs = list(groups.items())
        for k, res in enumerate(pool.imap_unordered(one, jobs, chunksize=2)):
            for row, x, ctx in res:
                bank[row], gbank[row] = x, ctx
            if (k + 1) % 50 == 0:
                print(f"{k + 1}/{len(jobs)} files, {(time.time() - t0) / 60:.1f} min", flush=True)
    bank.flush()
    gbank.flush()
    print(f"wrote {n} images to {a.out} in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
