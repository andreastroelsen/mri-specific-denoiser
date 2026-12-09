"""One simulated phase map per photograph of a bank (PS and PSC models), e.g.

    python scripts/build_phase_bank.py --bank DATA/lsdir_grey.npy --weights W.pt --out DATA/phase.npy --seed 0"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mrdenoiser.phase_model import PhaseModel, cond_vector  # noqa: E402

TYPES = [  # weight, dataset, anatomy, (field choices), [(gre, con, fs), ...] drawn uniformly
    (0.45, "m4raw", "brain", (0.3,), [(0, "t1", 0), (0, "t2", 0), (0, "flair", 0)]),
    (0.20, "m4raw_abdomen", "body", (0.3,), [(1, "t1", 0), (0, "t2", 0)]),
    (0.15, "fastmri_brain", "brain", (1.5, 3.0), [(0, "t2", 0), (0, "flair", 0)]),
    (0.10, "fastmri_prostate", "body", (3.0,), [(0, "t2", 0)]),
    (0.10, "fastmri_knee", "msk", (3.0,), [(0, "pd", 0), (0, "pd", 1)]),
]
SNR, BATCH = 80.0, 64


def draw_conds(n: int, seed: int) -> np.ndarray:
    """One condition vector per photograph, (n, N_COND)."""
    rng = np.random.default_rng(seed)
    w = np.array([t[0] for t in TYPES]); w = w / w.sum()
    ty = rng.choice(len(TYPES), n, p=w)
    out = []
    for i in range(n):
        _, ds, anat, fields, opts = TYPES[ty[i]]
        gre, con, fs = opts[int(rng.integers(len(opts)))]
        out.append(cond_vector({"dataset": ds, "anat": anat, "field": float(fields[int(rng.integers(len(fields)))]),
                                "gre": gre, "con": con, "fs": fs}))
    return np.array(out, np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True, type=Path)
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()
    y = np.load(a.bank, mmap_mode="r")
    n = len(y)
    model = PhaseModel.from_file(a.weights)
    cv = draw_conds(n, a.seed)
    arr = np.lib.format.open_memmap(a.out, mode="w+", dtype=np.float16, shape=(n, 320, 320))
    for s in range(0, n, BATCH):
        e = min(n, s + BATCH)
        x = torch.from_numpy(np.asarray(y[s:e], np.float32)).cuda()
        if x.ndim == 4:
            x = x.mean(1)
        x = x / torch.quantile(x.flatten(1), 0.995, dim=1).clamp_min(1e-6)[:, None, None]
        torch.manual_seed(s)                                  # seed = index of the batch's first photograph
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ph = model.sample(x.clamp(0, 1.5) * SNR, torch.from_numpy(cv[s:e]).cuda()).float()
        arr[s:e] = ph.cpu().numpy().astype(np.float16)
        if (e // BATCH) % 50 == 0:
            print(f"{e}/{n}", flush=True)
    arr.flush()


if __name__ == "__main__":
    main()
