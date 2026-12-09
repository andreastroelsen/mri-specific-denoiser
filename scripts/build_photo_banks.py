"""The photo banks: colour from manifests/lsdir_colour.txt, grey by random draws from LSDIR and COCO:

    python scripts/build_photo_banks.py colour|grey --lsdir LSDIR/train [--coco COCO/train2017] --out DATA"""
from __future__ import annotations

import argparse
import glob
import hashlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

P = 320
MANIFEST = Path(__file__).resolve().parents[1] / "manifests" / "lsdir_colour.txt"
EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def load_colour(path) -> np.ndarray:
    from PIL import Image
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        s = 320.0 / min(w, h)
        im = im.resize((max(320, round(w * s)), max(320, round(h * s))), Image.BOX if s < 0.5 else Image.LANCZOS)
        w, h = im.size
        l, t = (w - 320) // 2, (h - 320) // 2
        a = np.asarray(im.crop((l, t, l + 320, t + 320)), np.float32) / 255.0
    return a.transpose(2, 0, 1).astype(np.float16)


def grey_crop(args):
    path, key = args
    from PIL import Image
    try:
        im = np.asarray(Image.open(path)).astype(np.float32)
    except Exception:
        return None
    if im.ndim == 3:
        im = im[..., :3] @ np.array([0.299, 0.587, 0.114], np.float32) if im.shape[-1] >= 3 else im[..., 0]
    if im.size == 0 or not np.isfinite(im).all():
        return None
    im = im - im.min()
    h, w = im.shape
    if h < P or w < P:
        im = np.pad(im, ((0, max(0, P - h)), (0, max(0, P - w))), mode="reflect")
        h, w = im.shape
    rng = np.random.default_rng(int(hashlib.md5(key.encode()).hexdigest()[:8], 16))
    t, l = rng.integers(0, h - P + 1), rng.integers(0, w - P + 1)
    c = im[t:t + P, l:l + P]
    s = float(np.percentile(c, 99.5))
    if s <= 1e-6 or np.std(c) < 1e-3 * s:                      # flat crops carry nothing
        return None
    return (c / s).astype(np.float16)


def build_colour(lsdir: Path, out: Path, workers: int) -> None:
    names = MANIFEST.read_text().split()
    path = out / "lsdir_colour.npy"
    arr = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(len(names), 3, P, P))
    with Pool(workers) as pool:
        for i, img in enumerate(pool.imap(load_colour, [lsdir / n for n in names], chunksize=16)):
            arr[i] = img
            if (i + 1) % 2000 == 0:
                print(f"{i + 1}/{len(names)}", flush=True)
    arr.flush()
    print(f"wrote {path}: {arr.shape}", flush=True)


def build_grey(root: Path, name: str, n_photos: int, out: Path, workers: int) -> None:
    files = sorted(Path(f) for f in glob.glob(str(root / "**" / "*"), recursive=True) if f.lower().endswith(EXT))
    if not files:
        raise SystemExit(f"no images under {root}")
    keys = [f.relative_to(root).as_posix() for f in files]
    if len(files) > n_photos:
        pick = np.sort(np.random.default_rng(0).choice(len(files), n_photos, replace=False))
        files, keys = [files[i] for i in pick], [keys[i] for i in pick]
    jobs = list(zip(files, keys))
    crops = []
    with Pool(workers) as pool:
        for i, c in enumerate(pool.imap(grey_crop, jobs, chunksize=16)):
            if c is not None:
                crops.append(c)
            if (i + 1) % 5000 == 0:
                print(f"{name}: {i + 1}/{len(jobs)}", flush=True)
    path = out / f"{name}.npy"
    np.save(path, np.stack(crops))
    print(f"wrote {path}: {len(crops)} crops from {len(jobs)} photographs", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=("colour", "grey"))
    ap.add_argument("--lsdir", type=Path, help="LSDIR train folder (holds 0001000/, 0002000/, ...)")
    ap.add_argument("--coco", type=Path, help="COCO 2017 train2017 folder (grey only)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.kind == "colour":
        if not a.lsdir:
            raise SystemExit("colour needs --lsdir")
        build_colour(a.lsdir, a.out, a.workers)
        return
    if not (a.lsdir or a.coco):
        raise SystemExit("grey needs --lsdir and/or --coco")
    if a.lsdir:
        build_grey(a.lsdir, "lsdir_grey", 30000, a.out, a.workers)
    if a.coco:
        build_grey(a.coco, "coco_grey", 60000, a.out, a.workers)


if __name__ == "__main__":
    main()
