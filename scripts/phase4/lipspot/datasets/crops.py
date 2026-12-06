"""Reading the Phase 2 lip crops (plan §1.3).

One `np.savez_compressed` npz per SOURCE clip (source_clip.py:114): `frames (T,88,88)
uint8`, `good (T,) bool`, `sync_conf (T,) float32`, `fps int16`. A deflate stream cannot
seek, so a frame range costs decompressing everything before it. `read` therefore stops
decompressing at the last frame a window needs (`stop`): for uniformly placed words
that is half the work of np.load(...)["frames"] on average. `good` is tiny and always
read whole. Random sampling defeats any cache across samples; the 2-entry LRU only
helps sentence windows, which read one clip repeatedly.

`crop_stats` is make_release.py's `crop_stats` recipe (mean / std of pixel/255 over a
seeded sample of train npz files), for cache/norm.json when release/norm_stats.json is
absent.
"""
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np

from .. import contract as K

FRAME_BYTES = K.CROP * K.CROP


def _header(stream):
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        return np.lib.format.read_array_header_1_0(stream)
    return np.lib.format.read_array_header_2_0(stream)


def npz_length(path) -> int:
    """T of a crop npz from the `frames` header alone (no decompression)."""
    with zipfile.ZipFile(path) as z:
        with z.open("frames.npy") as f:
            shape, _, _ = _header(f)
    return int(shape[0])


def read_npz(path, stop=None):
    """-> (frames[:stop] uint8 (t,88,88), good (T,) bool, T)."""
    with zipfile.ZipFile(path) as z:
        with z.open("good.npy") as f:
            good = np.lib.format.read_array(f)
        with z.open("frames.npy") as f:
            shape, fortran, dtype = _header(f)
            T = int(shape[0])
            if fortran or dtype != np.uint8 or tuple(shape[1:]) != (K.CROP, K.CROP):
                raise ValueError(f"{path}: unexpected frames array {shape} {dtype}")
            n = T if stop is None else max(0, min(T, int(stop)))
            buf = f.read(n * FRAME_BYTES)
    frames = np.frombuffer(buf, np.uint8).reshape(n, K.CROP, K.CROP)
    return frames, good.astype(bool), T


class CropReader:
    """Per-worker reader with a tiny LRU (sentences reuse one clip)."""

    def __init__(self, cache_size: int = 2):
        self.cache = OrderedDict()
        self.cache_size = cache_size

    def read(self, path, stop=None):
        key = str(path)
        hit = self.cache.get(key)
        if hit is not None and (stop is None or hit[0].shape[0] >= min(stop, hit[2])):
            self.cache.move_to_end(key)
            return hit
        out = read_npz(path, None if self.cache_size else stop)
        if self.cache_size:
            self.cache[key] = out
            while len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        return out


def crop_stats(npz_paths, sample: int, seed: int, resolve) -> dict:
    """make_release.py crop_stats: mean/std of pixel/255 over a seeded train sample."""
    rng = np.random.default_rng(seed)
    npz_paths = sorted(npz_paths)
    pick = rng.choice(len(npz_paths), size=min(sample, len(npz_paths)), replace=False)
    n = total = total_sq = 0.0
    used = 0
    for i in pick:
        try:
            f = np.load(resolve(npz_paths[i]))["frames"].astype(np.float64) / 255.0
        except Exception:   # noqa: BLE001 - an unreadable file is skipped, as in Phase 3
            continue
        n += f.size
        total += f.sum()
        total_sq += (f * f).sum()
        used += 1
    if not used:
        raise SystemExit("crop_stats: no readable train npz in the sample")
    mean = total / n
    return {"mean": round(mean, 6), "std": round(float(np.sqrt(total_sq / n - mean * mean)), 6),
            "scale": "pixel / 255", "source": "train source clips, all frames",
            "npz_files_sampled": used, "seed": seed}


def norm_stats(cfg_norm=None) -> dict:
    """release/norm_stats.json if Phase 3 wrote it, else cache/norm.json (prep stage)."""
    from .. import paths
    from ..utils.atomic import read_json
    for p in (paths.phase3() / "release" / "norm_stats.json", paths.cache() / "norm.json"):
        d = read_json(p)
        if d and "mean" in d and "std" in d:
            return {"mean": float(d["mean"]), "std": float(d["std"]), "source": paths.show(p)}
    if cfg_norm:
        return dict(cfg_norm, source="config")
    raise SystemExit("no normalisation stats: run the prep stage (writes cache/norm.json)")
