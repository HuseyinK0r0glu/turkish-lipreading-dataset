"""Fixed W-frame word windows (plan §1.3, §1.4) and the word Dataset.

A word sample is W frames centred on the word-core midpoint, not the stored
[frame_start, frame_end) item: the window may need frames outside the stored range
(read from the full npz), off the clip (edge-replicated) or flagged good == 0 (replaced
by the nearest valid frame). Both count against `ctx_valid_frac`. A core longer than W
is cropped symmetrically (`cropped_frac` = share of core frames left out).

Centre = (core0 + core1 - 1) // 2, the middle core frame (lower one for an even core).
Training adds a +-jitter (from the sampler, so it is part of the reproducible stream).

The Dataset returns uint8 (W,88,88) and a small float/int meta vector; augmentation and
normalisation happen on the GPU (gpu_augment.py). It carries numpy arrays and a list of
npz paths only, so spawned Windows workers unpickle it quickly.
"""
import numpy as np
import torch
from torch.utils.data import Dataset

from .. import contract as K
from .. import paths
from .crops import CropReader


def nearest_valid(good: np.ndarray) -> np.ndarray:
    """map[t] = nearest index with good == True (ties to the left); identity if none."""
    n = len(good)
    idx = np.arange(n)
    if n == 0 or good.all() or not good.any():
        return idx
    valid = np.flatnonzero(good)
    pos = np.searchsorted(valid, idx)
    left = valid[np.clip(pos - 1, 0, len(valid) - 1)]
    right = valid[np.clip(pos, 0, len(valid) - 1)]
    choose_left = np.abs(idx - left) <= np.abs(right - idx)
    return np.where(good, idx, np.where(choose_left, left, right))


def window_index(center: int, W: int, n: int, good: np.ndarray = None):
    """-> (frame indices (W,), valid mask (W,)) for a window centred on `center`."""
    raw = np.arange(center - W // 2, center - W // 2 + W)
    inside = (raw >= 0) & (raw < n)
    idx = np.clip(raw, 0, n - 1)
    valid = inside.copy()
    if good is not None and not good.all():
        valid &= good[idx]
        idx = nearest_valid(good)[idx]
    return idx, valid


def word_center(core0, core1):
    return (np.asarray(core0) + np.asarray(core1) - 1) // 2


def cropped_frac(core0, core1, center, W):
    lo, hi = center - W // 2, center - W // 2 + W
    core_len = max(1, core1 - core0)
    inside = max(0, min(core1, hi) - max(core0, lo))
    return 1.0 - inside / core_len


class WordWindows(Dataset):
    """Word windows for training (index = (row, jitter)) and evaluation (index = row).

    meta float32 vector: [label, ctx_valid_frac, cropped_frac, core_len, row]
    With `fbank` set (AV models), also returns (W, 104) fbank rows: audio-time frames
    [a - offset, b - offset) of the same window, edge-padded (fbank.FbankStore).
    """

    def __init__(self, table, W: int, fbank=None, with_video: bool = True):
        self.W = int(W)
        self.npz_paths = list(table.npz_paths)
        self.npz_id = table.npz_id
        self.core0, self.core1 = table.core0, table.core1
        self.label = table.label
        self.offset = table.offset
        self.fbank = fbank
        self.with_video = with_video
        self.reader = None

    def __len__(self):
        return len(self.label)

    def __getitem__(self, item):
        row, jitter = (item if isinstance(item, tuple) else (item, 0))
        row = int(row)
        if self.reader is None:
            self.reader = CropReader(cache_size=0)
        c0, c1 = int(self.core0[row]), int(self.core1[row])
        center = int(word_center(c0, c1)) + int(jitter)
        start = center - self.W // 2
        path = paths.resolve(self.npz_paths[self.npz_id[row]])
        frames, good, T = self.reader.read(path, stop=start + self.W)
        idx, valid = window_index(center, self.W, T, good)
        if frames.shape[0] <= idx.max():           # prefix read: re-read in full
            frames, good, T = self.reader.read(path)
        video = torch.from_numpy(np.ascontiguousarray(frames[idx])) if self.with_video \
            else torch.zeros(0, dtype=torch.uint8)
        meta = torch.tensor([self.label[row], valid.mean(),
                             cropped_frac(c0, c1, center, self.W), c1 - c0, row],
                            dtype=torch.float32)
        if self.fbank is None:
            return video, meta
        audio = self.fbank.window(self.npz_paths[self.npz_id[row]], start,
                                  start + self.W, int(self.offset[row]))
        return video, torch.from_numpy(audio), meta


def collate(batch):
    """Stack (video, [audio,] meta) tuples; audio may be absent."""
    cols = list(zip(*batch))
    return tuple(torch.stack(c) for c in cols)


def ignore_sigint(_worker_id=0):
    """worker_init_fn: Ctrl+C reaches every process of a Windows console; only the main
    process handles it (it snapshots and exits), workers must not die mid-batch first."""
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    torch.set_num_threads(1)


def make_loader(ds, *, batch_sampler=None, batch_size=None, shuffle=False, workers=0,
                prefetch=4, pin=False, collate_fn=collate, seed=0):
    """DataLoader that behaves the same on Windows and Linux: `spawn` workers (Windows has
    no fork), SIGINT ignored in workers, no persistent workers to outlive a crash.

    Its own torch.Generator: creating an iterator draws a base seed, and drawing it from
    the global RNG would shift dropout after a resume (plan §3.2)."""
    from torch.utils.data import DataLoader

    from ..utils.seed import mix
    gen = torch.Generator()
    gen.manual_seed(mix("loader", *(seed if isinstance(seed, tuple) else (seed,))))
    kw = dict(num_workers=workers, pin_memory=pin, collate_fn=collate_fn, generator=gen)
    if workers > 0:
        kw.update(multiprocessing_context="spawn", worker_init_fn=ignore_sigint,
                  prefetch_factor=prefetch, persistent_workers=False)
    if batch_sampler is not None:
        return DataLoader(ds, batch_sampler=batch_sampler, **kw)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, **kw)
