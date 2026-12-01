"""Whole sentence clips for Stage B (plan §5.1): uint8 (n,88,88) [+ (n,104) fbank].

Sentence rows are gap-free by construction (segments.sentence_items requires every
frame good), cut tight around their words. Windows are built in the main process
(spotting/windows.py); this Dataset only reads, so workers stay simple.
"""
import numpy as np
import torch
from torch.utils.data import Dataset

from .. import paths
from .crops import CropReader


class SentenceClips(Dataset):
    def __init__(self, table, fbank=None, with_video=True):
        self.npz_paths = list(table.npz_paths)
        self.npz_id = table.npz_id
        self.fs, self.fe = table.frame_start, table.frame_end
        self.offset = table.offset
        self.fbank = fbank
        self.with_video = with_video
        self.reader = None

    def __len__(self):
        return len(self.fs)

    def __getitem__(self, i):
        if self.reader is None:
            self.reader = CropReader(cache_size=2)
        i = int(i)
        a, b = int(self.fs[i]), int(self.fe[i])
        npz = self.npz_paths[self.npz_id[i]]
        if self.with_video:
            frames, good, T = self.reader.read(paths.resolve(npz), stop=b)
            idx = np.clip(np.arange(a, b), 0, frames.shape[0] - 1)
            video = torch.from_numpy(np.ascontiguousarray(frames[idx]))
        else:
            video = torch.zeros(0, dtype=torch.uint8)
        audio = torch.from_numpy(self.fbank.window(npz, a, b, int(self.offset[i]))) \
            if self.fbank is not None else torch.zeros(0)
        return i, video, audio


def first(batch):
    """collate_fn for batch_size=1: no stacking of variable-length sentences."""
    return batch[0]
