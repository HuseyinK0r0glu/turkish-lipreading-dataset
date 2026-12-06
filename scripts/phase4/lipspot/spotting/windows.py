"""Sliding windows over sentence clips (plan §5.1.1), shared by every model.

Sentences are edge-replicate padded by W//2 on both sides, so every frame can be a
window centre: clips are cut tight around their words, and the first/last word sits at
the clip edge. Centres c = 0, s, 2s, ..., n-1 (the last one forced), in sentence frames.
cache/windows_W<W>_S<s>_<split>.csv: win, sent (row in sentence_<split>.csv after the
n_words > 0 filter), clip_id, centre, n_frames. Rows of every emb_/logits_/scores_ file
of that W and split are in this order.
"""
import numpy as np
import pandas as pd

from .. import paths
from ..utils.atomic import write_csv
from .embed import window_starts


def path(split: str, W: int, stride: int):
    return paths.cache() / f"windows_W{W}_S{stride}_{split}.csv"


def build(table, W: int, stride: int) -> pd.DataFrame:
    rows = []
    for i, (cid, n) in enumerate(zip(table.clip_id, table.n_frames)):
        for c in window_starts(int(n), W, stride):
            rows.append((i, cid, int(c), int(n)))
    df = pd.DataFrame(rows, columns=["sent", "clip_id", "centre", "n_frames"])
    df.insert(0, "win", np.arange(len(df)))
    return df


def load_or_build(split: str, table, W: int, stride: int) -> pd.DataFrame:
    p = path(split, W, stride)
    if p.exists():
        df = pd.read_csv(p, dtype={"clip_id": str}, keep_default_na=False)
        if len(df) and df.clip_id.drop_duplicates().tolist() == list(table.clip_id):
            return df
    df = build(table, W, stride)
    write_csv(df, p)
    return df


def centres_by_row(win: pd.DataFrame) -> dict:
    return {int(s): g.centre.to_numpy() for s, g in win.groupby("sent", sort=False)}


def sentence_slices(win: pd.DataFrame) -> np.ndarray:
    """(n_sentences, 2) [first window, end window) per sentence row."""
    s = win.sent.to_numpy()
    n = int(s.max()) + 1 if len(s) else 0
    first = np.searchsorted(s, np.arange(n), side="left")
    last = np.searchsorted(s, np.arange(n), side="right")
    return np.stack([first, last], 1)
