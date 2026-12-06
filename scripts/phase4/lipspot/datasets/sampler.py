"""The reproducible training sample stream (plan §3.2, §4.1) and train-row subsets (§6).

Epoch e's stream is a pure function f(seed, e): np.random.default_rng([seed, e]) draws
classes with P(class) ~ n_c ** alpha ("class-sqrt" at alpha 0.5: the PDF's "oversample
rare classes"), a row uniformly within the class, and the +-jitter of the window
centre. Draws are WITH replacement, so a budget is a number of samples, not of passes.
A resumed run skips `step_in_epoch * batch * accum` entries and continues bit-identically.

Subsets (ablations 1 and 4) only change which rows are eligible:
  nested_fraction_mask  each row gets one seeded uniform key; within every
                        speaker x class stratum the lowest round(p * n) keys are kept,
                        so 25 % < 50 % < 75 % < 100 % are nested by construction;
  sync_quantile_mask    rows with word_sync_conf >= that speaker's q-quantile.
"""
import numpy as np

from ..utils.seed import mix


class EpochStream:
    def __init__(self, labels, n_classes: int, seed: int, steps_per_epoch: int, batch: int,
                 accum: int = 1, alpha: float = 0.5, jitter: int = 0, rows=None):
        labels = np.asarray(labels)
        self.rows = np.arange(len(labels)) if rows is None else np.asarray(rows)
        lab = labels[self.rows]
        order = np.argsort(lab, kind="stable")
        self.sorted_rows = self.rows[order]
        counts = np.bincount(lab, minlength=n_classes)
        self.start = np.concatenate([[0], np.cumsum(counts)[:-1]])
        self.counts = counts
        w = np.where(counts > 0, counts.astype(np.float64) ** alpha, 0.0)
        self.p = w / w.sum()
        self.seed, self.steps, self.batch, self.accum = seed, steps_per_epoch, batch, accum
        self.jitter = int(jitter)

    @property
    def per_epoch(self) -> int:
        return self.steps * self.batch * self.accum

    def epoch(self, e: int):
        """-> (rows, jitter) arrays of length steps * batch * accum."""
        rng = np.random.default_rng([self.seed, e])
        n = self.per_epoch
        cls = rng.choice(len(self.p), size=n, p=self.p)
        pick = self.start[cls] + np.floor(rng.random(n) * self.counts[cls]).astype(np.int64)
        rows = self.sorted_rows[pick]
        jit = rng.integers(-self.jitter, self.jitter + 1, size=n) if self.jitter else \
            np.zeros(n, np.int64)
        return rows, jit

    def batches(self, e: int, start_step: int = 0):
        """Micro-batches of (row, jitter) for epoch e from optimiser step `start_step`."""
        rows, jit = self.epoch(e)
        mb = self.batch
        first = start_step * self.accum
        for k in range(first, self.steps * self.accum):
            sl = slice(k * mb, (k + 1) * mb)
            yield [(int(r), int(j)) for r, j in zip(rows[sl], jit[sl])]


class BatchList:
    """A list-like batch_sampler for DataLoader (length known, picklable)."""

    def __init__(self, batches):
        self.batches = list(batches)

    def __iter__(self):
        return iter(self.batches)

    def __len__(self):
        return len(self.batches)


def nested_fraction_mask(speaker, label, fraction: float, seed: int) -> np.ndarray:
    speaker, label = np.asarray(speaker), np.asarray(label)
    if fraction >= 1.0:
        return np.ones(len(label), bool)
    rng = np.random.default_rng(mix("data_scaling", seed) % (2 ** 63))
    key = rng.random(len(label))
    stratum = speaker.astype(np.int64) * (int(label.max()) + 1) + label.astype(np.int64)
    order = np.lexsort((key, stratum))           # by stratum, then key
    s_sorted = stratum[order]
    first = np.r_[0, np.flatnonzero(np.diff(s_sorted)) + 1]
    sizes = np.diff(np.r_[first, len(order)])
    rank = np.arange(len(order)) - np.repeat(first, sizes)
    keep_n = np.floor(fraction * np.repeat(sizes, sizes) + 0.5)
    mask = np.zeros(len(label), bool)
    mask[order] = rank < keep_n
    return mask


def sync_thresholds(speaker, conf, q: float) -> dict:
    speaker, conf = np.asarray(speaker), np.asarray(conf, np.float64)
    out = {}
    for s in np.unique(speaker):
        c = conf[(speaker == s) & np.isfinite(conf)]
        out[int(s)] = float(np.quantile(c, q)) if len(c) else float("-inf")
    return out


def sync_quantile_mask(speaker, conf, q: float) -> np.ndarray:
    speaker, conf = np.asarray(speaker), np.asarray(conf, np.float64)
    if q <= 0:
        return np.ones(len(speaker), bool)
    th = sync_thresholds(speaker, conf, q)
    lim = np.array([th[int(s)] for s in speaker])
    return np.nan_to_num(conf, nan=-np.inf) >= lim
