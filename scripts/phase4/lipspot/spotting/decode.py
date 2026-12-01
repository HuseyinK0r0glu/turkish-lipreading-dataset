"""Score track -> detections (plan §5.1.5-6).

Per (sentence, class) the window scores form a track over centres c_j. Every local
maximum is a candidate; its centre is refined by a 3-point parabola through its
neighbours (non-uniform spacing allowed: the last centre is forced to n-1), then:
  class_median  interval [c - d/2, c + d/2), d = the class's median CORE length in
                train frames (default)
  peak_fwhm     d = the full width of the peak at half height between the peak and the
                track's minimum, linearly interpolated
  window        [c - W/2, c + W/2): a diagnostic only
then NMS on centres. A fixed d caps the achievable IoU (a 2-frame word vs d = 11 ->
IoU <= 0.18); spotting_metrics reports that oracle ceiling and an IoU-free metric.

Only the sentences of a class's evaluation pool are decoded (its positives plus sampled
negatives), so the work is pools x peaks, not sentences x classes.
"""
from dataclasses import dataclass

import numpy as np

from .nms import nms_centres


@dataclass
class Detections:
    sent: np.ndarray      # sentence row
    cls: np.ndarray       # column in the evaluable-class list
    score: np.ndarray
    centre: np.ndarray    # refined, sentence frames
    start: np.ndarray
    end: np.ndarray

    def __len__(self):
        return len(self.score)

    @classmethod
    def empty(cls):
        z = np.zeros(0)
        return cls(z.astype(np.int64), z.astype(np.int64), z, z, z, z)

    @classmethod
    def concat(cls, parts):
        parts = [p for p in parts if len(p)]
        if not parts:
            return cls.empty()
        return cls(*[np.concatenate([getattr(p, f) for p in parts])
                     for f in ("sent", "cls", "score", "centre", "start", "end")])


def peaks(track: np.ndarray) -> np.ndarray:
    """Local maxima (>= left, > right; ends compare with their one neighbour)."""
    n = len(track)
    if n == 1:
        return np.array([0])
    left = np.r_[-np.inf, track[:-1]]
    right = np.r_[track[1:], -np.inf]
    return np.flatnonzero((track >= left) & (track > right))


def refine(x: np.ndarray, y: np.ndarray, j: int) -> float:
    """Vertex of the parabola through points j-1, j, j+1 (clamped to them)."""
    if j == 0 or j == len(x) - 1:
        return float(x[j])
    x0, x1, x2 = x[j - 1], x[j], x[j + 1]
    y0, y1, y2 = y[j - 1], y[j], y[j + 1]
    den = (x1 - x0) * (y1 - y2) - (x1 - x2) * (y1 - y0)
    if den == 0:
        return float(x1)
    num = (x1 - x0) ** 2 * (y1 - y2) - (x1 - x2) ** 2 * (y1 - y0)
    return float(np.clip(x1 - 0.5 * num / den, x0, x2))


def fwhm(x: np.ndarray, y: np.ndarray, j: int) -> float:
    base = float(y.min())
    half = (float(y[j]) + base) / 2
    if y[j] <= base:
        return float(x[-1] - x[0] + 1)
    left = x[0]
    for i in range(j, 0, -1):
        if y[i - 1] < half:
            left = x[i - 1] + (half - y[i - 1]) / (y[i] - y[i - 1]) * (x[i] - x[i - 1])
            break
    right = x[-1]
    for i in range(j, len(x) - 1):
        if y[i + 1] < half:
            right = x[i] + (y[i] - half) / (y[i] - y[i + 1]) * (x[i + 1] - x[i])
            break
    return float(max(right - left, 1.0))


def decode_track(x, y, n_frames, width, mode, W, nms_radius):
    """-> (score, centre, start, end) arrays for one (sentence, class) track."""
    pk = peaks(y)
    # +0.5: window centre frame c covers [c, c+1); GT spans are [f0, f1) in the same
    # continuous frame axis, whose centre is (f0 + f1) / 2
    c = np.array([refine(x, y, j) for j in pk], np.float64) + 0.5
    if mode == "class_median":
        d = np.full(len(pk), float(width))
    elif mode == "peak_fwhm":
        d = np.array([fwhm(x, y, j) for j in pk])
    elif mode == "window":
        d = np.full(len(pk), float(W))
    else:
        raise ValueError(mode)
    s = y[pk].astype(np.float64)
    if nms_radius:
        keep = nms_centres(c, s, nms_radius)
        pk, c, d, s = pk[keep], c[keep], d[keep], s[keep]
    start = np.clip(c - d / 2, 0, n_frames)
    end = np.clip(c + d / 2, 0, n_frames)
    return s, c, start, end


def decode_pools(scores, slices, centres, n_frames, pools, widths, mode, W, nms_radius):
    """Detections for every (class column k, sentence in pools[k]).

    scores (n_windows, n_cols); slices (n_sent, 2) window ranges; centres (n_windows,);
    pools: list over class columns of sentence-row arrays; widths: per column.
    """
    parts = []
    for k, sents in enumerate(pools):
        for s in sents:
            a, b = slices[s]
            if b <= a:
                continue
            sc, c, st, en = decode_track(centres[a:b], scores[a:b, k], n_frames[s],
                                         widths[k], mode, W, nms_radius)
            m = len(sc)
            parts.append(Detections(np.full(m, s), np.full(m, k), sc, c, st, en))
    return Detections.concat(parts)


def sentence_max(scores, slices, pools):
    """Max window score per (class column, pool sentence) -> list of arrays."""
    out = []
    for k, sents in enumerate(pools):
        out.append(np.array([scores[slices[s][0]:slices[s][1], k].max() if
                             slices[s][1] > slices[s][0] else -np.inf for s in sents]))
    return out
