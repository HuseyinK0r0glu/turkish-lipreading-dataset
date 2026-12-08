"""Calibration on VAL only (plan §5.1.7).

* score_norm `zneg`: each class's scores are z-normalised with the mean / std of that
  class's VAL-negative sentence scores (max over windows); `none` keeps raw scores.
  A class with < 2 val negatives falls back to the pooled statistics.
* ONE global threshold maximising the macro sentence-level F1 on val (classes with >= 1
  val positive): independent of decode quality, and no per-class thresholds.
* The score type (cosine | softmax | logit) is the one with the best val macro sentence
  AP; the NMS radius the one with the best val mAP@0.5 for that score type.
Val is one speaker: the threshold may not transfer; eval also reports an
"oracle-on-test" threshold, labelled as such.
"""
import numpy as np


def zneg_stats(pools, smax_fn, mode="zneg"):
    """Set pool.mu / pool.sd in place; returns {class: (mu, sd)}."""
    if mode == "none":
        for p in pools:
            p.mu, p.sd = 0.0, 1.0
        return {p.cls: (0.0, 1.0) for p in pools}
    per, allv = {}, []
    for k, p in enumerate(pools):
        v = np.asarray(smax_fn(k, p.neg), np.float64) if len(p.neg) else np.zeros(0)
        v = v[np.isfinite(v)]
        per[k] = v
        allv.append(v)
    allv = np.concatenate(allv) if allv else np.zeros(0)
    g_mu = float(allv.mean()) if len(allv) else 0.0
    g_sd = float(allv.std()) if len(allv) > 1 else 1.0
    out = {}
    for k, p in enumerate(pools):
        v = per[k]
        if len(v) >= 2 and v.std() > 1e-9:
            p.mu, p.sd = float(v.mean()), float(v.std())
        else:
            p.mu, p.sd = g_mu, max(g_sd, 1e-6)
        out[p.cls] = (p.mu, p.sd)
    return out


def apply_stats(pools, stats: dict):
    for p in pools:
        p.mu, p.sd = stats.get(p.cls, (0.0, 1.0))


def macro_f1_curve(pools, smax_fn, grid: int):
    """(thresholds, macro sentence F1) on z-normalised sentence scores."""
    ys, zs = [], []
    for k, p in enumerate(pools):
        if not len(p.pos):
            continue
        rows = np.r_[p.pos, p.neg].astype(np.int64)
        s = np.asarray(smax_fn(k, rows), np.float64)
        zs.append((s - p.mu) / p.sd)
        ys.append(np.r_[np.ones(len(p.pos)), np.zeros(len(p.neg))])
    if not zs:
        return np.array([0.0]), np.array([0.0])
    allz = np.concatenate(zs)
    allz = allz[np.isfinite(allz)]
    th = np.unique(np.quantile(allz, np.linspace(0, 1, grid)))
    f1 = np.zeros(len(th))
    for y, z in zip(ys, zs):
        zp, zn = np.sort(z[y == 1]), np.sort(z[y == 0])
        tp = len(zp) - np.searchsorted(zp, th, side="left")
        fp = len(zn) - np.searchsorted(zn, th, side="left")
        fn = len(zp) - tp
        f1 += np.where(tp > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)
    return th, f1 / len(zs)


def best_threshold(pools, smax_fn, grid=400):
    th, f1 = macro_f1_curve(pools, smax_fn, grid)
    i = int(np.argmax(f1))
    return float(th[i]), float(f1[i])
