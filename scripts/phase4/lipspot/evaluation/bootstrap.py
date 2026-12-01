"""Bootstrap over sentences (plan §5.3): 1,000 resamples, fixed seed, 95 % CIs.

Resampling sentences with replacement multiplies each sentence's pool entries, GT
occurrences and detections by its count; matching is unchanged (a duplicated sentence's
detections match the duplicated GT), so the per-detection TP flags are computed once and
each replicate is a re-weighting -- vectorised over replicates.
"""
import numpy as np

from .spotting_metrics import ap_detections_batch, ap_ranked_batch


def counts(n_sentences: int, B: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.zeros((B, n_sentences), np.float32)
    for b in range(B):
        out[b] = np.bincount(rng.integers(0, n_sentences, n_sentences), minlength=n_sentences)
    return out


def ci(values, level=0.95):
    v = np.asarray(values, np.float64)
    v = v[np.isfinite(v)]
    if not len(v):
        return [float("nan"), float("nan")]
    a = (1 - level) / 2
    return [float(np.quantile(v, a)), float(np.quantile(v, 1 - a))]


def macro_sentence_ap(pools, smax_fn, cnt) -> np.ndarray:
    """(B,) macro sentence AP per replicate (classes with >= 1 pos and >= 1 neg there)."""
    B = len(cnt)
    tot, n = np.zeros(B), np.zeros(B)
    for k, p in enumerate(pools):
        if not (len(p.pos) and len(p.neg)):
            continue
        rows = np.r_[p.pos, p.neg].astype(np.int64)
        y = np.r_[np.ones(len(p.pos)), np.zeros(len(p.neg))]
        s = np.asarray(smax_fn(k, rows), np.float64)
        order = np.argsort(-s, kind="mergesort")
        W = cnt[:, rows[order]]
        ap = ap_ranked_batch(y[order], s[order], W)
        has_both = (W[:, y[order] == 1].sum(1) > 0) & (W[:, y[order] == 0].sum(1) > 0)
        ok = has_both & np.isfinite(ap)
        tot += np.where(ok, ap, 0)
        n += ok
    return tot / np.maximum(n, 1)


def map_at(pools, det_by_class, cnt) -> np.ndarray:
    """(B,) mAP at one tau from fixed TP flags. det_by_class[k] = (sent, score, tp, wfp)
    of the class's non-ignored detections."""
    B = len(cnt)
    tot, n = np.zeros(B), np.zeros(B)
    for k, p in enumerate(pools):
        if not p.n_gt:
            continue
        gt_sents = np.array([s for s, occ in p.gt.items() for _ in occ], np.int64)
        n_gt_b = cnt[:, gt_sents].sum(1)
        sent, score, tp, wfp = det_by_class[k]
        order = np.argsort(-score, kind="mergesort")
        ap = ap_detections_batch(tp[order].astype(np.float64), wfp[order],
                                 cnt[:, sent[order]], n_gt_b) if len(sent) else \
            np.where(n_gt_b > 0, 0.0, np.nan)
        ok = np.isfinite(ap)
        tot += np.where(ok, ap, 0)
        n += ok
    return tot / np.maximum(n, 1)
