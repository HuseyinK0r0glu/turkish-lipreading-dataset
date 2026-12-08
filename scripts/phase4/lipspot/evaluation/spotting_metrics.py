"""Spotting metrics (plan §5.3).

Pool per class = its positive sentences + its sampled negatives (<= 100). The pool is
class-dependent (prevalence 5 % to ~98 %) and positives are longer than negatives (a max
over windows favours long sentences), so three controls are always computed:
  * two views: `sampled` (as Phase 3 built it) and `reweighted` (each sampled negative
    weighted test_neg_sentences / n_sampled, classes.csv) for precision and AP;
  * null baselines through the identical pipeline (baselines.py);
  * prevalence-normalised AP: (AP - prevalence) / (1 - prevalence), plus AP normalised
    against the random-score null (report stage), which also absorbs the length bias.

Sentence level: AP (sklearn average_precision_score semantics, re-implemented with weights
and checked against sklearn in the tests) and ROC-AUC (sklearn), macro over classes with
>= 1 positive and >= 1 negative, and micro (all (class, sentence) pairs, scores
z-normalised per class so they are comparable).
Localisation at IoU tau: greedy one-to-one matching in score order (each detection takes
the unmatched GT occurrence of its sentence with the highest IoU >= tau), all-point
interpolated AP (VOC), mAP = macro over classes with >= 1 GT occurrence; P / R / F1 at the
calibrated threshold (micro and macro). IoU-free hits: |centre - GT centre| <= r frames.
Oracle ceiling: the recall a perfect centre would reach with the decode width d,
IoU = min(L, d) / max(L, d) for a GT occurrence of L frames.
Detections overlapping an IGNORE region (verified-only GT) with IoU >= tau, or within r
for hits, are dropped, not counted as false positives.
"""
from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import roc_auc_score

from .. import contract as K


# ------------------------------------------------------------------ primitives ----
def iou(a0, a1, b0, b1) -> float:
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    union = max(a1, b1) - min(a0, b0)
    return inter / union if union > 0 else 0.0


def ap_ranked(y, s, w=None) -> float:
    """sklearn.metrics.average_precision_score(y, s, sample_weight=w), re-implemented."""
    y = np.asarray(y, np.float64)
    s = np.asarray(s, np.float64)
    w = np.ones_like(y) if w is None else np.asarray(w, np.float64)
    if (y * w).sum() <= 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    s, y, w = s[order], y[order], w[order]
    ends = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]       # last index of each tie group
    tps = np.cumsum(y * w)[ends]
    fps = np.cumsum((1 - y) * w)[ends]
    prec = tps / np.maximum(tps + fps, 1e-300)
    rec = tps / tps[-1]
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def ap_ranked_batch(y_sorted, s_sorted, W):
    """ap_ranked for many weight vectors W (B, n) over one fixed ranking (bootstrap)."""
    y = np.asarray(y_sorted, np.float64)
    ends = np.r_[np.flatnonzero(np.diff(s_sorted)), len(s_sorted) - 1]
    tps = np.cumsum(W * y, axis=1)[:, ends]
    fps = np.cumsum(W * (1 - y), axis=1)[:, ends]
    total = tps[:, -1:]
    prec = tps / np.maximum(tps + fps, 1e-300)
    rec = tps / np.where(total > 0, total, np.nan)
    drec = np.diff(np.concatenate([np.zeros((len(W), 1)), rec], 1), axis=1)
    return np.sum(drec * prec, axis=1)


def auc(y, s, w=None) -> float:
    y = np.asarray(y)
    if y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, s, sample_weight=w))


def ap_detections(tp, score, w, n_gt) -> float:
    """All-point interpolated AP of a ranked detection list (VOC)."""
    if n_gt <= 0:
        return float("nan")
    if not len(tp):
        return 0.0
    order = np.argsort(-np.asarray(score), kind="mergesort")
    tp = np.asarray(tp, np.float64)[order]
    w = np.asarray(w, np.float64)[order]
    ctp = np.cumsum(tp)
    cfp = np.cumsum((1 - tp) * w)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-300)
    mprec = np.maximum.accumulate(prec[::-1])[::-1]
    return float(np.sum(np.diff(np.r_[0.0, rec]) * mprec))


def ap_detections_batch(tp_sorted, wfp_sorted, counts_det, n_gt_b):
    """ap_detections for bootstrap replicates: counts_det (B, n) multiplicities."""
    counts_det = np.asarray(counts_det, np.float64)          # float32 would underflow 1e-300
    n_gt_b = np.asarray(n_gt_b, np.float64)
    ctp = np.cumsum(counts_det * tp_sorted, axis=1)
    cfp = np.cumsum(counts_det * (1 - tp_sorted) * wfp_sorted, axis=1)
    rec = ctp / np.maximum(n_gt_b[:, None], 1e-300)
    prec = ctp / np.maximum(ctp + cfp, 1e-300)
    mprec = np.maximum.accumulate(prec[:, ::-1], axis=1)[:, ::-1]
    drec = np.diff(np.concatenate([np.zeros((len(ctp), 1)), rec], 1), axis=1)
    out = np.sum(drec * mprec, axis=1)
    out[n_gt_b <= 0] = np.nan
    return out


# --------------------------------------------------------------------- matching ----
@dataclass
class ClassPool:
    """Everything the metrics need about one class (sentence rows, frames)."""
    cls: str
    pos: np.ndarray                      # sentence rows
    neg: np.ndarray
    gt: dict                             # sentence row -> [(f0, f1)]
    ignore: dict = field(default_factory=dict)
    neg_weight: float = 1.0
    width: float = 11.0                  # decode width d (oracle ceiling)
    mu: float = 0.0                      # z-normalisation (calibrate.py)
    sd: float = 1.0

    @property
    def n_gt(self) -> int:
        return sum(len(v) for v in self.gt.values())


def match(dsent, dstart, dend, dscore, gt, ignore, tau=None, radius=None):
    """Greedy one-to-one matching of one class's detections, in score order.

    -> (tp (n,), ignored (n,), matched [(sent, j) or None] per detection), input order.
    Greedy in score order means the matches of the detections above any threshold do not
    depend on the detections below it."""
    n = len(dscore)
    tp = np.zeros(n, np.int8)
    ign = np.zeros(n, bool)
    used = set()
    matched = [None] * n
    for i in np.argsort(-np.asarray(dscore), kind="mergesort"):
        s = int(dsent[i])
        c = (dstart[i] + dend[i]) / 2
        best, best_j = -np.inf, -1
        for j, (g0, g1) in enumerate(gt.get(s, ())):
            if (s, j) in used:
                continue
            if radius is None:
                q = iou(dstart[i], dend[i], g0, g1)
                ok = q >= tau
            else:
                q = -abs(c - (g0 + g1) / 2)
                ok = -q <= radius
            if ok and q > best:
                best, best_j = q, j
        if best_j >= 0:
            used.add((s, best_j))
            tp[i] = 1
            matched[i] = (s, best_j)
            continue
        for g0, g1 in ignore.get(s, ()):
            hit = (iou(dstart[i], dend[i], g0, g1) >= tau) if radius is None else \
                  (abs(c - (g0 + g1) / 2) <= radius)
            if hit:
                ign[i] = True
                break
    return tp, ign, matched


def oracle_recall(pool: ClassPool, tau: float):
    L = np.array([g1 - g0 for occ in pool.gt.values() for g0, g1 in occ], np.float64)
    if not len(L):
        return float("nan"), 0, 0
    q = np.minimum(L, pool.width) / np.maximum(L, pool.width)
    return float((q >= tau).mean()), int((q >= tau).sum()), len(L)


# ---------------------------------------------------------------------- evaluate ----
def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp > 0 else 0.0
    r = tp / (tp + fn) if tp + fn > 0 else 0.0
    f = 2 * p * r / (p + r) if p + r > 0 else 0.0
    return p, r, f


def nanmean(x):
    x = np.asarray(x, np.float64)
    return float(np.nanmean(x)) if np.isfinite(x).any() else float("nan")


def evaluate(pools, sent_max, det, threshold, taus=(0.25, 0.5, 0.75), hit_radii=(4, 8),
             sentence_speaker=None, keep_details=False) -> dict:
    """pools: list of ClassPool (one per evaluable class column k);
    sent_max: function (k, sentence rows) -> max window score (raw);
    det: Detections over all classes (det.cls = column k), raw scores;
    threshold: on z-normalised scores (calibrate.py)."""
    per_class, micro = [], {"y": [], "z": [], "w": []}
    loc = {t: {"tp": 0, "fp": 0.0, "fp_w": 0.0, "fn": 0, "ap": [], "ap_w": [], "f1": [],
               "p": [], "r": [], "oracle": [], "o_hit": 0, "o_n": 0} for t in taus}
    hits = {r: {"tp": 0, "fp": 0.0, "fn": 0, "ap": []} for r in hit_radii}
    sent_f1, by_len = [], {name: [0, 0] for _, _, name in K.LENGTH_BINS}
    order = np.argsort(det.cls, kind="stable")
    bounds = np.searchsorted(det.cls[order], np.arange(len(pools) + 1))
    spk_scores = {}
    for k, pool in enumerate(pools):
        rows = np.r_[pool.pos, pool.neg].astype(np.int64)
        if not len(rows):
            continue
        y = np.r_[np.ones(len(pool.pos)), np.zeros(len(pool.neg))]
        w = np.r_[np.ones(len(pool.pos)), np.full(len(pool.neg), pool.neg_weight)]
        smax = np.asarray(sent_max(k, rows), np.float64)
        z = (smax - pool.mu) / pool.sd
        rec = {"class": pool.cls, "n_pos": int(len(pool.pos)), "n_neg": int(len(pool.neg)),
               "n_gt": pool.n_gt, "prevalence": float(y.mean())}
        if len(pool.pos) and len(pool.neg):
            rec.update(ap=ap_ranked(y, smax), ap_reweighted=ap_ranked(y, smax, w),
                       auc=auc(y, smax), auc_reweighted=auc(y, smax, w))
            rec["ap_norm_prev"] = (rec["ap"] - rec["prevalence"]) / max(1 - rec["prevalence"], 1e-9)
            micro["y"].append(y)
            micro["z"].append(z)
            micro["w"].append(w)
        if len(pool.pos):
            pred = z >= threshold
            tp_s = int((pred & (y == 1)).sum())
            fp_s = int((pred & (y == 0)).sum())
            sent_f1.append(_prf(tp_s, fp_s, int(len(pool.pos)) - tp_s)[2])
            rec["sentence_f1"] = sent_f1[-1]
        if sentence_speaker is not None and len(pool.pos) and len(pool.neg):
            for spk in np.unique(sentence_speaker[rows]):
                m = sentence_speaker[rows] == spk
                if y[m].min() != y[m].max():
                    spk_scores.setdefault(spk, []).append(ap_ranked(y[m], smax[m]))

        sl = order[bounds[k]:bounds[k + 1]]
        in_pool = np.isin(det.sent[sl], rows)
        sl = sl[in_pool]
        dsent, dstart, dend, dscore = det.sent[sl], det.start[sl], det.end[sl], det.score[sl]
        dz = (dscore - pool.mu) / pool.sd
        neg_set = set(pool.neg.tolist())
        wfp = np.array([pool.neg_weight if s in neg_set else 1.0 for s in dsent])
        above = dz >= threshold
        for t in taus:
            tp, ign, matched = match(dsent, dstart, dend, dscore, pool.gt, pool.ignore, tau=t)
            keep = ~ign
            L = loc[t]
            if pool.n_gt:
                ap_t = ap_detections(tp[keep], dscore[keep], np.ones(keep.sum()), pool.n_gt)
                ap_tw = ap_detections(tp[keep], dscore[keep], wfp[keep], pool.n_gt)
                L["ap"].append(ap_t)
                L["ap_w"].append(ap_tw)
                rec[f"ap@{t}"] = ap_t
            sel = keep & above
            tp_n = int(tp[sel].sum())
            fp_n = int((1 - tp[sel]).sum())
            fn_n = pool.n_gt - tp_n
            L["tp"] += tp_n
            L["fp"] += fp_n
            L["fp_w"] += float(((1 - tp[sel]) * wfp[sel]).sum())
            L["fn"] += fn_n
            if pool.n_gt:
                p, r, f = _prf(tp_n, fp_n, fn_n)
                L["p"].append(p)
                L["r"].append(r)
                L["f1"].append(f)
                rec[f"recall@{t}"] = r
                o, oh, on = oracle_recall(pool, t)
                L["oracle"].append(o)
                L["o_hit"] += oh
                L["o_n"] += on
                rec[f"oracle@{t}"] = o
            if t == 0.5 and pool.n_gt:
                found = {matched[i] for i in np.flatnonzero(sel & (tp == 1))}
                for s, occ in pool.gt.items():
                    for j, (g0, g1) in enumerate(occ):
                        name = K.length_bin(int(g1 - g0))
                        by_len[name][0] += int((s, j) in found)
                        by_len[name][1] += 1
        for r in hit_radii:
            tp, ign, _ = match(dsent, dstart, dend, dscore, pool.gt, pool.ignore, radius=r)
            keep = ~ign
            H = hits[r]
            if pool.n_gt:
                H["ap"].append(ap_detections(tp[keep], dscore[keep], np.ones(keep.sum()),
                                             pool.n_gt))
            sel = keep & above
            H["tp"] += int(tp[sel].sum())
            H["fp"] += int((1 - tp[sel]).sum())
            H["fn"] += pool.n_gt - int(tp[sel].sum())
        per_class.append(rec)

    def col(name):
        return [r.get(name, np.nan) for r in per_class]

    out = {"n_classes": len(pools),
           "n_classes_ap": int(np.isfinite(col("ap")).sum()) if per_class else 0,
           "sentence": {"macro_ap": nanmean(col("ap")),
                        "macro_ap_reweighted": nanmean(col("ap_reweighted")),
                        "macro_auc": nanmean(col("auc")),
                        "macro_auc_reweighted": nanmean(col("auc_reweighted")),
                        "macro_prevalence": nanmean(col("prevalence")),
                        "macro_ap_norm_prev": nanmean(col("ap_norm_prev")),
                        "macro_f1_at_threshold": nanmean(sent_f1)}}
    if micro["y"]:
        y, z, w = (np.concatenate(micro[k]) for k in ("y", "z", "w"))
        out["sentence"].update(micro_ap=ap_ranked(y, z), micro_ap_reweighted=ap_ranked(y, z, w),
                               micro_auc=auc(y, z), micro_auc_reweighted=auc(y, z, w))
    out["localisation"] = {}
    for t, L in loc.items():
        p, r, f = _prf(L["tp"], L["fp"], L["fn"])
        pw, _, fw = _prf(L["tp"], L["fp_w"], L["fn"])
        out["localisation"][str(t)] = {
            "map": nanmean(L["ap"]), "map_reweighted": nanmean(L["ap_w"]),
            "p_micro": p, "r_micro": r, "f1_micro": f,
            "p_micro_reweighted": pw, "f1_micro_reweighted": fw,
            "p_macro": nanmean(L["p"]), "r_macro": nanmean(L["r"]),
            "f1_macro": nanmean(L["f1"]),
            "oracle_recall_macro": nanmean(L["oracle"]),
            "oracle_recall_micro": L["o_hit"] / L["o_n"] if L["o_n"] else float("nan")}
    out["hit"] = {}
    for r, H in hits.items():
        p, rr, f = _prf(H["tp"], H["fp"], H["fn"])
        out["hit"][str(r)] = {"ap": nanmean(H["ap"]), "p_micro": p, "r_micro": rr, "f1_micro": f}
    out["recall@0.5_by_length"] = {k: (v[0] / v[1] if v[1] else float("nan"), v[1])
                                   for k, v in by_len.items()}
    out["per_speaker_macro_ap"] = {str(s): (nanmean(v), len(v)) for s, v in spk_scores.items()}
    out["threshold"] = float(threshold)
    if keep_details:
        out["per_class"] = per_class
    return out
