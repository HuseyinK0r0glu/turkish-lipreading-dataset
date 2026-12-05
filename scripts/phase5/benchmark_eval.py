"""Official scorer of the Turkish News Lip Reading Spotting Benchmark (plan §4.7).

Standalone: numpy, pandas and scikit-learn only, no repository code, so it ships inside
the dataset release as it is. It reads the release metadata from --data (the release
folder: words_<split>.csv, sentences_test.csv, spotting_gt/).

Word classification
    python benchmark_eval.py words --pred predictions.csv --labeling lemma
  predictions.csv: clip_id, pred_1[, pred_2 ... pred_5]   (class names, best first)
  Scored on the in-vocabulary clips of the split (default test). A clip without a
  prediction counts as wrong. -> Top-1, Top-5, macro Top-1 (mean of per-class Top-1),
  per-speaker Top-1.

Word spotting
    python benchmark_eval.py spotting --detections det.csv --labeling lemma --gt verified
  det.csv: class, clip_id, start_frame, end_frame, score[, positive]
    frames are 25 fps frame indices of the sentence clip, [start, end); `positive` (0/1)
    marks the detections at your operating point (P/R/F1); without it every detection
    counts. Optional --sentence-scores s.csv (class, clip_id, score): the sentence-level
    score for AP/AUC; default = the best detection score of that class in that sentence.
  Ground truth: spotting_gt/resolved/<gt>_<labeling>.csv (auto = ASR word timings;
  verified = auto with the hand-checked test occurrences applied; verified-only = only
  hand-checked occurrences, the unchecked ones are ignore regions). Per class the pool is
  its positive sentences plus its sampled negatives; each sampled negative stands for
  `neg_weight` sentences in the reweighted view.
  -> sentence level: macro AP and ROC-AUC (sampled and reweighted), prevalence-normalised AP;
     localisation at IoU 0.25 / 0.5 / 0.75: mAP (all-point interpolated, macro over
     classes), P / R / F1 at the operating point (micro and macro); IoU-free hits (centre
     within 4 / 8 frames): AP, P / R / F1.

The definitions are those of the Phase 4 evaluation code (lipspot.evaluation.
spotting_metrics); the repository's tests check that both give the same numbers.
Output: JSON on stdout (or --out file).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

TAUS = (0.25, 0.5, 0.75)
HIT_RADII = (4, 8)


# ------------------------------------------------------------------ primitives ----
def iou(a0, a1, b0, b1) -> float:
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    union = max(a1, b1) - min(a0, b0)
    return inter / union if union > 0 else 0.0


def ap_ranked(y, s, w=None) -> float:
    """sklearn.metrics.average_precision_score(y, s, sample_weight=w)."""
    y = np.asarray(y, np.float64)
    s = np.asarray(s, np.float64)
    w = np.ones_like(y) if w is None else np.asarray(w, np.float64)
    if (y * w).sum() <= 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    s, y, w = s[order], y[order], w[order]
    ends = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tps = np.cumsum(y * w)[ends]
    fps = np.cumsum((1 - y) * w)[ends]
    prec = tps / np.maximum(tps + fps, 1e-300)
    rec = tps / tps[-1]
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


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


def match(dsent, dstart, dend, dscore, gt, ignore, tau=None, radius=None):
    """Greedy one-to-one matching in score order -> (tp, ignored) in input order."""
    n = len(dscore)
    tp = np.zeros(n, np.int8)
    ign = np.zeros(n, bool)
    used = set()
    for i in np.argsort(-np.asarray(dscore), kind="mergesort"):
        s = dsent[i]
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
            continue
        for g0, g1 in ignore.get(s, ()):
            hit = (iou(dstart[i], dend[i], g0, g1) >= tau) if radius is None else \
                  (abs(c - (g0 + g1) / 2) <= radius)
            if hit:
                ign[i] = True
                break
    return tp, ign


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp > 0 else 0.0
    r = tp / (tp + fn) if tp + fn > 0 else 0.0
    f = 2 * p * r / (p + r) if p + r > 0 else 0.0
    return p, r, f


def nanmean(x):
    x = np.asarray(x, np.float64)
    return float(np.nanmean(x)) if np.isfinite(x).any() else float("nan")


# ------------------------------------------------------------------------ words ----
def score_words(data: Path, pred_csv: Path, labeling: str, split: str = "test") -> dict:
    w = pd.read_csv(data / f"words_{split}.csv", dtype=str, keep_default_na=False)
    w = w[w[f"in_vocab_{labeling}"] == "1"]
    truth = dict(zip(w.clip_id, w[f"label_{labeling}"]))
    p = pd.read_csv(pred_csv, dtype=str, keep_default_na=False)
    cols = [c for c in p.columns if c.startswith("pred_")]
    cols = sorted(cols, key=lambda c: int(c.split("_")[1]))
    if "clip_id" not in p.columns or not cols:
        raise SystemExit("predictions need columns clip_id, pred_1[, pred_2 ...]")
    preds = {r[0]: list(r[1:]) for r in p[["clip_id"] + cols].itertuples(index=False)}
    hit1 = np.array([preds.get(c, [""])[0] == y for c, y in truth.items()])
    hit5 = np.array([y in preds.get(c, [])[:5] for c, y in truth.items()])
    df = pd.DataFrame({"label": list(truth.values()), "hit": hit1,
                       "speaker": w.speaker_id.to_numpy()})
    unknown = sorted(set(preds) - set(truth))
    return {"task": "words", "labeling": labeling, "split": split, "n": int(len(truth)),
            "predicted": int(sum(c in preds for c in truth)),
            "ignored_unknown_clip_ids": len(unknown),
            "top1": float(hit1.mean()) if len(hit1) else float("nan"),
            "top5": float(hit5.mean()) if len(hit5) else float("nan"),
            "macro_top1": float(df.groupby("label").hit.mean().mean()) if len(df) else
            float("nan"),
            "per_speaker_top1": {k: float(v) for k, v in df.groupby("speaker").hit.mean().items()}}


# --------------------------------------------------------------------- spotting ----
def load_gt(data: Path, tag: str, labeling: str):
    path = data / "spotting_gt" / "resolved" / f"{tag}_{labeling}.csv"
    if not path.exists():
        raise SystemExit(f"no ground truth {path.as_posix()}")
    g = pd.read_csv(path, dtype={"class": str, "clip_id": str, "kind": str},
                    keep_default_na=False)
    pools = {}
    for cls, gc in g.groupby("class", sort=True):
        pos = gc[gc.kind == "pos"]
        neg = gc[gc.kind == "neg"]
        ign = gc[gc.kind == "ignore"]
        occ = {}
        for r in pos.itertuples(index=False):
            occ.setdefault(r.clip_id, []).append((float(r.start_frame), float(r.end_frame)))
        ig = {}
        for r in ign.itertuples(index=False):
            ig.setdefault(r.clip_id, []).append((float(r.start_frame), float(r.end_frame)))
        nw = pd.to_numeric(neg.neg_weight, errors="coerce")
        pools[cls] = {"pos": sorted(occ), "neg": sorted(set(neg.clip_id) - set(occ)),
                      "gt": occ, "ignore": ig,
                      "neg_weight": float(nw.iloc[0]) if len(nw) and np.isfinite(nw.iloc[0])
                      else 1.0}
    return pools


def score_spotting(data: Path, det_csv: Path, labeling: str, gt_tag: str,
                   sentence_scores: Path = None, taus=TAUS, hit_radii=HIT_RADII) -> dict:
    pools = load_gt(data, gt_tag, labeling)
    det = pd.read_csv(det_csv, dtype={"class": str, "clip_id": str}, keep_default_na=False)
    need = ["class", "clip_id", "start_frame", "end_frame", "score"]
    miss = [c for c in need if c not in det.columns]
    if miss:
        raise SystemExit(f"detections: missing column(s) {miss}")
    for c in ("start_frame", "end_frame", "score"):
        det[c] = det[c].astype(float)
    det["positive"] = det["positive"].astype(int) if "positive" in det.columns else 1
    ss = None
    if sentence_scores is not None:
        s = pd.read_csv(sentence_scores, dtype={"class": str, "clip_id": str},
                        keep_default_na=False)
        ss = {(c, k): float(v) for c, k, v in zip(s["class"], s.clip_id, s.score)}
    by_cls = {c: g for c, g in det.groupby("class", sort=False)}
    per_class = []
    loc = {t: {"tp": 0, "fp": 0, "fn": 0, "ap": [], "ap_w": [], "p": [], "r": [], "f1": []}
           for t in taus}
    hits = {r: {"tp": 0, "fp": 0, "fn": 0, "ap": []} for r in hit_radii}
    for cls, pool in pools.items():
        rows = pool["pos"] + pool["neg"]
        if not rows:
            continue
        in_pool = set(rows)
        d = by_cls.get(cls, det.iloc[0:0])
        d = d[d.clip_id.isin(in_pool)]
        y = np.r_[np.ones(len(pool["pos"])), np.zeros(len(pool["neg"]))]
        w = np.r_[np.ones(len(pool["pos"])), np.full(len(pool["neg"]), pool["neg_weight"])]
        best = d.groupby("clip_id").score.max().to_dict()
        floor = (min(best.values()) - 1.0) if best else 0.0
        if ss is not None:
            smax = np.array([ss.get((cls, c), floor) for c in rows])
        else:
            smax = np.array([best.get(c, floor) for c in rows])
        n_gt = sum(len(v) for v in pool["gt"].values())
        rec = {"class": cls, "n_pos": len(pool["pos"]), "n_neg": len(pool["neg"]),
               "n_gt": n_gt, "prevalence": float(y.mean())}
        if len(pool["pos"]) and len(pool["neg"]):
            rec.update(ap=ap_ranked(y, smax), ap_reweighted=ap_ranked(y, smax, w),
                       auc=auc(y, smax), auc_reweighted=auc(y, smax, w))
            rec["ap_norm_prev"] = (rec["ap"] - rec["prevalence"]) / max(1 - rec["prevalence"],
                                                                         1e-9)
        dsent = d.clip_id.to_numpy()
        d0, d1 = d.start_frame.to_numpy(), d.end_frame.to_numpy()
        sc = d.score.to_numpy()
        above = d.positive.to_numpy() == 1
        neg_set = set(pool["neg"])
        wfp = np.array([pool["neg_weight"] if s in neg_set else 1.0 for s in dsent])
        for t in taus:
            tp, ign = match(dsent, d0, d1, sc, pool["gt"], pool["ignore"], tau=t)
            keep = ~ign
            L = loc[t]
            if n_gt:
                ap_t = ap_detections(tp[keep], sc[keep], np.ones(keep.sum()), n_gt)
                L["ap"].append(ap_t)
                L["ap_w"].append(ap_detections(tp[keep], sc[keep], wfp[keep], n_gt))
                rec[f"ap@{t}"] = ap_t
            sel = keep & above
            tp_n = int(tp[sel].sum())
            fp_n = int((1 - tp[sel]).sum())
            L["tp"] += tp_n
            L["fp"] += fp_n
            L["fn"] += n_gt - tp_n
            if n_gt:
                p, r, f = prf(tp_n, fp_n, n_gt - tp_n)
                L["p"].append(p)
                L["r"].append(r)
                L["f1"].append(f)
        for r in hit_radii:
            tp, ign = match(dsent, d0, d1, sc, pool["gt"], pool["ignore"], radius=r)
            keep = ~ign
            H = hits[r]
            if n_gt:
                H["ap"].append(ap_detections(tp[keep], sc[keep], np.ones(keep.sum()), n_gt))
            sel = keep & above
            H["tp"] += int(tp[sel].sum())
            H["fp"] += int((1 - tp[sel]).sum())
            H["fn"] += n_gt - int(tp[sel].sum())
        per_class.append(rec)

    def col(name):
        return [r.get(name, np.nan) for r in per_class]

    out = {"task": "spotting", "labeling": labeling, "gt": gt_tag, "n_classes": len(pools),
           "n_classes_ap": int(np.isfinite(col("ap")).sum()) if per_class else 0,
           "sentence": {"macro_ap": nanmean(col("ap")),
                        "macro_ap_reweighted": nanmean(col("ap_reweighted")),
                        "macro_auc": nanmean(col("auc")),
                        "macro_auc_reweighted": nanmean(col("auc_reweighted")),
                        "macro_prevalence": nanmean(col("prevalence")),
                        "macro_ap_norm_prev": nanmean(col("ap_norm_prev"))},
           "localisation": {}, "hit": {}}
    for t, L in loc.items():
        p, r, f = prf(L["tp"], L["fp"], L["fn"])
        out["localisation"][str(t)] = {"map": nanmean(L["ap"]),
                                       "map_reweighted": nanmean(L["ap_w"]),
                                       "p_micro": p, "r_micro": r, "f1_micro": f,
                                       "p_macro": nanmean(L["p"]), "r_macro": nanmean(L["r"]),
                                       "f1_macro": nanmean(L["f1"])}
    for r, H in hits.items():
        p, rr, f = prf(H["tp"], H["fp"], H["fn"])
        out["hit"][str(r)] = {"ap": nanmean(H["ap"]), "p_micro": p, "r_micro": rr,
                              "f1_micro": f}
    out["per_class"] = per_class
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("task", choices=("words", "spotting"))
    ap.add_argument("--data", type=Path, default=Path(__file__).resolve().parent,
                    help="the release folder (default: where this script is)")
    ap.add_argument("--labeling", choices=("lemma", "surface"), default="lemma")
    ap.add_argument("--split", default="test", help="words only: val or test")
    ap.add_argument("--pred", type=Path, help="words: predictions CSV")
    ap.add_argument("--detections", type=Path, help="spotting: detections CSV")
    ap.add_argument("--sentence-scores", type=Path, default=None)
    ap.add_argument("--gt", choices=("auto", "verified", "verified-only"), default="auto")
    ap.add_argument("--per-class", action="store_true", help="spotting: keep per-class rows")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    if args.task == "words":
        if not args.pred:
            ap.error("words needs --pred")
        res = score_words(args.data, args.pred, args.labeling, args.split)
    else:
        if not args.detections:
            ap.error("spotting needs --detections")
        res = score_spotting(args.data, args.detections, args.labeling, args.gt,
                             args.sentence_scores)
        if not args.per_class:
            res.pop("per_class", None)
    text = json.dumps(res, ensure_ascii=False, indent=2, default=float)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    else:
        sys.stdout.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
