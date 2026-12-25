"""Stage B glue: persisted window scores + GT -> calibrated detections -> metrics.

Pure functions of persisted arrays (window embeddings / logits, prototypes) and the GT
files: no model is built or called here, so `--gt verified` re-scores in seconds.

  calibrate_val  on VAL (auto GT): per score type, z-neg stats and the macro-F1 threshold;
                 per NMS radius, val mAP@0.5. Picks the score type (val macro sentence
                 AP) and the radius (val mAP@0.5) -> thresholds.json
  evaluate_test  on TEST with the chosen GT: main config, both decode modes (+ the
                 window-span diagnostic), every score type, null baselines, the
                 oracle-on-test threshold, bootstrap CIs.
"""
from dataclasses import dataclass

import numpy as np

from .. import contract as K
from ..evaluation import bootstrap as BS
from ..evaluation.baselines import NULLS, average, null_scores
from ..evaluation.spotting_metrics import ClassPool, evaluate, match
from . import calibrate as CAL
from . import decode as D
from . import gt as G
from . import windows as WIN
from .scoring import SCORE_TYPES, scores


@dataclass
class SpotInputs:
    split: str
    table: object
    win: object
    slices: np.ndarray
    centres: np.ndarray
    n_frames: np.ndarray
    row_of: dict
    speaker: np.ndarray

    @classmethod
    def make(cls, split, table, W, stride):
        win = WIN.load_or_build(split, table, W, stride)
        return cls(split, table, win, WIN.sentence_slices(win), win.centre.to_numpy(),
                   table.n_frames.astype(np.int64), table.row_of(), table.speaker)


def sentence_max_matrix(S, inp: SpotInputs) -> np.ndarray:
    starts = inp.slices[:, 0]
    return np.maximum.reduceat(S, starts, axis=0) if len(S) else np.zeros((0, S.shape[1]))


def smax_from(M):
    return lambda k, rows: M[np.asarray(rows, np.int64), k]


def build_pools(gt: G.GroundTruth, names, inp: SpotInputs, widths: dict, neg_w: dict,
                verified_shift: float = 0.0):
    """verified_shift > 0 moves the hand-corrected spans that many frames EARLIER, onto the
    Whisper time base the models were trained on; auto spans are on it already."""
    def span(a, b, verified, n):
        if not (verified and verified_shift):
            return a, b
        a = max(0.0, a - verified_shift)
        return a, min(float(n), max(a + 1.0, b - verified_shift))

    pools = []
    allowed = set(gt.classes)
    for name in names:
        if name not in allowed:
            pools.append(ClassPool(name, np.zeros(0, np.int64), np.zeros(0, np.int64), {},
                                   width=widths.get(name, 11.0)))
            continue
        pos, neg = gt.pool(name)
        g = {inp.row_of[c]: [span(a, b, ver, inp.n_frames[inp.row_of[c]]) for a, b, ver in occ]
             for c, occ in gt.positives.get(name, {}).items() if c in inp.row_of}
        ign = {inp.row_of[c]: occ for c, occ in gt.ignore.get(name, {}).items()
               if c in inp.row_of}
        pools.append(ClassPool(
            name, np.array([inp.row_of[c] for c in pos if c in inp.row_of], np.int64),
            np.array([inp.row_of[c] for c in neg if c in inp.row_of], np.int64), g, ign,
            neg_weight=neg_w.get(name, 1.0), width=float(widths.get(name, 11.0))))
    return pools


def detections(S, inp, pools, mode, W, radius):
    return D.decode_pools(S, inp.slices, inp.centres, inp.n_frames,
                          [np.r_[p.pos, p.neg] for p in pools], [p.width for p in pools],
                          mode, W, radius)


def run_config(S, inp, pools, mode, W, radius, threshold, details=False):
    M = sentence_max_matrix(S, inp)
    det = detections(S, inp, pools, mode, W, radius)
    m = evaluate(pools, smax_from(M), det, threshold, sentence_speaker=inp.speaker,
                 keep_details=details)
    return m, det, M


def calibrate_val(S_by_type: dict, inp: SpotInputs, pools, spot_cfg: dict, W: int) -> dict:
    """-> thresholds.json content (score type, radius, threshold, per-class stats)."""
    out = {"per_score_type": {}, "decode": "class_median",
           "score_norm": spot_cfg.get("score_norm", "zneg")}
    for st, S in S_by_type.items():
        M = sentence_max_matrix(S, inp)
        stats = CAL.zneg_stats(pools, smax_from(M), out["score_norm"])
        th, f1 = CAL.best_threshold(pools, smax_from(M), int(spot_cfg.get("threshold_grid", 400)))
        rec = {"threshold": th, "val_macro_f1": f1, "stats": stats, "radius": {}}
        for r in spot_cfg.get("nms_radii", [8]):
            det = detections(S, inp, pools, "class_median", W, r)
            m = evaluate(pools, smax_from(M), det, th, taus=(0.5,), hit_radii=())
            rec["radius"][str(r)] = {"val_map@0.5": m["localisation"]["0.5"]["map"],
                                     "val_macro_ap": m["sentence"]["macro_ap"]}
        rec["val_macro_ap"] = next(iter(rec["radius"].values()))["val_macro_ap"]
        rec["best_radius"] = int(max(rec["radius"], key=lambda r: _nz(rec["radius"][r]["val_map@0.5"])))
        out["per_score_type"][st] = rec
    best = max(out["per_score_type"], key=lambda s: _nz(out["per_score_type"][s]["val_macro_ap"]))
    chosen = out["per_score_type"][best]
    out.update(score_type=best, nms_radius=chosen["best_radius"],
               threshold=chosen["threshold"], stats=chosen["stats"])
    return out


def _nz(x):
    return -1.0 if x is None or not np.isfinite(x) else x


def det_table(det, pools, inp, threshold, tau=0.5):
    """Detections of the main config as rows for detections_<gt_tag>.csv."""
    rows = []
    for k, p in enumerate(pools):
        sel = np.flatnonzero(det.cls == k)
        if not len(sel):
            continue
        tp, ign, _ = match(det.sent[sel], det.start[sel], det.end[sel], det.score[sel],
                           p.gt, p.ignore, tau=tau)
        for j, i in enumerate(sel):
            z = (det.score[i] - p.mu) / p.sd
            rows.append((p.cls, inp.table.clip_id[det.sent[i]], round(float(det.score[i]), 5),
                         round(float(z), 4), round(float(det.start[i]), 2),
                         round(float(det.end[i]), 2), round(float(det.centre[i]), 2),
                         int(z >= threshold), int(tp[j]), int(ign[j])))
    import pandas as pd
    return pd.DataFrame(rows, columns=["class", "clip_id", "score", "z", "start_frame",
                                       "end_frame", "centre", "above_threshold", "tp@0.5",
                                       "ignored"])


def evaluate_test(S_by_type: dict, thr: dict, inp: SpotInputs, pools, spot_cfg: dict, W: int,
                  null_inputs=None, seed=2026):
    """All test metrics of one run / modality for one GT. S_by_type: test window scores."""
    st, radius = thr["score_type"], int(thr["nms_radius"])
    CAL.apply_stats(pools, thr["stats"])
    th = float(thr["threshold"])
    taus = tuple(spot_cfg.get("taus", (0.25, 0.5, 0.75)))
    radii = tuple(spot_cfg.get("hit_radii", (4, 8)))
    S = S_by_type[st]
    out = {"score_type": st, "nms_radius": radius, "threshold": th, "decode": {}}
    main, det, M = None, None, None
    for mode in list(spot_cfg.get("decode_modes", ["class_median"])) + ["window"]:
        m, d, Mx = run_config(S, inp, pools, mode, W, radius, th, details=(mode == "class_median"))
        m["diagnostic_only"] = mode == "window"
        out["decode"][mode] = m
        if mode == "class_median":
            main, det, M = m, d, Mx
    out["main"] = "class_median"
    # every score type with its own val calibration (radius of the chosen type)
    out["score_types"] = {}
    for s2, S2 in S_by_type.items():
        rec = thr["per_score_type"].get(s2)
        if rec is None:
            continue
        CAL.apply_stats(pools, rec["stats"])
        m2, _, _ = run_config(S2, inp, pools, "class_median", W, radius, rec["threshold"])
        out["score_types"][s2] = {"macro_ap": m2["sentence"]["macro_ap"],
                                  "map@0.5": m2["localisation"]["0.5"]["map"],
                                  "f1@0.5": m2["localisation"]["0.5"]["f1_micro"]}
    CAL.apply_stats(pools, thr["stats"])
    # oracle-on-test threshold (labelled: NOT a valid operating point)
    oth, of1 = CAL.best_threshold(pools, smax_from(M), int(spot_cfg.get("threshold_grid", 400)))
    out["oracle_on_test"] = {"threshold": oth, "macro_sentence_f1": of1,
                             "val_threshold_macro_sentence_f1":
                                 main["sentence"]["macro_f1_at_threshold"]}
    # bootstrap over test sentences
    B = int(spot_cfg.get("bootstrap", 1000))
    if B:
        cnt = BS.counts(len(inp.n_frames), B, seed)
        aps = BS.macro_sentence_ap(pools, smax_from(M), cnt)
        dets = {}
        for k, p in enumerate(pools):
            sel = np.flatnonzero(det.cls == k)
            sel = sel[np.isin(det.sent[sel], np.r_[p.pos, p.neg])]
            tp, ign, _ = match(det.sent[sel], det.start[sel], det.end[sel], det.score[sel],
                               p.gt, p.ignore, tau=0.5)
            keep = ~ign
            dets[k] = (det.sent[sel][keep], det.score[sel][keep], tp[keep],
                       np.ones(int(keep.sum())))
        maps = BS.map_at(pools, dets, cnt)
        out["bootstrap"] = {"B": B, "seed": seed, "macro_ap_ci95": BS.ci(aps),
                            "map@0.5_ci95": BS.ci(maps)}
    # null baselines through the identical pipeline, calibrated on val the same way
    if null_inputs is not None:
        out["null"] = {}
        for kind in NULLS:
            reps = []
            for r in range(int(spot_cfg.get("null_repeats", 5))):
                rec = null_inputs(kind, seed + 1000 * (r + 1))
                CAL.apply_stats(pools, rec["stats"])
                m3, _, _ = run_config(rec["S_test"], inp, pools, "class_median", W, radius,
                                      rec["threshold"])
                reps.append({"sentence": m3["sentence"],
                             "localisation": {"0.5": m3["localisation"]["0.5"]}})
            out["null"][kind] = average(reps)
        CAL.apply_stats(pools, thr["stats"])
        rnd = out["null"]["random_scores"]["sentence"]["macro_ap"]
        ap = main["sentence"]["macro_ap"]
        out["macro_ap_vs_random_null"] = (ap - rnd) / (1 - rnd) if np.isfinite(rnd) and rnd < 1 \
            else float("nan")
    return out, det, M


def calibrate_null(kind, seed, cols, val, test, val_pools, spot_cfg, W, radius):
    """A null baseline's val calibration + its test scores (for evaluate_test)."""
    S_val = null_scores(kind, cols, val.get("emb"), val.get("protos"), val["n"], seed)
    S_test = null_scores(kind, cols, test.get("emb"), test.get("protos"), test["n"], seed + 1)
    M = sentence_max_matrix(S_val, val["inp"])
    stats = CAL.zneg_stats(val_pools, smax_from(M), spot_cfg.get("score_norm", "zneg"))
    th, _ = CAL.best_threshold(val_pools, smax_from(M), int(spot_cfg.get("threshold_grid", 400)))
    return {"S_test": S_test, "stats": stats, "threshold": th}


def class_widths(train_table, ci) -> dict:
    """Median core length (train frames) per class name: the class_median decode width."""
    out = {}
    cl = train_table.core1 - train_table.core0
    for i, name in enumerate(ci.names):
        v = cl[train_table.label == i]
        out[name] = float(np.median(v)) if len(v) else 11.0
    return out


__all__ = ["SpotInputs", "build_pools", "calibrate_val", "evaluate_test", "class_widths",
           "SCORE_TYPES", "scores", "K"]
