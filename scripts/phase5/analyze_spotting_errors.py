"""Phase 5 step 7 (plan §3.7): what the spotters get wrong, on test sentences.

Reads, per main run and inference modality, Phase 4's `spotting/detections_<gt>.csv`
(every decoded detection of the main configuration, with its z-score and whether it is
above the val-calibrated threshold) and `metrics/per_class_spotting_<gt>.csv`, the active
ground truth through Phase 4's own loader (lipspot.spotting.gt, so auto / verified /
verified-only mean exactly what they mean there) and the test sentence `word_spans`.
Writes artifacts/phase5/analysis/spotting_errors/:

  occurrences_<run>_<mod>.csv.gz   one row per GT occurrence: found at IoU >= 0.5 above the
                                   threshold, best IoU, length, edge position, sentence
                                   pose / face size, class features
  false_positives_<run>_<mod>.csv.gz   above-threshold detections that match nothing,
                                   with the word under the detection centre and a category
  fp_categories.csv                share of each false-positive category per run
  misses_by.csv                    recall@0.5 by core length, edge, characters, syllables,
                                   |yaw| / centred pitch quintile, face height
  per_class_ap_features.csv        per-class AP + train count, syllables, viseme density
  per_class_spearman.csv           rank correlation of per-class AP with those features

False-positive categories, first match wins:
  localisation        the class occurs in that sentence and the detection overlaps it
                      (IoU > 0) or its centre is within 8 frames of the occurrence centre
  class_word_unlabelled  the transcript has the class word there but the active GT does
                      not count it (e.g. a verified-absent ASR occurrence)
  morph               surface labeling: the word under the centre has the class's lemma
  viseme_identical    the word under the centre has the class's viseme string
  viseme_ed1          ... at viseme edit distance 1
  other_word          any other word under the centre
  no_word             no word within 4 frames of the centre (pause / clip edge)

    uv run python scripts/phase5/analyze_spotting_errors.py --gt auto
"""
import argparse
import json

import numpy as np
import pandas as pd

import common as C
import visemes as V

OUT = "spotting_errors"
FP_CATS = ("localisation", "class_word_unlabelled", "morph", "viseme_identical", "viseme_ed1",
           "other_word", "no_word")
NEAR_WORD = 4
NEAR_OCC = 8


def iou(a0, a1, b0, b1):
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    union = max(a1, b1) - min(a0, b0)
    return inter / union if union > 0 else 0.0


def sentence_table():
    path = C.require(C.phase3() / "sentence_test.csv", "scripts/phase3/build_spotting_set.py")
    head = pd.read_csv(path, nrows=0).columns
    cols = [c for c in ["clip_id", "speaker_id", "n_frames", "n_words", "word_spans",
                        "mean_yaw", "mean_pitch", "face_height_px", "npz_path"] if c in head]
    s = C.read_csv(path, usecols=cols)
    if "n_words" in s.columns:
        s = s[s.n_words.astype(int) > 0].reset_index(drop=True)   # as Phase 4's table
    s["n_frames"] = s.n_frames.astype(int)
    for c in ["mean_yaw", "mean_pitch", "face_height_px"]:
        s[c] = pd.to_numeric(s[c], errors="coerce") if c in s.columns else np.nan
    s["abs_yaw"] = s.mean_yaw.abs()
    s["pitch_c"] = s.mean_pitch - s.groupby("speaker_id").mean_pitch.transform("median")
    return s


def spans_frames(word_spans: str):
    out = []
    for w in json.loads(word_spans or "[]"):
        f0 = int(round(float(w["start_sec"]) * C.FPS))
        f1 = max(f0 + 1, int(round(float(w["end_sec"]) * C.FPS)))
        out.append((f0, f1, str(w.get("surface_form", "")), str(w.get("lemma", ""))))
    return out


def word_under(spans, centre):
    best, dist = None, NEAR_WORD + 1
    for f0, f1, sf, lm in spans:
        if f0 <= centre < f1:
            return sf, lm
        d = min(abs(centre - f0), abs(centre - (f1 - 1)))
        if d < dist:
            best, dist = (sf, lm), d
    return best if dist <= NEAR_WORD else (None, None)


def lemma_map():
    p = C.phase3() / "surface_to_lemma.csv"
    if not p.exists():
        return {}
    s = C.read_csv(p)
    s["n"] = pd.to_numeric(s["n"], errors="coerce").fillna(0)
    best = s.sort_values(["surface", "n"], ascending=[True, False]).drop_duplicates("surface")
    return dict(zip(best["surface"], best["lemma"]))


def classify_fp(cls, labeling, occ, spans, centre, d0, d1, s2l):
    for g0, g1 in occ:
        if iou(d0, d1, g0, g1) > 0 or abs(centre - (g0 + g1) / 2) <= NEAR_OCC:
            return "localisation", None
    sf, lm = word_under(spans, centre)
    if sf is None:
        return "no_word", None
    wc = C.surface_class(sf) if labeling == "surface" else C.turkish_lower(lm or sf)
    if wc == cls:
        return "class_word_unlabelled", sf
    if labeling == "surface":
        cls_lemma = s2l.get(cls)
        if cls_lemma and C.turkish_lower(lm or "") == cls_lemma:
            return "morph", sf
    va, vb = V.viseme_string(cls), V.viseme_string(wc)
    if va == vb:
        return "viseme_identical", sf
    if V.edit_distance(va, vb, cap=1) == 1:
        return "viseme_ed1", sf
    return "other_word", sf


def analyse_run(run, mod, tag, sents, s2l, rep):
    from lipspot.evaluation.spotting_metrics import match
    from lipspot.spotting import gt as G
    sfx = run.sfx(mod)
    det_path = run.dir / "spotting" / f"detections_{tag}{sfx}.csv"
    if not det_path.exists():
        rep(f"  {run.name} {mod}: no detections_{tag}{sfx}.csv - skipped")
        return None, None
    det = pd.read_csv(det_path, keep_default_na=False, dtype={"class": str, "clip_id": str})
    n_frames = dict(zip(sents.clip_id, sents.n_frames))
    gt = G.load(tag, "test", run.labeling, n_frames)
    evaluable = set(G.evaluable_classes(run.labeling))
    row_of = {c: i for i, c in enumerate(sents.clip_id)}
    spans = {}
    sent = sents.set_index("clip_id")
    occ_rows, fp_rows = [], []
    feats = {}
    for cls in sorted(evaluable & set(gt.classes)):
        pos, neg = gt.pool(cls)
        pool_rows = {row_of[c] for c in pos + neg if c in row_of}
        g = {row_of[c]: [(a, b) for a, b, _ in occ]
             for c, occ in gt.positives.get(cls, {}).items() if c in row_of}
        ver = {(row_of[c], j): v for c, occ in gt.positives.get(cls, {}).items()
               if c in row_of for j, (_, _, v) in enumerate(occ)}
        ign = {row_of[c]: occ for c, occ in gt.ignore.get(cls, {}).items() if c in row_of}
        d = det[det["class"] == cls]
        d = d[d.clip_id.map(lambda c: row_of.get(c, -1) in pool_rows)]
        ds = d.clip_id.map(row_of).to_numpy(np.int64)
        d0 = d.start_frame.astype(float).to_numpy()
        d1 = d.end_frame.astype(float).to_numpy()
        sc = d.score.astype(float).to_numpy()
        above = d.above_threshold.astype(int).to_numpy() == 1
        tp, ignored, matched = match(ds, d0, d1, sc, g, ign, tau=0.5)
        found = {matched[i] for i in np.flatnonzero(above & (tp == 1) & ~ignored)}
        if cls not in feats:
            feats[cls] = (len(C.letters(cls)), C.syllables(cls))
        chars, syl = feats[cls]
        for s, occ in g.items():
            clip = sents.clip_id.iat[s]
            sel = above & (ds == s)
            for j, (a, b) in enumerate(occ):
                best = max([iou(d0[i], d1[i], a, b) for i in np.flatnonzero(sel)], default=0.0)
                occ_rows.append((cls, clip, j, a, b, b - a, C.length_bin(b - a),
                                 int(a == 0 or b >= n_frames[clip]),
                                 int(ver.get((s, j), 0)), int((s, j) in found), round(best, 4),
                                 chars, syl))
        for i in np.flatnonzero(above & (tp == 0) & ~ignored):
            s = int(ds[i])
            clip = sents.clip_id.iat[s]
            if clip not in spans:
                spans[clip] = spans_frames(sent.at[clip, "word_spans"])
            centre = (d0[i] + d1[i]) / 2
            cat, word = classify_fp(cls, run.labeling, g.get(s, []), spans[clip], centre,
                                    d0[i], d1[i], s2l)
            fp_rows.append((cls, clip, round(float(d0[i]), 2), round(float(d1[i]), 2),
                            round(float(sc[i]), 5), int(s in g), cat, word or ""))
    occ = pd.DataFrame(occ_rows, columns=["class", "clip_id", "occ", "f0", "f1", "core_len",
                                          "length_bin", "at_edge", "verified", "found",
                                          "best_iou", "chars", "syllables"])
    fps = pd.DataFrame(fp_rows, columns=["class", "clip_id", "start_frame", "end_frame", "score",
                                         "positive_sentence", "category", "word_under"])
    extra = ["speaker_id", "abs_yaw", "pitch_c", "mean_pitch", "face_height_px"]
    occ = occ.merge(sents[["clip_id"] + extra], on="clip_id", how="left")
    occ["cluster"] = occ.clip_id
    for df in (occ, fps):
        df.insert(0, "gt_tag", tag)
        df.insert(0, "modality", mod)
        df.insert(0, "labeling", run.labeling)
        df.insert(0, "model", run.model)
    d = C.p5() / "analysis" / OUT
    C.write_csv_gz(occ, d / f"occurrences_{run.name}_{mod}.csv.gz")
    C.write_csv_gz(fps, d / f"false_positives_{run.name}_{mod}.csv.gz")
    rep(f"  {run.name:26} {mod:2} [{tag}]: {len(occ):,} occurrences, recall@0.5 "
        f"{occ.found.mean() if len(occ) else float('nan'):.3f}; {len(fps):,} false positives "
        f"above threshold")
    return occ, fps


def miss_tables(occ, seed):
    rows = []
    if not len(occ):
        return pd.DataFrame()
    key = ["model", "labeling", "modality", "gt_tag"]
    yaw_e = C.quantile_edges(occ.abs_yaw, 5)
    pit_e = C.quantile_edges(occ.pitch_c, 5)
    face_e = C.quantile_edges(occ.face_height_px, 4)
    occ = occ.assign(
        chars_bin=[C.bin_label(v, C.CHAR_BINS) for v in occ.chars],
        syl_bin=[C.bin_label(v, C.SYL_BINS) for v in occ.syllables],
        yaw_bin=C.cut(occ.abs_yaw, yaw_e)[0], pitch_c_bin=C.cut(occ.pitch_c, pit_e)[0],
        face_bin=C.cut(occ.face_height_px, face_e, "{:.0f}")[0],
        edge=np.where(occ.at_edge == 1, "clip_edge", "inside"))
    for slice_col, order in [("length_bin", [b[2] for b in C.K.LENGTH_BINS]),
                             ("edge", ["inside", "clip_edge"]),
                             ("chars_bin", C.bin_order(C.CHAR_BINS)),
                             ("syl_bin", C.bin_order(C.SYL_BINS)),
                             ("yaw_bin", None), ("pitch_c_bin", None), ("face_bin", None),
                             ("speaker_id", None)]:
        t = C.rate_table(occ, key + [slice_col], value="found", cluster="cluster", seed=seed,
                         order=order)
        t = t.rename(columns={slice_col: "bin", "found": "recall@0.5"})
        t.insert(4, "slice", slice_col)
        rows.append(t)
    return pd.concat(rows, ignore_index=True)


def per_class_features(runs, tag, rep):
    rows, corr = [], []
    for r in runs:
        names = sorted(C.read_csv(C.phase3() / f"vocab_{r.labeling}.csv",
                                  usecols=["class"])["class"])
        dens = V.neighbourhood_density(names)
        vocab = C.read_csv(C.phase3() / f"vocab_{r.labeling}.csv", usecols=["class", "train_n"])
        tn = dict(zip(vocab["class"], vocab.train_n.astype(int)))
        for mod in r.mods:
            p = r.dir / "metrics" / f"per_class_spotting_{tag}{r.sfx(mod)}.csv"
            if not p.exists():
                continue
            pc = pd.read_csv(p, keep_default_na=True, dtype={"class": str})
            if "ap" not in pc.columns:
                continue
            pc = pc[["class", "ap"] + [c for c in ["n_pos", "n_gt", "recall@0.5"]
                                       if c in pc.columns]].copy()
            pc["train_n"] = pc["class"].map(tn)
            pc["log_train_n"] = np.log(pc.train_n.astype(float))
            pc["chars"] = pc["class"].map(lambda c: len(C.letters(c)))
            pc["syllables"] = pc["class"].map(C.syllables)
            pc["viseme_density"] = pc["class"].map(dens)
            for c, v in [("model", r.model), ("labeling", r.labeling), ("modality", mod),
                         ("gt_tag", tag)]:
                pc.insert(0, c, v)
            rows.append(pc)
            for feat in ["log_train_n", "chars", "syllables", "viseme_density"]:
                rho, p_, n = C.spearman(pc[feat], pc["ap"])
                corr.append({"model": r.model, "labeling": r.labeling, "modality": mod,
                             "gt_tag": tag, "feature": feat, "spearman_rho": rho,
                             "p_value": p_, "n_classes": n})
    return (pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(),
            pd.DataFrame(corr))


def run(runs=None, tag="auto", rep=None, seed=None):
    rep = rep or C.Report()
    rep(f"Phase 5 analyze_spotting_errors [{tag}]")
    runs = [r for r in (runs or C.discover_runs()) if tag in r.eval_tags()]
    if not runs:
        rep(f"  no main run with eval:{tag} - nothing to analyse")
        return {}
    seed = C.seed_from_splits() if seed is None else seed
    sents = sentence_table()
    s2l = lemma_map()
    occs, fps = [], []
    for r in runs:
        for mod in r.mods:
            o, f = analyse_run(r, mod, tag, sents, s2l, rep)
            if o is not None:
                occs.append(o)
                fps.append(f)
    d = C.p5() / "analysis" / OUT
    occ = pd.concat(occs, ignore_index=True) if occs else pd.DataFrame()
    fp = pd.concat(fps, ignore_index=True) if fps else pd.DataFrame()
    if len(fp):
        t = (fp.groupby(["model", "labeling", "modality", "gt_tag", "category"]).size()
             .rename("n").reset_index())
        t["share"] = (t.n / t.groupby(["model", "labeling", "modality", "gt_tag"]).n
                      .transform("sum")).round(4)
        t["category"] = pd.Categorical(t.category, FP_CATS, ordered=True)
        C.write_csv(t.sort_values(["model", "labeling", "modality", "category"]),
                    d / f"fp_categories_{tag}.csv")
    if len(occ):
        C.write_csv(miss_tables(occ, seed), d / f"misses_by_{tag}.csv")
    pc, corr = per_class_features(runs, tag, rep)
    if len(pc):
        C.write_csv(pc, d / f"per_class_ap_features_{tag}.csv")
        C.write_csv(corr, d / f"per_class_spearman_{tag}.csv")
    return {"occurrences": len(occ), "false_positives": len(fp)}


def load_occurrences(tag):
    d = C.p5() / "analysis" / OUT
    parts = [C.read_table(p, dtype={"class": str, "clip_id": str, "speaker_id": str})
             for p in sorted(d.glob("occurrences_*.csv.gz"))]
    parts = [p[p.gt_tag == tag] for p in parts]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gt", default=None, help="default: the tag in inputs.json")
    args = ap.parse_args()
    C.utf8_stdout()
    tag = args.gt or (C.read_json(C.p5() / "inputs.json", {}) or {}).get("gt_tag", "auto")
    run(tag=tag)


if __name__ == "__main__":
    main()
