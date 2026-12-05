"""Phase 5 step 2 (plan §3.2): word accuracy and spotting recall by head pose.

The pose range is narrow by construction: Phase 1 kept only samples whose yaw ratio was
<= 0.30 (near-frontal), and pitch was never gated. So this is a within-frontal
sensitivity study, and every table states the range it covers. Pose is Phase 2's
`mean_yaw` / `mean_pitch` in degrees (MediaPipe transformation matrix, mean over the
item's padded frames); pitch is also given speaker-centred (pitch_c = pitch minus the
speaker's median) because camera height differs per studio.

Writes artifacts/phase5/analysis/pose/:
  range.csv            per run/split: quantiles of |yaw|, pitch, pitch_c over evaluated items
  top1_by_pose.csv     Top-1 (clustered 95% CI), Top-5, mean log p(true) per bin:
                       |yaw| quintiles, |yaw| fixed 5-degree bins (tail merged to >= 200
                       items), pitch_c quintiles, absolute pitch quintiles; overall and
                       per speaker
  regression.csv       logistic regression hit ~ |yaw| + pitch_c + |pitch_c| + log face height
                       + log train_n + syllables + speaker, standardised continuous terms,
                       cluster-robust (source clip) 95% CIs
  spotting_recall_by_pose.csv   recall@0.5 of GT occurrences by the sentence's |yaw| and
                       centred pitch quintile (from the spotting error tables)

    uv run python scripts/phase5/analyze_pose.py
"""
import argparse

import numpy as np
import pandas as pd

import common as C
import join_items as J

OUT = "pose"
KEY = ["model", "labeling", "modality", "split"]


def range_table(df):
    rows = []
    for key, g in df.groupby(KEY, sort=False):
        for col in ["abs_yaw", "mean_pitch", "pitch_c"]:
            v = g[col].dropna()
            rec = dict(zip(KEY, key), column=col, n=len(v))
            for q in (0, 0.05, 0.5, 0.95, 1):
                rec[f"q{int(q * 100):02d}"] = C.fnum(v.quantile(q), 2) if len(v) else np.nan
            rows.append(rec)
    return pd.DataFrame(rows)


def slices(df, seed):
    out = []
    ref = df[df.split == "test"] if (df.split == "test").any() else df   # edges from test
    ref = ref.drop_duplicates("clip_id")       # each clip once, whatever the run count
    yaw_q = C.quantile_edges(ref.abs_yaw, 5)
    yaw_f = C.fixed_edges(ref.abs_yaw, 5.0)
    pit_q = C.quantile_edges(ref.pitch_c, 5)
    pab_q = C.quantile_edges(ref.mean_pitch, 5)
    binned = df.assign(abs_yaw_q=C.cut(df.abs_yaw, yaw_q)[0],
                       abs_yaw_5deg=C.cut(df.abs_yaw, yaw_f, "{:.0f}")[0],
                       pitch_c_q=C.cut(df.pitch_c, pit_q)[0],
                       pitch_q=C.cut(df.mean_pitch, pab_q)[0])
    for col, names in [("abs_yaw_q", C.cut([], yaw_q)[1]),
                       ("abs_yaw_5deg", C.cut([], yaw_f, "{:.0f}")[1]),
                       ("pitch_c_q", C.cut([], pit_q)[1]), ("pitch_q", C.cut([], pab_q)[1])]:
        for per_speaker in (False, True):
            by = KEY + (["speaker_id"] if per_speaker else []) + [col]
            t = C.rate_table(binned, by, value="hit", seed=seed, extra=["hit5", "logp_true"],
                             order=names + ["n/a"])
            t = t.rename(columns={col: "bin"})
            t.insert(len(KEY), "slice", col)
            if not per_speaker:
                t.insert(len(KEY), "speaker_id", "all")
            out.append(t)
    return pd.concat(out, ignore_index=True)


def regression(df):
    rows = []
    for key, g in df.groupby(KEY, sort=False):
        g = g.assign(abs_pitch_c=g.pitch_c.abs(),
                     log_face_height=np.log(g.face_height_px.where(g.face_height_px > 0)),
                     log_train_n=np.log(g.train_n.astype(float)))
        cont = ["abs_yaw", "pitch_c", "abs_pitch_c", "log_face_height", "log_train_n",
                "syllables"]
        g = g.dropna(subset=cont + ["hit"])
        cont = [c for c in cont if g[c].std() > 0]
        if len(g) < 50 or not cont:
            continue
        X = (g[cont] - g[cont].mean()) / g[cont].std()
        spk = pd.get_dummies(g.speaker_id, prefix="spk", drop_first=True, dtype=float)
        X = pd.concat([X, spk], axis=1)
        res = C.logistic_cluster_robust(X.to_numpy(), g.hit.to_numpy(), g.npz_path.to_numpy(),
                                        list(X.columns))
        sd = g[cont].std()
        res["sd_of_term"] = res.term.map(lambda t: C.fnum(sd.get(t, np.nan)))
        for k, v in zip(KEY, key):
            res.insert(0, k, v)
        rows.append(res)
    return pd.concat(rows[::-1], ignore_index=True) if rows else pd.DataFrame()


def spotting(tag):
    p = C.p5() / "analysis" / "spotting_errors" / f"misses_by_{tag}.csv"
    if not p.exists():
        return pd.DataFrame()
    m = pd.read_csv(p, keep_default_na=False)
    return m[m.slice.isin(["yaw_bin", "pitch_c_bin"])]


def load_all(runs, splits=C.EVAL_SPLITS):
    parts = []
    for r in runs:
        for mod in r.mods:
            for s in splits:
                p = C.p5() / "items" / r.name / f"{s}_{mod}.csv.gz"
                if p.exists():
                    parts.append(J.load(r.name, s, mod))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def run(runs=None, tag="auto", rep=None, seed=None):
    rep = rep or C.Report()
    rep("Phase 5 analyze_pose")
    runs = [r for r in (runs or C.discover_runs()) if r.has_embeddings()]
    df = load_all(runs)
    if not len(df):
        rep("  no per-item tables - run join_items.py first")
        return {}
    seed = C.seed_from_splits() if seed is None else seed
    d = C.p5() / "analysis" / OUT
    rng = range_table(df)
    C.write_csv(rng, d / "range.csv")
    t = slices(df, seed)
    C.write_csv(t, d / "top1_by_pose.csv")
    reg = regression(df[df.split == "test"])
    if len(reg):
        C.write_csv(reg, d / "regression.csv")
    sp = spotting(tag)
    if len(sp):
        C.write_csv(sp, d / f"spotting_recall_by_pose_{tag}.csv")
    test = rng[(rng.split == "test") & (rng.column == "abs_yaw")]
    if len(test):
        r0 = test.iloc[0]
        rep(f"  test |yaw| range covered: median {r0.q50} deg, 95% under {r0.q95} deg, "
            f"max {r0.q100} deg")
    for r in runs:
        sel = t[(t.model == r.model) & (t.labeling == r.labeling) & (t.modality == r.headline)
                & (t.split == "test") & (t.slice == "abs_yaw_q") & (t.speaker_id == "all")]
        if len(sel):
            rep(f"  {r.name:26} Top-1 by |yaw| quintile: "
                + "  ".join(f"{b}: {h:.3f}" for b, h in zip(sel.bin, sel.hit)))
    return {"rows": len(t)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gt", default=None, help="default: the tag in inputs.json")
    args = ap.parse_args()
    C.utf8_stdout()
    tag = args.gt or (C.read_json(C.p5() / "inputs.json", {}) or {}).get("gt_tag", "auto")
    run(tag=tag)


if __name__ == "__main__":
    main()
