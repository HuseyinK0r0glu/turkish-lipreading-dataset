"""Phase 5 step 6 (plan §3.6): label noise, sync and ASR-confidence slices.

Labels are Whisper output, so until the Label Studio pass an "error" only means
disagreement with Whisper. Writes artifacts/phase5/analysis/label_noise/:

  verified.csv        (once data/phase3/verification/verified.csv exists) per run /
                      modality / split: verdict shares of the evaluated items that were
                      sampled, Top-1 on the verified-correct subset, and the share of model
                      ERRORS whose label an annotator rejected (wrong_word / offscreen): the
                      label-error floor every error table is read against
  top1_by_sync.csv    Top-1 by word_sync_conf (2.5-3, 3-4, 4-6, 6+; every kept word passed
                      2.5, so the unsampled 0-2.5 band is invisible here), by Whisper
                      confidence (0.7-0.8, 0.8-0.9, 0.9-0.95, 0.95-1; val/test exclude
                      < 0.7), by clip SyncNet score (3-4, 4-6, 6-8, 8+) and lip_motion
                      quintiles
  gt_delta.csv        spotting headline numbers under auto vs verified GT (Phase 4's
                      re-score) and the difference

    uv run python scripts/phase5/analyze_label_noise.py
"""
import argparse

import numpy as np
import pandas as pd

import analyze_pose as AP
import common as C

OUT = "label_noise"
KEY = ["model", "labeling", "modality", "split"]
SYNC_EDGES = np.array([2.5, 3, 4, 6, np.inf])
CONF_EDGES = np.array([0.0, 0.7, 0.8, 0.9, 0.95, 1.0000001])
SYNCNET_EDGES = np.array([3, 4, 6, 8, np.inf])
REJECT = ("wrong_word", "offscreen")


def verified_table(df):
    if "verdicts" not in df.columns or df.verdicts.isna().all():
        return pd.DataFrame()
    rows = []
    for key, g in df.groupby(KEY, sort=False):
        s = g[g.verdicts.notna() & (g.verdicts.astype(str) != "")]
        if not len(s):
            continue
        ver = s.verified.astype(float) == 1
        rej = s.verdicts.astype(str).map(lambda v: any(x in v.split("|") for x in REJECT))
        err = s.hit == 0
        rec = dict(zip(KEY, key), sampled=len(s), verified_share=C.fnum(ver.mean()),
                   rejected_share=C.fnum(rej.mean()),
                   top1_sampled=C.fnum(s.hit.mean()),
                   top1_verified_correct=C.fnum(s[ver].hit.mean() if ver.any() else np.nan),
                   errors=int(err.sum()),
                   errors_with_rejected_label=C.fnum(rej[err].mean() if err.any() else np.nan))
        for v in ("correct", "wrong_word", "offscreen", "bad_crop", "unsure"):
            rec[f"verdict_{v}"] = C.fnum(s.verdicts.astype(str).map(
                lambda x, v=v: v in x.split("|")).mean())
        rows.append(rec)
    return pd.DataFrame(rows)


def sync_table(df, seed):
    out = []
    lm_edges = C.quantile_edges(df.drop_duplicates("clip_id").lip_motion, 5)
    specs = [("word_sync_conf", SYNC_EDGES, "{:.1f}"), ("confidence", CONF_EDGES, "{:.2f}"),
             ("syncnet_score", SYNCNET_EDGES, "{:.0f}"), ("lip_motion", lm_edges, "{:.3f}")]
    for col, edges, fmt in specs:
        labels, names = C.cut(df[col], edges, fmt)
        t = C.rate_table(df.assign(_bin=labels), KEY + ["_bin"], value="hit", seed=seed,
                         extra=["logp_true"], order=names + ["n/a"])
        t = t.rename(columns={"_bin": "bin"})
        t.insert(len(KEY), "slice", col)
        out.append(t)
    return pd.concat(out, ignore_index=True)


def gt_delta(runs):
    rows = []
    for r in runs:
        res = {}
        for tag in ("auto", "verified"):
            m = C.read_json(r.dir / "spotting" / f"metrics_{tag}.json")
            if not m:
                continue
            for mod, s in m.get("modalities", {}).items():
                cm = s.get("decode", {}).get("class_median") or {}
                res.setdefault(mod, {})[tag] = {
                    "macro_ap": cm.get("sentence", {}).get("macro_ap"),
                    "map@0.5": (cm.get("localisation", {}).get("0.5") or {}).get("map"),
                    "f1@0.5": (cm.get("localisation", {}).get("0.5") or {}).get("f1_micro")}
        for mod, tags in res.items():
            if "auto" in tags and "verified" in tags:
                for metric in ("macro_ap", "map@0.5", "f1@0.5"):
                    a, v = tags["auto"][metric], tags["verified"][metric]
                    rows.append({"model": r.model, "labeling": r.labeling, "modality": mod,
                                 "metric": metric, "auto": C.fnum(a), "verified": C.fnum(v),
                                 "delta": C.fnum((v - a) if a is not None and v is not None
                                                 else np.nan)})
    return pd.DataFrame(rows)


def run(runs=None, rep=None, seed=None):
    rep = rep or C.Report()
    rep("Phase 5 analyze_label_noise")
    runs = [r for r in (runs or C.discover_runs()) if r.has_embeddings()]
    df = AP.load_all(runs)
    seed = C.seed_from_splits() if seed is None else seed
    d = C.p5() / "analysis" / OUT
    if len(df):
        v = verified_table(df)
        if len(v):
            C.write_csv(v, d / "verified.csv")
            for r in v[v.split == "test"].itertuples(index=False):
                floor = (f"{r.errors_with_rejected_label:.1%} of its {r.errors} errors have a "
                         f"rejected label" if r.errors else "no errors among them")
                rep(f"  {r.model}_{r.labeling} {r.modality}: {r.sampled} sampled test items, "
                    f"{r.rejected_share:.1%} labels rejected; {floor}")
        else:
            rep("  verification/verified.csv not there yet: label-error floor not measured "
                "(the sync and confidence slices below are the proxies)")
        C.write_csv(sync_table(df, seed), d / "top1_by_sync.csv")
    g = gt_delta(runs)
    if len(g):
        C.write_csv(g, d / "gt_delta.csv")
    return {}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.parse_args()
    C.utf8_stdout()
    run()


if __name__ == "__main__":
    main()
