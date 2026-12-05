"""Phase 5 step 8 (plan §3.8): what each modality contributes, per item.

Phase 4 ablation 5 gives V / A / AV numbers. This adds, for the audio-visual main runs
(avkt, avhubert_lora; every inference modality scored on the same clips):

  agreement.csv   per run and split: share of clips right under both V and A, V only,
                  A only, neither; Top-1 per modality
  gap_by_slice.csv   Top-1 of each modality and the AV - V gap by |yaw| quintile,
                  syllables and core-length bin

Caveat, as in Phase 4: labels come from audio, so A-only is near the ceiling by
construction; V-only is the visual result.

    uv run python scripts/phase5/analyze_modality.py
"""
import argparse

import numpy as np
import pandas as pd

import analyze_pose as AP
import common as C

OUT = "modality"


def run(runs=None, rep=None, seed=None):
    rep = rep or C.Report()
    rep("Phase 5 analyze_modality")
    runs = [r for r in (runs or C.discover_runs()) if r.has_embeddings()
            and {"v", "a"} <= set(r.mods)]
    if not runs:
        rep("  no audio-visual main run with V and A inference")
        return {}
    agree, gaps = [], []
    for r in runs:
        df = AP.load_all([r])
        for split, g in df.groupby("split"):
            wide = g.pivot_table(index="clip_id", columns="modality", values="hit",
                                 aggfunc="first")
            if not {"v", "a"} <= set(wide.columns):
                continue
            v, a = wide["v"].astype(bool), wide["a"].astype(bool)
            rec = {"model": r.model, "labeling": r.labeling, "split": split, "n": len(wide),
                   "both": C.fnum((v & a).mean()), "v_only": C.fnum((v & ~a).mean()),
                   "a_only": C.fnum((~v & a).mean()), "neither": C.fnum((~v & ~a).mean())}
            for m in wide.columns:
                rec[f"top1_{m}"] = C.fnum(wide[m].mean())
            agree.append(rec)
            base = g[g.modality == g.modality.iloc[0]].drop_duplicates("clip_id")
            edges = C.quantile_edges(base.abs_yaw, 5)
            g = g.assign(abs_yaw_q=C.cut(g.abs_yaw, edges)[0],
                         syl_bin=[C.bin_label(x, C.SYL_BINS) for x in g.syllables],
                         core_bin=[C.length_bin(x) for x in g.core_len])
            for col in ("abs_yaw_q", "syl_bin", "core_bin"):
                t = g.pivot_table(index=col, columns="modality", values="hit", aggfunc="mean")
                n = g[g.modality == "v"].groupby(col).size()
                for b, row in t.iterrows():
                    gaps.append({"model": r.model, "labeling": r.labeling, "split": split,
                                 "slice": col, "bin": b, "n": int(n.get(b, 0)),
                                 **{f"top1_{m}": C.fnum(row.get(m)) for m in t.columns},
                                 "gap_av_minus_v": C.fnum(row.get("av", np.nan)
                                                          - row.get("v", np.nan))})
    d = C.p5() / "analysis" / OUT
    if agree:
        a = pd.DataFrame(agree)
        C.write_csv(a, d / "agreement.csv")
        for x in a[a.split == "test"].itertuples(index=False):
            rep(f"  {x.model}_{x.labeling}: right under V only {x.v_only:.1%}, A only "
                f"{x.a_only:.1%}, both {x.both:.1%}")
    if gaps:
        C.write_csv(pd.DataFrame(gaps), d / "gap_by_slice.csv")
    return {"runs": len(runs)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.parse_args()
    C.utf8_stdout()
    run()


if __name__ == "__main__":
    main()
