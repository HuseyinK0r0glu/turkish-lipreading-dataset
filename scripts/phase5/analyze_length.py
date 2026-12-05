"""Phase 5 step 3 (plan §3.3): accuracy by word length, syllables and suffix load.

Turkish words are long on average, but the vocabulary is frequency-selected (>= 300
train examples), so it leans towards short, frequent words; every bin therefore shows
how many classes it holds. Both labelings are reported: a surface form is longer than its
lemma, so the same clip changes bin between the two.

Writes artifacts/phase5/analysis/length/:
  top1_by_length.csv   Top-1 (clustered 95% CI), Top-5, mean log p(true), classes per bin,
                       for: characters of the class (1-2, 3-4, 5-6, 7-8, 9+), syllables
                       (1, 2, 3, 4+), the word's core length in frames (Phase 4 bins), and
                       suffix length = letters the clip's surface form adds to its lemma
                       stem (0, 1-2, 3-4, 5+)
  within_lemma_errors.csv   surface runs: share of errors whose prediction has the SAME
                       lemma as the truth ("ekonomide" -> "ekonomi"), i.e. morphology, not
                       lip reading; the link to Phase 4 ablation 3
  per_class.csv        per class: n, Top-1, characters, syllables, train_n
  per_class_spearman.csv  rank correlation of per-class Top-1 with those features
  spotting_recall_by_length_<gt>.csv  recall@0.5 of GT occurrences by core length,
                       characters, syllables and clip-edge position

    uv run python scripts/phase5/analyze_length.py
"""
import argparse

import numpy as np
import pandas as pd

import analyze_pose as AP
import common as C

OUT = "length"
KEY = ["model", "labeling", "modality", "split"]


def slices(df, seed):
    df = df.assign(chars_bin=[C.bin_label(v, C.CHAR_BINS) for v in df.chars],
                   syl_bin=[C.bin_label(v, C.SYL_BINS) for v in df.syllables],
                   core_bin=[C.length_bin(v) for v in df.core_len],
                   suffix_bin=[C.bin_label(v if pd.notna(v) else None, C.SUFFIX_BINS)
                               for v in df.suffix_len])
    out = []
    for col, order in [("chars_bin", C.bin_order(C.CHAR_BINS)),
                       ("syl_bin", C.bin_order(C.SYL_BINS)),
                       ("core_bin", [b[2] for b in C.K.LENGTH_BINS]),
                       ("suffix_bin", C.bin_order(C.SUFFIX_BINS) + ["n/a"])]:
        t = C.rate_table(df, KEY + [col], value="hit", seed=seed, extra=["hit5", "logp_true"],
                         order=order)
        t = t.rename(columns={col: "bin"})
        t.insert(len(KEY), "slice", col)
        out.append(t)
    return pd.concat(out, ignore_index=True)


def within_lemma(df):
    p = C.phase3() / "surface_to_lemma.csv"
    if not p.exists():
        return pd.DataFrame()
    s = C.read_csv(p)
    s["n"] = pd.to_numeric(s["n"], errors="coerce").fillna(0)
    best = s.sort_values(["surface", "n"], ascending=[True, False]).drop_duplicates("surface")
    lemma_of = dict(zip(best["surface"], best["lemma"]))
    rows = []
    for key, g in df[df.labeling == "surface"].groupby(KEY, sort=False):
        err = g[g.hit == 0]
        same = (err.label.map(lemma_of) == err.pred.map(lemma_of)) & err.label.map(lemma_of).notna()
        rows.append(dict(zip(KEY, key), errors=len(err), within_lemma=int(same.sum()),
                         share=C.fnum(same.mean() if len(err) else np.nan),
                         top1=C.fnum(g.hit.mean()),
                         top1_lemma_space=C.fnum(((g.hit == 1) | (
                             g.label.map(lemma_of) == g.pred.map(lemma_of))).mean())))
    return pd.DataFrame(rows)


def per_class(df):
    rows, corr = [], []
    for key, g in df[df.split == "test"].groupby(KEY, sort=False):
        pc = g.groupby("label").agg(n=("hit", "size"), top1=("hit", "mean"),
                                    chars=("chars", "first"), syllables=("syllables", "first"),
                                    train_n=("train_n", "first")).reset_index()
        pc["log_train_n"] = np.log(pc.train_n.astype(float))
        for k, v in zip(KEY, key):
            pc.insert(0, k, v)
        rows.append(pc)
        for feat in ["chars", "syllables", "log_train_n"]:
            rho, p, n = C.spearman(pc[feat], pc.top1)
            corr.append(dict(zip(KEY, key), feature=feat, spearman_rho=rho, p_value=p,
                             n_classes=n))
    return (pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(),
            pd.DataFrame(corr))


def spotting(tag):
    p = C.p5() / "analysis" / "spotting_errors" / f"misses_by_{tag}.csv"
    if not p.exists():
        return pd.DataFrame()
    m = pd.read_csv(p, keep_default_na=False)
    return m[m.slice.isin(["length_bin", "chars_bin", "syl_bin", "edge"])]


def run(runs=None, tag="auto", rep=None, seed=None):
    rep = rep or C.Report()
    rep("Phase 5 analyze_length")
    runs = [r for r in (runs or C.discover_runs()) if r.has_embeddings()]
    df = AP.load_all(runs)
    if not len(df):
        rep("  no per-item tables - run join_items.py first")
        return {}
    seed = C.seed_from_splits() if seed is None else seed
    d = C.p5() / "analysis" / OUT
    t = slices(df, seed)
    C.write_csv(t, d / "top1_by_length.csv")
    wl = within_lemma(df)
    if len(wl):
        C.write_csv(wl, d / "within_lemma_errors.csv")
        for r in wl[wl.split == "test"].itertuples(index=False):
            share = f"{r.share:.1%} of its {r.errors} test errors stay" if r.errors else \
                "no test errors, so none stay"
            rep(f"  {r.model}_surface {r.modality}: {share} within the lemma; Top-1 "
                f"{r.top1:.3f} -> {r.top1_lemma_space:.3f} in lemma space")
    pc, corr = per_class(df)
    if len(pc):
        C.write_csv(pc, d / "per_class.csv")
        C.write_csv(corr, d / "per_class_spearman.csv")
    sp = spotting(tag)
    if len(sp):
        C.write_csv(sp, d / f"spotting_recall_by_length_{tag}.csv")
    for r in runs:
        sel = t[(t.model == r.model) & (t.labeling == r.labeling) & (t.modality == r.headline)
                & (t.split == "test") & (t.slice == "syl_bin")]
        if len(sel):
            rep(f"  {r.name:26} Top-1 by syllables: "
                + "  ".join(f"{b}: {h:.3f} ({c} cl)" for b, h, c in
                            zip(sel.bin, sel.hit, sel.get("classes", [0] * len(sel)))))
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
