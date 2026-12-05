"""Phase 5 (plan §5): every number the paper cites, with its source, plus the paper tables.

Nothing in the paper is typed by hand: this collects the numbers from the phase outputs
into artifacts/phase5/paper/numbers.json ({key: {value, source, provisional}}) and writes
CSV + LaTeX (booktabs) tables to artifacts/phase5/paper/tables/. Re-run it after the GT
swap (auto -> verified) and every spotting number changes with it; numbers from the auto
ground truth carry provisional = true.

  tab_dataset         per split: speakers, word clips, in-vocab clips, sentences
  tab_main_results    per main run (headline modality): Top-1 / Top-5 / macro Top-1,
                      sentence macro AP (+ 95% CI) vs the random-score null, mAP@0.5, F1@0.5
  tab_pose            Top-1 by |yaw| quintile, per model (lemma, test)
  tab_length          Top-1 by syllables, per model (lemma, test)
  tab_homophones      pairs confused by >= 3 models

    uv run python scripts/phase5/make_paper_tables.py
"""
import argparse
import math

import pandas as pd

import common as C


class Numbers:
    def __init__(self):
        self.d = {}

    def add(self, key, value, source, provisional=False, note=None):
        try:
            if isinstance(value, float) and not math.isfinite(value):
                value = None
        except TypeError:
            pass
        rec = {"value": value, "source": source, "provisional": bool(provisional)}
        if note:
            rec["note"] = note
        self.d[key] = rec


def latex(df: pd.DataFrame, caption: str, label: str) -> str:
    def esc(x):
        s = f"{x:.3f}" if isinstance(x, float) else str(x)
        for a, b in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"),
                     ("#", r"\#"), (">=", "\0GE\0"), ("<", "$<$"), (">", "$>$"),
                     ("|", "$|$"), ("\0GE\0", r"$\geq$")):
            s = s.replace(a, b)
        return s
    cols = "l" + "r" * (len(df.columns) - 1)
    lines = [r"\begin{table}[t]", r"\centering", rf"\caption{{{esc(caption)}}}", rf"\label{{{label}}}",
             rf"\begin{{tabular}}{{{cols}}}", r"\toprule",
             " & ".join(esc(c) for c in df.columns) + r" \\", r"\midrule"]
    for row in df.itertuples(index=False):
        lines.append(" & ".join(esc(v) for v in row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def write_table(df, name, caption, out):
    C.write_csv(df, out / f"{name}.csv")
    C.write_text(out / f"{name}.tex", latex(df, caption, f"tab:{name}"))


def count_rows(path):
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return sum(1 for _ in f) - 1


def dataset(nums, out):
    p3 = C.phase3()
    info = C.read_json(p3 / "splits.json", {}) or {}
    if not info:
        return
    src = "data/phase3/splits.json"
    rows = []
    for s in C.SPLITS:
        n_sent = count_rows(p3 / f"sentence_{s}.csv") if s != "train" else None
        rows.append({"split": s, "speakers": len(info.get("speakers", {}).get(s, [])),
                     "word clips": info.get("rows", {}).get(s),
                     "sentences": n_sent if n_sent is not None else "-"})
        nums.add(f"dataset.{s}.speakers", rows[-1]["speakers"], src)
        nums.add(f"dataset.{s}.word_clips", rows[-1]["word clips"], src)
        if n_sent is not None:
            nums.add(f"dataset.{s}.sentences", n_sent, f"data/phase3/sentence_{s}.csv")
        nums.add(f"dataset.{s}.ratio", (info.get("ratios") or {}).get(s), src)
    for lab, a in (info.get("achieved") or {}).items():
        for k, v in a.items():
            nums.add(f"vocab.{lab}.{k}", v, src)
    for k, v in (info.get("dropped") or {}).items():
        nums.add(f"dataset.dropped.{k}", v, src)
    cl = p3 / "spotting_gt" / "classes.csv"
    if cl.exists():
        c = C.read_csv(cl)
        for lab in C.LABELINGS:
            nums.add(f"spotting.{lab}.evaluable_classes",
                     int(((c.labeling == lab) & (c.evaluable == "1")).sum()),
                     "data/phase3/spotting_gt/classes.csv")
    for name in ("word_clips.csv", "sentence_clips.csv"):
        n = count_rows(C.phase2() / name)
        if n is not None:
            nums.add(f"phase2.{name[:-4]}", n, f"data/phase2/{name}")
    inp = C.read_json(C.p5() / "inputs.json", {}) or {}
    if inp.get("hours"):
        for k, v in inp["hours"].items():
            nums.add(f"phase1.{k}", v, "data/reporter_clips.csv (collect_inputs.py)")
    write_table(pd.DataFrame(rows), "tab_dataset", "Benchmark splits (by speaker).", out)


def main_results(nums, runs, tag, out):
    rows = []
    for r in runs:
        e = r.done.get("stages", {}).get(f"eval:{tag}", {})
        m = e.get("metrics") or {}
        if not m:
            continue
        prov = bool(m.get("provisional", tag == "auto"))
        src = f"artifacts/phase4/{r.rel}/done.json eval:{tag}"
        for k in ("word_test_top1", "word_test_top5", "word_test_macro_top1", "macro_ap",
                  "macro_ap_reweighted", "macro_auc", "map@0.5", "f1@0.5",
                  "null_random_macro_ap", "null_shuffled_macro_ap", "macro_ap_vs_random_null"):
            if k in m:
                nums.add(f"results.{r.name}.{m.get('modality', 'v')}.{tag}.{k}", m[k], src,
                         provisional=prov and not k.startswith("word"))
        ci = m.get("macro_ap_ci95") or [None, None]
        rows.append({"model": r.model, "labeling": r.labeling, "modality": m.get("modality"),
                     "Top-1": m.get("word_test_top1"), "Top-5": m.get("word_test_top5"),
                     "macro Top-1": m.get("word_test_macro_top1"),
                     "AP": m.get("macro_ap"),
                     "AP 95% CI": (f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci[0] is not None else "-"),
                     "AP null": m.get("null_random_macro_ap"), "mAP@0.5": m.get("map@0.5"),
                     "F1@0.5": m.get("f1@0.5")})
    if rows:
        df = pd.DataFrame(rows).sort_values(["labeling", "model"])
        cap = (f"Word classification (test) and spotting (test sentences, {tag} ground truth"
               f"{', PROVISIONAL' if tag == 'auto' else ''}).")
        write_table(df, "tab_main_results", cap, out)


def pivot_table(path, slice_, nums, key, out, name, caption, runs):
    if not path.exists():
        return
    t = pd.read_csv(path, keep_default_na=False)
    head = {(r.model, r.labeling): r.headline for r in runs}
    t = t[[head.get((m, l)) == mod for m, l, mod in zip(t.model, t.labeling, t.modality)]]
    t = t[(t.slice == slice_) & (t.split == "test") & (t.labeling == "lemma")]
    if "speaker_id" in t.columns:
        t = t[t.speaker_id == "all"]
    if not len(t):
        return
    order = list(dict.fromkeys(t.bin))
    pv = t.pivot_table(index="bin", columns="model", values="hit", aggfunc="first").reindex(order)
    n = t.groupby("bin").n.first().reindex(order)
    pv.insert(0, "items", n)
    for b, row in pv.iterrows():
        for m, v in row.items():
            if m != "items":
                nums.add(f"{key}.{m}.{b}", v, C.show(path))
    write_table(pv.reset_index(), name, caption, out)


def homophones(nums, out):
    p = C.p5() / "analysis" / "confusions" / "dataset_homophones.csv"
    if not p.exists():
        return
    h = pd.read_csv(p, keep_default_na=False)
    for lab in C.LABELINGS:
        nums.add(f"homophones.{lab}.pairs", int((h.labeling == lab).sum()), C.show(p))
    write_table(h.head(15)[["labeling", "a", "b", "models", "mean_rate", "category"]],
                "tab_homophones", "Word pairs confused by at least three of the five models.",
                out)


def analysis_numbers(nums):
    d = C.p5() / "analysis"
    wl = d / "length" / "within_lemma_errors.csv"
    if wl.exists():
        for r in pd.read_csv(wl).itertuples(index=False):
            if r.split == "test":
                nums.add(f"length.within_lemma_share.{r.model}.{r.modality}", r.share, C.show(wl))
    reg = d / "pose" / "regression.csv"
    if reg.exists():
        for r in pd.read_csv(reg).itertuples(index=False):
            if r.term in ("abs_yaw", "pitch_c", "abs_pitch_c") and r.split == "test":
                nums.add(f"pose.logit_coef.{r.model}_{r.labeling}.{r.modality}.{r.term}",
                         {"coef": r.coef, "ci": [r.ci_lo, r.ci_hi]}, C.show(reg),
                         note="per 1 SD of the term, logistic, cluster-robust CI")
    ln = d / "label_noise" / "verified.csv"
    if ln.exists():
        for r in pd.read_csv(ln).itertuples(index=False):
            if r.split == "test":
                nums.add(f"label_noise.rejected_share.{r.model}_{r.labeling}.{r.modality}",
                         r.rejected_share, C.show(ln))
    rng = d / "pose" / "range.csv"
    if rng.exists():
        t = pd.read_csv(rng)
        t = t[(t.split == "test") & (t.column == "abs_yaw")]
        if len(t):
            r0 = t.iloc[0]
            nums.add("pose.test_abs_yaw.median", r0.q50, C.show(rng))
            nums.add("pose.test_abs_yaw.q95", r0.q95, C.show(rng))


def run(runs=None, tag="auto", rep=None):
    rep = rep or C.Report()
    rep(f"Phase 5 make_paper_tables [{tag}]")
    runs = runs or C.discover_runs()
    out = C.p5() / "paper" / "tables"
    nums = Numbers()
    dataset(nums, out)
    main_results(nums, runs, tag, out)
    pivot_table(C.p5() / "analysis" / "pose" / "top1_by_pose.csv", "abs_yaw_q", nums,
                "pose.top1_by_abs_yaw_q", out, "tab_pose",
                "Top-1 (test, lemma) by |yaw| quintile.", runs)
    pivot_table(C.p5() / "analysis" / "length" / "top1_by_length.csv", "syl_bin", nums,
                "length.top1_by_syllables", out, "tab_length",
                "Top-1 (test, lemma) by syllable count.", runs)
    homophones(nums, out)
    analysis_numbers(nums)
    C.write_json(C.p5() / "paper" / "numbers.json",
                 {"gt_tag": tag, "provisional": tag == "auto", "numbers": nums.d})
    rep(f"  {len(nums.d)} numbers -> {C.show(C.p5() / 'paper' / 'numbers.json')}; tables in "
        f"{C.show(out)}")
    return nums.d


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gt", default=None, help="default: the tag in inputs.json")
    args = ap.parse_args()
    C.utf8_stdout()
    tag = args.gt or (C.read_json(C.p5() / "inputs.json", {}) or {}).get("gt_tag", "auto")
    run(tag=tag)


if __name__ == "__main__":
    main()
