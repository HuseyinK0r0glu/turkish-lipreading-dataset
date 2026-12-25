"""The Phase 4 report (plan §3.1 report/, §6): tables, figures, report.md.

Built only from persisted artifacts (done.json, metrics_<gt_tag>.json, embeddings), so it
re-runs in seconds after any stage or a GT swap. Every spotting number carries its
`gt_tag`; auto-GT numbers are labelled PROVISIONAL. Trained-model spotting numbers are
always shown next to the null baselines.

  tables/stageA.csv              word Top-1/Top-5/macro per run, modality, split
  tables/spotting_<gt>.csv       sentence AP/AUC (sampled + reweighted), mAP@tau, F1,
                                 hit AP, oracle ceilings, nulls, CIs, per score type
  tables/ablations_<gt>.csv      every arm vs the shared reference (+ seed range)
  tables/paired_<gt>.csv         paired bootstrap arm - ref (word Top-1, macro AP)
  tables/label_views.csv         surface vs lemma: native, shared clips, lemma space
  tables/context_by_length.csv   context arms by core-length bin, effective padding
  figures/{data_scaling,context,sync}.png
  report.md
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import paths
from ..datasets.manifest import read_csv
from ..utils import state
from ..utils.atomic import read_json, write_csv, write_text
from . import bootstrap as BS
from .classify import label_views, surface_to_lemma_map

ARM_X = {"data_scaling": "data.train_fraction", "context": "data.window",
         "sync": "data.sync_quantile"}


def _runs(root):
    out = []
    for rd in state.run_dirs(root):
        d = state.read_done(rd)
        cfg = read_json(rd / "config.resolved.json", {}) or {}
        out.append({"dir": rd, "rel": rd.relative_to(root).as_posix(), "done": d,
                    "cfg": cfg, "key": d.get("key", {})})
    return out


def _kind(rel):
    return "ablation" if rel.startswith("ablations/") else "main"


def stage_a_table(runs):
    rows = []
    for r in runs:
        for f in sorted((r["dir"] / "metrics").glob("word_*.json")):
            m = read_json(f, {})
            parts = f.stem.split("_")
            split = parts[1]
            mod = parts[2] if len(parts) > 2 else "v"
            rows.append({"run": r["rel"], "kind": _kind(r["rel"]),
                         "model": r["cfg"].get("model", {}).get("name"),
                         "labeling": r["cfg"].get("run", {}).get("labeling"), "modality": mod,
                         "split": split, "n": m.get("n"), "top1": m.get("top1"),
                         "top5": m.get("top5"), "macro_top1": m.get("macro_top1"),
                         "chance": m.get("chance_top1")})
    return pd.DataFrame(rows)


def spotting_table(runs, tag):
    rows = []
    for r in runs:
        m = read_json(r["dir"] / "spotting" / f"metrics_{tag}.json")
        if not m:
            continue
        for mod, s in m["modalities"].items():
            for path_name, d in [("sliding", s["decode"].get("class_median"))] + \
                    ([("native", s["native"])] if "native" in s else []):
                if not d:
                    continue
                loc = d["localisation"]
                row = {"run": r["rel"], "kind": _kind(r["rel"]),
                       "model": r["cfg"]["model"]["name"], "labeling": r["cfg"]["run"]["labeling"],
                       "modality": mod, "headline": mod == m["headline_modality"],
                       "path": path_name, "gt": tag, "provisional": m["provisional"],
                       "score_type": s.get("score_type"), "nms_radius": s.get("nms_radius"),
                       "macro_ap": d["sentence"]["macro_ap"],
                       "macro_ap_reweighted": d["sentence"]["macro_ap_reweighted"],
                       "micro_ap": d["sentence"].get("micro_ap"),
                       "macro_auc": d["sentence"]["macro_auc"],
                       "prevalence": d["sentence"]["macro_prevalence"],
                       "ap_norm_prev": d["sentence"]["macro_ap_norm_prev"],
                       "sentence_f1@thr": d["sentence"]["macro_f1_at_threshold"]}
                for t, L in loc.items():
                    row[f"map@{t}"] = L["map"]
                    row[f"map@{t}_reweighted"] = L["map_reweighted"]
                    row[f"f1@{t}"] = L["f1_micro"]
                    row[f"recall@{t}"] = L["r_micro"]
                    row[f"oracle@{t}"] = L["oracle_recall_micro"]
                for rr, H in d.get("hit", {}).items():
                    row[f"hit_ap@{rr}"] = H["ap"]
                if path_name == "sliding":
                    for k, v in (s.get("null") or {}).items():
                        row[f"null_{k}_macro_ap"] = v["sentence"]["macro_ap"]
                        row[f"null_{k}_map@0.5"] = v["localisation"]["0.5"]["map"]
                    for t, L in s.get("whisper_time", {}).get("localisation", {}).items():
                        row[f"map@{t}_whisper_time"] = L["map"]
                    row["ap_vs_random_null"] = s.get("macro_ap_vs_random_null")
                    if "bootstrap" in s:
                        row["macro_ap_ci95"] = s["bootstrap"]["macro_ap_ci95"]
                        row["map@0.5_ci95"] = s["bootstrap"]["map@0.5_ci95"]
                    for st, v in s.get("score_types", {}).items():
                        row[f"{st}_macro_ap"] = v["macro_ap"]
                    if "peak_fwhm" in s["decode"]:
                        row["peak_fwhm_map@0.5"] = s["decode"]["peak_fwhm"]["localisation"]["0.5"]["map"]
                    if "window" in s["decode"]:
                        row["window_span_map@0.5 (diagnostic)"] = \
                            s["decode"]["window"]["localisation"]["0.5"]["map"]
                    row["oracle_on_test_f1 (not an operating point)"] = \
                        s["oracle_on_test"]["macro_sentence_f1"]
                rows.append(row)
    return pd.DataFrame(rows)


def ablation_table(runs, tag):
    rows = []
    for r in runs:
        if not r["rel"].startswith("ablations/"):
            continue
        parts = r["rel"].split("/")
        abl, arm = parts[1], parts[2]
        m = read_json(r["dir"] / "spotting" / f"metrics_{tag}.json")
        if not m:
            continue
        mod = m["headline_modality"]
        w = m["word"][mod]["test"]
        s = m["modalities"][mod]["decode"]["class_median"]
        cfg = r["cfg"]
        rows.append({"ablation": abl, "arm": arm, "model": cfg["model"]["name"],
                     "labeling": cfg["run"]["labeling"], "seed": cfg["train"]["seed"],
                     "window": cfg["data"]["window"],
                     "train_fraction": cfg["data"]["train_fraction"],
                     "sync_quantile": cfg["data"]["sync_quantile"],
                     "modalities": cfg["data"]["modalities"], "modality_eval": mod,
                     "word_top1": w["top1"], "word_macro_top1": w["macro_top1"],
                     "macro_ap": s["sentence"]["macro_ap"],
                     "map@0.5": s["localisation"]["0.5"]["map"], "gt": tag,
                     "provisional": m["provisional"],
                     "per_length_top1": json.dumps(w.get("per_length_top1", {}))})
        for other in [k for k in m["modalities"] if k != mod]:
            o = m["modalities"][other]["decode"]["class_median"]
            rows[-1][f"macro_ap[{other}]"] = o["sentence"]["macro_ap"]
            rows[-1][f"word_top1[{other}]"] = m["word"][other]["test"]["top1"]
    return pd.DataFrame(rows)


def paired(root, runs, tag, B=1000, seed=2026):
    """Paired bootstrap over test words: arm minus the reference run (seed 0)."""
    ref = [r for r in runs if r["rel"].startswith("ablations/ref/")]
    if not ref:
        return pd.DataFrame()
    ref = sorted(ref, key=lambda r: r["rel"])[0]
    rows = []

    def load(r):
        e = r["dir"] / "embeddings"
        if not (e / "test_index.csv").exists():
            return None
        idx = pd.read_csv(e / "test_index.csv", usecols=["clip_id", "label"],
                          dtype={"clip_id": str})
        sfx = "" if (e / "test_logits.npy").exists() else "_v"
        if not (e / f"test_logits{sfx}.npy").exists():
            return None
        hit = np.load(e / f"test_logits{sfx}.npy").astype(np.float32).argmax(1) == idx.label.to_numpy()
        return pd.Series(hit, index=idx.clip_id)

    base = load(ref)
    if base is None:
        return pd.DataFrame()
    rng = np.random.default_rng(seed)
    for r in runs:
        if not r["rel"].startswith("ablations/") or r is ref:
            continue
        if r["cfg"].get("run", {}).get("labeling") != ref["cfg"]["run"]["labeling"]:
            continue
        other = load(r)
        if other is None:
            continue
        common = base.index.intersection(other.index)
        a, b = base[common].to_numpy(float), other[common].to_numpy(float)
        n = len(common)
        if not n:
            continue
        diffs = [(b[i].mean() - a[i].mean()) for i in (rng.integers(0, n, n) for _ in range(B))]
        rows.append({"run": r["rel"], "reference": ref["rel"], "n_words": n,
                     "top1_diff": float(b.mean() - a.mean()), "top1_diff_ci95": BS.ci(diffs)})
    return pd.DataFrame(rows)


def label_view_table(runs):
    s2l_p = paths.phase3() / "surface_to_lemma.csv"
    if not s2l_p.exists():
        return pd.DataFrame()
    s2l = surface_to_lemma_map(read_csv(s2l_p))
    by = {}
    for r in runs:
        cfg = r["cfg"]
        if not cfg:
            continue
        group = r["rel"].rsplit("/", 1)[0]
        if r["rel"].startswith("ablations/label/") or r["rel"].startswith("ablations/ref/s"):
            group = "ablation3"
        # runs are sorted, so the first reference seed (s2026) is the one kept
        by.setdefault((group, cfg["model"]["name"]), {}).setdefault(cfg["run"]["labeling"], r)
    rows = []
    for (group, model), d in by.items():
        if not {"surface", "lemma"} <= set(d):
            continue
        views = []
        for lab in ("surface", "lemma"):
            e = d[lab]["dir"] / "embeddings"
            sfx = "" if (e / "test_logits.npy").exists() else "_v"
            if not (e / f"test_logits{sfx}.npy").exists():
                break
            idx = pd.read_csv(e / "test_index.csv", usecols=["clip_id", "label"],
                              dtype={"clip_id": str})
            meta = read_json(e / f"prototypes_meta{sfx}.json", {})
            views.append({"clip_id": idx.clip_id.to_numpy(), "label": idx.label.to_numpy(),
                          "logits": np.load(e / f"test_logits{sfx}.npy").astype(np.float32),
                          "names": meta.get("classes", [])})
        if len(views) != 2 or not views[0]["names"]:
            continue
        v = label_views(views[0], views[1], views[0]["names"], views[1]["names"], s2l)
        rows.append({"group": group, "model": model, **{f"{k}.{kk}": vv for k, d2 in v.items()
                                                       for kk, vv in d2.items()}})
    return pd.DataFrame(rows)


def context_table(abl):
    core = read_json(paths.cache() / "core_stats.json", {}) or {}
    pad = core.get("effective_padding", {})
    if abl.empty:
        return pd.DataFrame()
    ctx = abl[(abl.ablation == "context") | ((abl.ablation == "ref") & (abl.seed == abl.seed.min()))]
    rows = []
    for _, r in ctx.iterrows():
        bins = json.loads(r.per_length_top1)
        rows.append({"window": r.window, "effective_padding_per_side": pad.get(f"W{r.window}"),
                     "word_top1": r.word_top1, "macro_ap": r.macro_ap, "map@0.5": r["map@0.5"],
                     **{f"top1[{k}]": v[0] for k, v in bins.items()},
                     **{f"n[{k}]": v[1] for k, v in bins.items()}})
    return pd.DataFrame(rows).sort_values("window")


def figures(abl, fig_dir):
    if abl.empty:
        return []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    made = []
    ref = abl[abl.ablation == "ref"]
    for name, col, label in (("data_scaling", "train_fraction", "train fraction"),
                             ("context", "window", "window W (frames)"),
                             ("sync", "sync_quantile", "per-speaker sync quantile q")):
        part = abl[abl.ablation == name]
        if part.empty:
            continue
        pts = pd.concat([part, ref]).groupby(col)[["word_top1", "macro_ap", "map@0.5"]].agg(
            ["mean", "min", "max"])
        fig, ax = plt.subplots(figsize=(5, 3.4))
        for metric in ("word_top1", "macro_ap", "map@0.5"):
            x = pts.index.to_numpy(float)
            ax.plot(x, pts[(metric, "mean")], marker="o", label=metric)
            ax.fill_between(x, pts[(metric, "min")], pts[(metric, "max")], alpha=0.15)
        ax.set_xlabel(label)
        ax.set_title(name.replace("_", " "))
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig_dir.mkdir(parents=True, exist_ok=True)
        out = fig_dir / f"{name}.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        made.append(out)
    return made


def _md(df, cols=None, n=40):
    if df is None or df.empty:
        return "_(nothing yet)_\n"
    d = df[cols] if cols else df
    d = d.head(n).copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda x: f"{x:.4f}" if pd.notna(x) else "")
    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "|" + "---|" * len(d.columns)
    body = "\n".join("| " + " | ".join(map(str, r)) + " |" for r in d.itertuples(index=False))
    return f"{head}\n{sep}\n{body}\n"


def build(root=None, tags=("auto", "verified", "verified-only"), log=print) -> dict:
    root = Path(root or paths.artifacts())
    out = root / "report"
    runs = _runs(root)
    tdir = out / "tables"
    sa = stage_a_table(runs)
    write_csv(sa, tdir / "stageA.csv")
    present = [t for t in tags if any((r["dir"] / "spotting" / f"metrics_{t}.json").exists()
                                      for r in runs)]
    spot, abl = {}, {}
    for t in present:
        spot[t] = spotting_table(runs, t)
        abl[t] = ablation_table(runs, t)
        write_csv(spot[t], tdir / f"spotting_{t}.csv")
        write_csv(abl[t], tdir / f"ablations_{t}.csv")
        pr = paired(root, runs, t)
        if not pr.empty:
            write_csv(pr, tdir / f"paired_{t}.csv")
    lv = label_view_table(runs)
    if not lv.empty:
        write_csv(lv, tdir / "label_views.csv")
    first = present[0] if present else None
    ctxt = context_table(abl[first]) if first else pd.DataFrame()
    if not ctxt.empty:
        write_csv(ctxt, tdir / "context_by_length.csv")
    figs = figures(abl[first], out / "figures") if first else []
    md = ["# Phase 4 report", "",
          f"Built from {len(runs)} run directories under `{paths.show(root)}`.", "",
          "Ground truth: " + (", ".join(present) if present else "no evaluated run yet") + ". "
          "**Numbers on the `auto` GT are PROVISIONAL** (Whisper word timings, not "
          "human-verified; boundaries are +-2-3 frames against 9-15-frame words, so IoU 0.75 "
          "is dominated by GT jitter). Spotting numbers are quoted next to the null baselines "
          "(random scores, class-shuffled prototypes) run through the identical pipeline; "
          "`ap_vs_random_null` = (AP - AP_null) / (1 - AP_null). Val is ONE speaker, test "
          "TWO, all personal channels with large faces: no claim beyond this population.", "",
          "## Stage A: word classification (test)", "",
          _md(sa[sa.split == "test"] if not sa.empty else sa,
              ["run", "modality", "n", "top1", "top5", "macro_top1", "chance"] if not sa.empty else None)]
    for t in present:
        s = spot[t]
        md += [f"## Stage B: spotting, GT `{t}`" + (" (PROVISIONAL)" if t == "auto" else ""), "",
               _md(s[s.headline] if not s.empty else s,
                   [c for c in ["run", "path", "macro_ap", "macro_ap_reweighted",
                                "null_random_scores_macro_ap", "null_shuffled_prototypes_macro_ap",
                                "ap_vs_random_null", "map@0.5", "map@0.5_whisper_time",
                                "oracle@0.5", "f1@0.5",
                                "hit_ap@4"] if c in s.columns] if not s.empty else None),
               "", f"## Stage C: ablations, GT `{t}`", "",
               _md(abl[t], [c for c in ["ablation", "arm", "model", "seed", "modality_eval",
                                        "word_top1", "macro_ap", "map@0.5"]
                            if c in abl[t].columns] if not abl[t].empty else None), ""]
    if not lv.empty:
        md += ["## Surface vs lemma (three views)", "", _md(lv), ""]
    if not ctxt.empty:
        md += ["## Context window by core length", "", _md(ctxt), ""]
    md += ["## Figures", ""] + [f"![{f.stem}](figures/{f.name})" for f in figs] + [""]
    md += ["## Caveats", "",
           "- Labels are audio-derived (Whisper): A-only results of the AV models are close to "
           "a ceiling, not lip reading; V-only is their headline.",
           "- Whisper word times run about 3.5 frames early, and training windows are centred on "
           "them. On a verified GT every model therefore localises early by that constant: "
           "`map@0.5` includes this penalty, `map@0.5_whisper_time` removes it (verified spans "
           "moved back by `spot.whisper_lead_frames`). Sentence-level AP is not affected.",
           "- The sync ablation can only TIGHTEN Phase 2's gates (words under 2.5 were dropped).",
           "- Prototype spotting has no background model; false positives are expected.",
           "- `oracle_on_test` thresholds are not operating points.", ""]
    write_text(out / "report.md", "\n".join(md))
    log(f"  report: {paths.show(out / 'report.md')} ({len(runs)} runs, GT {present})")
    return {"runs": len(runs), "gt": present, "figures": [f.name for f in figs]}
