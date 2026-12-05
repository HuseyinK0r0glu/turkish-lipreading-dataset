"""Phase 5 figures (plan §5): PNG plots from the analysis tables, and crop-only montages.

Every figure is drawn from a CSV in artifacts/phase5/analysis/ and saved next to a copy
of the exact rows it plots (`figures/<name>.csv`), which is the table view of the figure.
Colours: the validated categorical order (dataviz reference palette, light mode: blue,
orange, aqua, yellow, magenta, green, violet), one fixed colour per MODEL whatever the
figure, plus a distinct marker per model so identity never rests on colour alone. Bins
with fewer than 200 items are drawn hollow and grey-labelled ("thin"). One y-axis per
panel; thin lines; recessive grid.

  pose_top1.png           Top-1 by |yaw| quintile and by centred-pitch quintile, per model
  length_top1.png         Top-1 by characters and by syllables, per model
  confusion_categories.png  observed vs expected share of look-alike categories (top 50)
  spotting_fp.png         false-positive categories, stacked, per model
  speakers_top1.png       Top-1 per held-out speaker, per model
  montage_<run>.png       middle frame of the word core for the top confused pairs
                          (88x88 mouth crops only: the release rule applies to figures)

    uv run python scripts/phase5/figures.py
"""
import argparse

import numpy as np
import pandas as pd

import common as C

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
MODELS = ["conv3d_bigru", "resnet_mstcn", "swinlip", "avkt", "avhubert_lora"]
MARKERS = ["o", "s", "^", "D", "v"]
TEXT, TEXT2, GRID, NEUTRAL = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#9c9c9c"
FP_CATS = ("localisation", "class_word_unlabelled", "morph", "viseme_identical", "viseme_ed1",
           "other_word", "no_word")


def plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as p
    p.rcParams.update({"font.size": 9, "axes.edgecolor": NEUTRAL, "axes.labelcolor": TEXT,
                       "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True,
                       "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                       "axes.spines.top": False, "axes.spines.right": False,
                       "legend.frameon": False, "savefig.dpi": 200})
    return p


def style(model):
    i = MODELS.index(model) if model in MODELS else len(MODELS) - 1
    return SERIES[i], MARKERS[i]


def save(fig, name, table: pd.DataFrame, out):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", bbox_inches="tight", facecolor="white")
    C.write_csv(table, out / f"{name}.csv")
    import matplotlib.pyplot as p
    p.close(fig)
    return out / f"{name}.png"


def line_panel(ax, t, title, xlabel, labeling="lemma", split="test"):
    t = t[(t.labeling == labeling) & (t.split == split)]
    bins = list(dict.fromkeys(t.bin))
    x = np.arange(len(bins))
    for model in [m for m in MODELS if m in set(t.model)]:
        g = t[t.model == model].set_index("bin").reindex(bins)
        col, mk = style(model)
        y = g.hit.to_numpy(float)
        lo = y - g.ci_lo.to_numpy(float)
        hi = g.ci_hi.to_numpy(float) - y
        ax.errorbar(x, y, yerr=[np.clip(lo, 0, None), np.clip(hi, 0, None)], color=col,
                    marker=mk, markersize=5, linewidth=1.5, capsize=2, label=model)
        thin = g.thin.fillna(0).to_numpy(bool)
        if thin.any():
            ax.scatter(x[thin], y[thin], s=36, marker=mk, facecolors="white", edgecolors=col,
                       zorder=3)
    ax.set_xticks(x, bins, rotation=30, ha="right")
    ax.set_title(title, color=TEXT, fontsize=9, loc="left")
    ax.set_xlabel(xlabel, color=TEXT2)
    ax.set_ylabel("Top-1 (test)", color=TEXT2)
    return t


def legend_below(fig, ax, note=True):
    """One legend under the panels (never over the data); hollow markers = thin bins."""
    h, lab = ax.get_legend_handles_labels()
    if note:
        from matplotlib.lines import Line2D
        h.append(Line2D([], [], marker="o", linestyle="", markerfacecolor="white",
                        markeredgecolor=TEXT2))
        lab.append("hollow: < 200 items")
    fig.legend(h, lab, loc="lower center", ncol=min(len(lab), 6), fontsize=7,
               bbox_to_anchor=(0.5, -0.13))


def headline(t, runs):
    head = {(r.model, r.labeling): r.headline for r in runs}
    keep = [head.get((m, l)) == mod for m, l, mod in zip(t.model, t.labeling, t.modality)]
    return t[keep]


def fig_pose(runs, out, p):
    path = C.p5() / "analysis" / "pose" / "top1_by_pose.csv"
    if not path.exists():
        return None
    t = headline(pd.read_csv(path, keep_default_na=False), runs)
    t = t[(t.speaker_id == "all")]
    fig, axes = p.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    a = line_panel(axes[0], t[t.slice == "abs_yaw_q"], "Top-1 by |yaw| (quintiles)",
                   "|yaw| (degrees)")
    b = line_panel(axes[1], t[t.slice == "pitch_c_q"], "Top-1 by centred pitch (quintiles)",
                   "pitch - speaker median (degrees)")
    legend_below(fig, axes[1])
    return save(fig, "pose_top1", pd.concat([a, b]), out)


def fig_length(runs, out, p):
    path = C.p5() / "analysis" / "length" / "top1_by_length.csv"
    if not path.exists():
        return None
    t = headline(pd.read_csv(path, keep_default_na=False), runs)
    fig, axes = p.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    a = line_panel(axes[0], t[t.slice == "chars_bin"], "Top-1 by word length (lemma classes)",
                   "characters")
    b = line_panel(axes[1], t[t.slice == "syl_bin"], "Top-1 by syllables", "syllables")
    legend_below(fig, axes[1])
    return save(fig, "length_top1", pd.concat([a, b]), out)


def fig_confusions(runs, out, p):
    path = C.p5() / "analysis" / "confusions" / "category_shares.csv"
    if not path.exists():
        return None
    t = headline(pd.read_csv(path, keep_default_na=False), runs)
    t = t[t.top_n == 50]
    labs = [l for l in ("lemma", "surface") if l in set(t.labeling)]
    fig, axes = p.subplots(1, len(labs), figsize=(4.6 * len(labs), 3.4), squeeze=False)
    for ax, lab in zip(axes[0], labs):
        g = t[t.labeling == lab]
        cats = list(dict.fromkeys(g.category))
        models = [m for m in MODELS if m in set(g.model)]
        w = 0.8 / (len(models) + 1)
        x = np.arange(len(cats))
        exp = g.groupby("category").expected_share.first().reindex(cats)
        ax.bar(x - 0.4 + w / 2, exp, width=w * 0.9, color=NEUTRAL, label="expected (random pairs)")
        for k, m in enumerate(models, 1):
            gm = g[g.model == m].set_index("category").reindex(cats)
            ax.bar(x - 0.4 + w / 2 + k * w, gm.observed_share, width=w * 0.9,
                   color=style(m)[0], label=m)
        ax.set_xticks(x, cats)
        ax.set_ylabel("share of top confused pairs", color=TEXT2)
        ax.set_title(f"Confused pairs by look-alike category ({lab})", color=TEXT,
                     fontsize=9, loc="left")
    legend_below(fig, axes[0][-1], note=False)
    return save(fig, "confusion_categories", t, out)


def fig_spotting_fp(runs, out, p, tag):
    path = C.p5() / "analysis" / "spotting_errors" / f"fp_categories_{tag}.csv"
    if not path.exists():
        return None
    t = headline(pd.read_csv(path, keep_default_na=False), runs)
    t = t[t.labeling == "lemma"] if (t.labeling == "lemma").any() else t
    models = [m for m in MODELS if m in set(t.model)]
    fig, ax = p.subplots(figsize=(6.5, 3.2))
    left = np.zeros(len(models))
    for i, cat in enumerate(FP_CATS):
        vals = np.array([t[(t.model == m) & (t.category == cat)].share.sum() for m in models])
        ax.barh(models, vals, left=left, color=SERIES[i % len(SERIES)], edgecolor="white",
                linewidth=1.5, label=cat)
        left += vals
    ax.set_xlabel(f"share of false positives above threshold [{tag} GT]", color=TEXT2)
    ax.set_xlim(0, 1)
    ax.legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    ax.set_title("What the spotters' false positives are", color=TEXT, fontsize=9, loc="left")
    return save(fig, "spotting_fp", t, out)


def fig_speakers(runs, out, p):
    path = C.p5() / "analysis" / "speakers" / "word_by_speaker.csv"
    if not path.exists():
        return None
    t = headline(pd.read_csv(path, keep_default_na=False), runs)
    t = t[t.labeling == "lemma"] if (t.labeling == "lemma").any() else t
    spk = list(dict.fromkeys(t.sort_values("split").speaker_id))
    models = [m for m in MODELS if m in set(t.model)]
    fig, ax = p.subplots(figsize=(6.5, 3.2))
    w = 0.8 / max(len(models), 1)
    x = np.arange(len(spk))
    for k, m in enumerate(models):
        g = t[t.model == m].set_index("speaker_id").reindex(spk)
        y = g.hit.to_numpy(float)
        err = [np.clip(y - g.ci_lo.to_numpy(float), 0, None),
               np.clip(g.ci_hi.to_numpy(float) - y, 0, None)]
        ax.bar(x - 0.4 + w / 2 + k * w, y, width=w * 0.9, color=style(m)[0], yerr=err,
               ecolor=TEXT2, capsize=2, label=m)
    split_of = dict(zip(t.speaker_id, t.split))
    ax.set_xticks(x, [f"{s}\n({split_of[s]})" for s in spk])
    ax.set_ylabel("Top-1", color=TEXT2)
    ax.set_title("Top-1 per held-out speaker (n = speakers shown)", color=TEXT, fontsize=9,
                 loc="left")
    ax.legend(fontsize=7)
    return save(fig, "speakers_top1", t, out)


def middle_frame(row, word_rows):
    """Middle frame of the word core of one clip, uint8 88x88, from its npz."""
    r = word_rows.get(row)
    if r is None:
        return None
    path = C.resolve(r["npz_path"])
    if not path.exists():
        return None
    off = int(r["syncnet_offset"])
    f0 = C.K.frame_of(float(r["word_start_sec"])) + off
    f1 = max(f0 + 1, C.K.frame_of(float(r["word_end_sec"])) + off)
    frames = np.load(path)["frames"]
    mid = int(np.clip((f0 + f1) // 2, 0, len(frames) - 1))
    return frames[mid]


def fig_montages(runs, out, p, max_pairs=10, per_side=3):
    path = C.p5() / "analysis" / "confusions" / "montage_pairs.csv"
    if not path.exists():
        return []
    mp = pd.read_csv(path, keep_default_na=False, dtype={"clip_id": str})
    cols = ["clip_id", "npz_path", "syncnet_offset", "word_start_sec", "word_end_sec"]
    word_rows = {}
    for s in ("test",):
        w = C.read_csv(C.phase3() / f"word_{s}.csv", usecols=cols)
        w = w[w.clip_id.isin(set(mp.clip_id))]
        word_rows.update({r["clip_id"]: r for r in w.to_dict("records")})
    written = []
    for r in runs:
        g = mp[(mp.model == r.model) & (mp.labeling == r.labeling) & (mp.modality == r.headline)]
        if not len(g):
            continue
        pairs = list(dict.fromkeys(zip(g["rank"], g.a, g.b)))[:max_pairs]
        fig, axes = p.subplots(len(pairs), 2 * per_side,
                               figsize=(1.1 * 2 * per_side, 1.25 * len(pairs)), squeeze=False)
        for i, (rank, a, b) in enumerate(pairs):
            for side, (true, pred) in enumerate(((a, b), (b, a))):
                ex = g[(g["rank"] == rank) & (g.true == true)].clip_id.tolist()[:per_side]
                for j in range(per_side):
                    ax = axes[i][side * per_side + j]
                    ax.axis("off")
                    img = middle_frame(ex[j], word_rows) if j < len(ex) else None
                    if img is not None:
                        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
                    if j == 0:
                        ax.set_title(f"{true} -> {pred}", fontsize=6, color=TEXT, loc="left")
        fig.suptitle(f"{r.name}: top confused pairs (mouth crops, middle frame of the word)",
                     fontsize=8, color=TEXT)
        written.append(save(fig, f"montage_{r.name}", g, out))
    return written


def run(runs=None, tag="auto", rep=None):
    rep = rep or C.Report()
    rep("Phase 5 figures")
    runs = [r for r in (runs or C.discover_runs()) if r.has_embeddings()]
    p = plt()
    out = C.p5() / "figures"
    made = [fig_pose(runs, out, p), fig_length(runs, out, p), fig_confusions(runs, out, p),
            fig_spotting_fp(runs, out, p, tag), fig_speakers(runs, out, p)]
    made += fig_montages(runs, out, p)
    made = [m for m in made if m]
    rep(f"  {len(made)} figures in {C.show(out)}")
    return made


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gt", default=None, help="default: the tag in inputs.json")
    args = ap.parse_args()
    C.utf8_stdout()
    tag = args.gt or (C.read_json(C.p5() / "inputs.json", {}) or {}).get("gt_tag", "auto")
    run(tag=tag)


if __name__ == "__main__":
    main()
