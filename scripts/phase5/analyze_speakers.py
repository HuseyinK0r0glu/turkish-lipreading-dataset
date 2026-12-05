"""Phase 5 step 5 (plan §3.5): performance by speaker and channel.

On the official split the held-out population is three people: val levent_gultekin, test
yilmaz_ozdil + ozlem_gurses, all personal channels with large faces. Per-speaker numbers
are reported with clustered CIs and the n is stated; nothing here generalises to "speakers"
or "channels". For a real spread, the optional speaker-fold study (make_cv_folds.py) holds
out TV-studio speakers; its results are folded in when present.

Writes artifacts/phase5/analysis/speakers/:
  word_by_speaker.csv      Top-1 (clustered 95% CI), Top-5, median face height, channel,
                           per run / modality / split / speaker
  spotting_by_speaker_<gt>.csv  per-speaker macro AP from Phase 4's metrics (its
                           `per_speaker_macro_ap` is keyed by the sentence table's speaker
                           code; mapped back to names here)
  spread.csv               per run: best / worst eval speaker and the gap
  cv_by_speaker.csv        speaker-fold study: Top-1 per held-out speaker with channel type
                           and face height (only when artifacts/phase5/cv/ has results)

    uv run python scripts/phase5/analyze_speakers.py
"""
import argparse

import numpy as np
import pandas as pd

import analyze_pose as AP
import common as C

OUT = "speakers"
KEY = ["model", "labeling", "modality", "split"]


def word_table(df, seed):
    t = C.rate_table(df, KEY + ["speaker_id"], value="hit", seed=seed,
                     extra=["hit5", "logp_true"])
    meta = df.groupby("speaker_id").agg(channel=("channel", "first"),
                                        median_face_height_px=("face_height_px", "median"))
    return t.merge(meta.reset_index(), on="speaker_id", how="left")


def sentence_speakers():
    p = C.phase3() / "sentence_test.csv"
    if not p.exists():
        return []
    s = C.read_csv(p, usecols=["speaker_id", "n_words"])
    s = s[s.n_words.astype(int) > 0]
    return sorted(s.speaker_id.unique())          # lipspot manifest._codes order


def spotting_table(runs, tag):
    names = sentence_speakers()
    rows = []
    for r in runs:
        m = C.read_json(r.dir / "spotting" / f"metrics_{tag}.json")
        if not m:
            continue
        for mod, s in m.get("modalities", {}).items():
            per = (s.get("decode", {}).get("class_median") or {}).get("per_speaker_macro_ap", {})
            for code, (ap, n) in per.items():
                try:
                    spk = names[int(code)]
                except (ValueError, IndexError):
                    spk = str(code)
                rows.append({"model": r.model, "labeling": r.labeling, "modality": mod,
                             "gt_tag": tag, "speaker_id": spk, "macro_ap": C.fnum(ap),
                             "classes": int(n)})
    return pd.DataFrame(rows)


def spread(word):
    rows = []
    for key, g in word.groupby(KEY, sort=False):
        if len(g) < 2:
            continue
        best, worst = g.loc[g.hit.idxmax()], g.loc[g.hit.idxmin()]
        rows.append(dict(zip(KEY, key), speakers=len(g), best=best.speaker_id,
                         best_top1=best.hit, worst=worst.speaker_id, worst_top1=worst.hit,
                         gap=C.fnum(best.hit - worst.hit)))
    return pd.DataFrame(rows)


def channel_types() -> dict:
    p = C.HERE / "channel_types.csv"
    if not p.exists():
        return {}
    t = pd.read_csv(p, keep_default_na=False)
    return dict(zip(t.channel, t.channel_type))


def cv_table():
    """Per held-out speaker of every speaker fold that has finished its Phase 4 eval."""
    base = C.p5() / "cv"
    rows = []
    types = channel_types()
    for fold in sorted(base.glob("fold_*")):
        p3 = fold / "data" / "phase3"
        for res in sorted((fold / "phase4").glob("*/*/metrics/word_test.json")):
            run_dir = res.parent.parent
            m = C.read_json(res, {}) or {}
            w = p3 / "word_test.csv"
            meta = pd.DataFrame()
            if w.exists():
                t = C.read_csv(w, usecols=["speaker_id", "channel", "face_height_px"])
                t["face_height_px"] = pd.to_numeric(t.face_height_px, errors="coerce")
                meta = t.groupby("speaker_id").agg(channel=("channel", "first"),
                                                   median_face_height_px=("face_height_px",
                                                                          "median"))
            for spk, (top1, n) in (m.get("per_speaker_top1") or {}).items():
                ch = meta.channel.get(spk, "") if len(meta) else ""
                rows.append({"fold": fold.name, "run": run_dir.relative_to(fold / "phase4")
                             .as_posix(), "speaker_id": spk, "top1": C.fnum(top1), "n": int(n),
                             "channel": ch, "channel_type": types.get(ch, "personal"),
                             "median_face_height_px": C.fnum(
                                 meta.median_face_height_px.get(spk, np.nan) if len(meta)
                                 else np.nan, 1)})
    return pd.DataFrame(rows)


def run(runs=None, tag="auto", rep=None, seed=None):
    rep = rep or C.Report()
    rep("Phase 5 analyze_speakers")
    runs = [r for r in (runs or C.discover_runs()) if r.has_embeddings()]
    df = AP.load_all(runs)
    seed = C.seed_from_splits() if seed is None else seed
    d = C.p5() / "analysis" / OUT
    out = {}
    if len(df):
        word = word_table(df, seed)
        C.write_csv(word, d / "word_by_speaker.csv")
        sp = spread(word)
        if len(sp):
            C.write_csv(sp, d / "spread.csv")
        out["speakers"] = int(word.speaker_id.nunique())
        for r in runs:
            sel = word[(word.model == r.model) & (word.labeling == r.labeling)
                       & (word.modality == r.headline)]
            rep(f"  {r.name:26} " + "  ".join(f"{s.speaker_id} ({s.split}): {s.hit:.3f} "
                                             f"[{s.ci_lo:.3f}, {s.ci_hi:.3f}]"
                                             for s in sel.itertuples(index=False)))
    st = spotting_table(runs, tag)
    if len(st):
        C.write_csv(st, d / f"spotting_by_speaker_{tag}.csv")
    cv = cv_table()
    if len(cv):
        C.write_csv(cv, d / "cv_by_speaker.csv")
        rep(f"  speaker-fold study: {cv.speaker_id.nunique()} held-out speakers in "
            f"{cv.fold.nunique()} folds")
    else:
        rep("  speaker-fold study: no results under artifacts/phase5/cv/ (optional, "
            "make_cv_folds.py)")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gt", default=None, help="default: the tag in inputs.json")
    args = ap.parse_args()
    C.utf8_stdout()
    tag = args.gt or (C.read_json(C.p5() / "inputs.json", {}) or {}).get("gt_tag", "auto")
    run(tag=tag)


if __name__ == "__main__":
    main()
