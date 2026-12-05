"""Phase 5 step 1 (plan §3.1): one row per evaluated word clip, model side + item side.

For every main Phase 4 run, inference modality and eval split (val, test), joins the
persisted `embeddings/{split}_index.csv` + `{split}_logits*.npy` with
`data/phase3/word_{split}.csv` on clip_id and writes
artifacts/phase5/items/<model>_<labeling>/<split>_<mod>.csv.gz:

  model side   label, pred, hit, hit5, logp_true (log-softmax of the true class),
               rank_true (1 = top), margin (top-1 minus top-2 probability)
  item side    speaker_id, channel, npz_path (the bootstrap cluster), core_len,
               mean_yaw, abs_yaw, mean_pitch, pitch_c (pitch minus the speaker's median
               over that split's word rows), face_height_px, mouth_width_px,
               word_sync_conf, syncnet_score, confidence, lip_motion, n_frames
  label side   chars, syllables, viseme (main map), surface_class, lemma_class,
               suffix_len (letters the clip's surface form adds to its lemma stem),
               train_n of the class
  verification verdicts / verified / label_fix (only once verification/verified.csv exists)

Asserts: one output row per index row, every clip_id found in the word file, and the
index label equal to the word row's label. Zero model calls.

    uv run python scripts/phase5/join_items.py
"""
import argparse

import numpy as np
import pandas as pd

import common as C
import visemes as V

WORD_COLS = ["clip_id", "npz_path", "speaker_id", "channel", "face_height_px",
             "mouth_width_px", "mean_yaw", "mean_pitch", "word_sync_conf", "syncnet_score",
             "confidence", "lip_motion", "n_frames", "surface_form", "lemma", "label_surface",
             "label_lemma"]
NUM = ["face_height_px", "mouth_width_px", "mean_yaw", "mean_pitch", "word_sync_conf",
       "syncnet_score", "confidence", "lip_motion", "n_frames"]


def class_names(labeling):
    from lipspot.datasets import manifest as M
    return M.class_index(labeling, write_cache=False).names


def model_side(logits: np.ndarray, labels: np.ndarray, chunk=20_000) -> dict:
    n = len(labels)
    out = {k: np.empty(n, t) for k, t in [("pred", np.int64), ("hit5", np.int8),
                                           ("logp_true", np.float32), ("rank_true", np.int32),
                                           ("margin", np.float32)]}
    for a in range(0, n, chunk):
        z = logits[a:a + chunk].astype(np.float64)
        y = labels[a:a + chunk]
        z -= z.max(1, keepdims=True)
        lse = np.log(np.exp(z).sum(1))
        logp = z - lse[:, None]
        true = logp[np.arange(len(y)), y]
        out["pred"][a:a + chunk] = logp.argmax(1)
        out["rank_true"][a:a + chunk] = (logp > true[:, None]).sum(1) + 1
        out["hit5"][a:a + chunk] = out["rank_true"][a:a + chunk] <= 5
        out["logp_true"][a:a + chunk] = true
        top2 = np.sort(logp, axis=1)[:, -2:] if logp.shape[1] > 1 else np.c_[logp, logp]
        out["margin"][a:a + chunk] = np.exp(top2[:, 1]) - np.exp(top2[:, 0])
    return out


def word_side(split: str) -> pd.DataFrame:
    path = C.require(C.phase3() / f"word_{split}.csv", "scripts/phase3/build_splits.py")
    head = pd.read_csv(path, nrows=0).columns
    w = C.read_csv(path, usecols=[c for c in WORD_COLS if c in head])
    for c in NUM:
        if c in w.columns:
            w[c] = pd.to_numeric(w[c], errors="coerce")
        else:
            w[c] = np.nan
    w["abs_yaw"] = w.mean_yaw.abs()
    w["pitch_c"] = w.mean_pitch - w.groupby("speaker_id").mean_pitch.transform("median")
    return w


def label_features(labels: pd.Series, w: pd.DataFrame, labeling: str, train_n: dict):
    f = pd.DataFrame(index=labels.index)
    uniq = labels.unique()
    chars = {c: len(C.letters(c)) for c in uniq}
    syl = {c: C.syllables(c) for c in uniq}
    vis = {c: V.viseme_string(c) for c in uniq}
    f["chars"] = labels.map(chars)
    f["syllables"] = labels.map(syl)
    f["viseme"] = labels.map(vis)
    surf = w.label_surface.where(w.label_surface != "", w.surface_form.map(C.surface_class))
    lem = w.label_lemma.where(w.label_lemma != "", w.lemma.map(C.turkish_lower))
    f["surface_class"] = surf.to_numpy()
    f["lemma_class"] = lem.to_numpy()
    f["suffix_len"] = [C.suffix_len(s, l) for s, l in zip(surf, lem)]
    f["train_n"] = labels.map(train_n)
    return f


def verification():
    path = C.phase3() / "verification" / "verified.csv"
    if not path.exists():
        return None
    v = C.read_csv(path)
    v = v[v.kind == "word"]
    return v[["clip_id", "verdicts", "verified", "label_fix"]].drop_duplicates("clip_id")


def build_one(run, split, mod, words, names, train_n, ver) -> pd.DataFrame:
    edir = run.dir / "embeddings"
    idx = pd.read_csv(edir / f"{split}_index.csv", keep_default_na=False,
                      dtype={"clip_id": str, "speaker": str})
    logits = np.load(edir / f"{split}_logits{run.sfx(mod)}.npy")
    if len(logits) != len(idx):
        raise SystemExit(f"{run.rel} {split} {mod}: {len(logits)} logit rows vs "
                         f"{len(idx)} index rows")
    labels = idx.label.to_numpy(np.int64)
    ms = model_side(logits, labels)
    w = words.set_index("clip_id")
    missing = ~idx.clip_id.isin(w.index)
    if missing.any():
        raise SystemExit(f"{run.rel} {split}: {int(missing.sum())} index clip_ids not in "
                         f"word_{split}.csv (e.g. {idx.clip_id[missing].iloc[0]})")
    wr = w.loc[idx.clip_id].reset_index()
    lab_col = f"label_{run.labeling}"
    names_arr = np.asarray(names, dtype=object)
    label_names = pd.Series(names_arr[labels])
    bad = (wr[lab_col].to_numpy() != label_names.to_numpy())
    if bad.any():
        raise SystemExit(f"{run.rel} {split}: {int(bad.sum())} index labels differ from "
                         f"word_{split}.csv {lab_col} (e.g. {idx.clip_id[bad].iloc[0]})")
    out = pd.DataFrame({
        "clip_id": idx.clip_id, "speaker_id": wr.speaker_id, "channel": wr.channel,
        "npz_path": wr.npz_path, "core_len": idx.core_len.astype(int),
        "label": label_names, "pred": names_arr[ms["pred"]],
        "hit": (ms["pred"] == labels).astype(np.int8), "hit5": ms["hit5"],
        "logp_true": np.round(ms["logp_true"], 5), "rank_true": ms["rank_true"],
        "margin": np.round(ms["margin"], 5)})
    for c in NUM + ["abs_yaw", "pitch_c"]:
        out[c] = wr[c].to_numpy()
    feats = label_features(label_names, wr, run.labeling, train_n)
    out = pd.concat([out, feats.reset_index(drop=True)], axis=1)
    if ver is not None:
        out = out.merge(ver, on="clip_id", how="left")
    out.insert(0, "split", split)
    out.insert(0, "modality", mod)
    out.insert(0, "labeling", run.labeling)
    out.insert(0, "model", run.model)
    return out


def run(runs=None, rep=None) -> list:
    rep = rep or C.Report()
    rep("Phase 5 join_items")
    runs = [r for r in (runs or C.discover_runs()) if r.has_embeddings()]
    if not runs:
        rep("  no Phase 4 main run with embeddings: nothing to join")
        return []
    words = {s: word_side(s) for s in C.EVAL_SPLITS}
    ver = verification()
    names, train_n = {}, {}
    for lab in sorted({r.labeling for r in runs}):
        names[lab] = class_names(lab)
        v = C.read_csv(C.phase3() / f"vocab_{lab}.csv", usecols=["class", "train_n"])
        train_n[lab] = dict(zip(v["class"], v.train_n.astype(int)))
    written = []
    for r in runs:
        for mod in r.mods:
            for split in C.EVAL_SPLITS:
                df = build_one(r, split, mod, words[split], names[r.labeling],
                               train_n[r.labeling], ver)
                path = C.p5() / "items" / r.name / f"{split}_{mod}.csv.gz"
                C.write_csv_gz(df, path)
                written.append(path)
                rep(f"  {r.name:26} {split:4} {mod:2}: {len(df):8,} items, Top-1 "
                    f"{df.hit.mean():.4f}")
    return written


def load(run_name: str, split: str, mod: str) -> pd.DataFrame:
    path = C.p5() / "items" / run_name / f"{split}_{mod}.csv.gz"
    if not path.exists():
        raise SystemExit(f"missing {C.show(path)} - run join_items.py first")
    return C.read_table(path, dtype={"clip_id": str, "label": str, "pred": str,
                                     "viseme": str, "surface_class": str,
                                     "lemma_class": str, "speaker_id": str})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.parse_args()
    C.utf8_stdout()
    run()


if __name__ == "__main__":
    main()
