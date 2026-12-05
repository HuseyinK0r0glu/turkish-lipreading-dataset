"""Phase 5 (plan §4.2-4.4): stage the public dataset package for HuggingFace.

Input: data/phase3/release/ (Phase 3's public metadata, built by
scripts/phase3/make_release.py, including norm_stats.json), the Phase 3 word / sentence
files for the extra covariates, data/lip_crops/ for the pixels. Output:
artifacts/phase5/release/v<version>/ (public) and artifacts/phase5/release/private/
(the maps back to real names and ids: NEVER published).

Owner decisions applied (2026-12-05, plans/PHASE5_REPORT.md):
  * speakers and channels are PSEUDONYMS (spk_07, ch_03) plus a channel_type column
    (outlet / personal, from scripts/phase5/channel_types.csv); the map is private and
    re-used on re-runs so a speaker keeps its pseudonym across versions
  * crops are shipped NORMALISED as the project plan PDF says (LRW-1000 convention):
    x = (pixel / 255 - mean) / std with the global train mean / std of norm_stats.json,
    stored as float16 (T, 88, 88); norm_stats.json says how to undo it
  * clip ids are opaque and stable: <speaker>_<sha1(source npz)[:10]>_{w,s}<index>; the
    current ids carry the episode title, so they are not published
  * no license is chosen yet: the card says so, and check_release.py flags it

Package layout:
  README.md                      dataset card (every number generated from the files)
  words_{train,val,test}.csv     word clips: labels, timings, frame range in the source
                                 clip array, pseudonymous speaker / channel, covariates
  sentences_{val,test}.csv       sentence clips (the spotting evaluation pool)
  vocab_{surface,lemma}.csv  surface_to_lemma.csv  splits.json  speaker_table.csv
  stats/                         class frequencies, per-speaker / per-channel tables, lengths
  spotting_gt/                   queries, negatives, classes (+ test_gt_verified) and
                                 resolved/<gt>_<labeling>.csv, what benchmark_eval.py reads
  crops/<split>/<split>-NNNNN.tar   one .npz per source clip: frames float16 (T,88,88)
                                 normalised, good (T,) bool, sync_conf (T,) float16, fps
  crops_index.csv                source_key -> split, speaker, shard, member, n_frames
  norm_stats.json  benchmark_eval.py  load_example.py  checksums.sha256

    uv run python scripts/phase5/make_hf_release.py --dry-run
    uv run python scripts/phase5/make_hf_release.py                      # everything
    uv run python scripts/phase5/make_hf_release.py --speakers yilmaz_ozdil --out <dir>
    uv run python scripts/phase5/make_hf_release.py --no-crops           # metadata only

Resumable: a shard whose sidecar lists the same members is not rewritten.
"""
import argparse
import hashlib
import io
import os
import re
import shutil
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

import common as C
from lipspot.utils import atomic as ATOMIC

VERSION = "1.0"
CLIPS_PER_SHARD = 500
COVARIATES_W = ["confidence", "word_sync_conf", "syncnet_score", "face_height_px",
                "mouth_width_px", "mean_yaw", "mean_pitch"]
COVARIATES_S = ["face_height_px", "mouth_width_px", "mean_yaw", "mean_pitch",
                "syncnet_score", "sentence_sync_conf"]
WORD_OUT = ["clip_id", "source_key", "split", "speaker_id", "channel_id", "channel_type",
            "label_surface", "label_lemma", "in_vocab_surface", "in_vocab_lemma",
            "surface_form", "lemma", "word_start_sec", "word_end_sec", "frame_start",
            "frame_end", "n_frames", "fps"] + COVARIATES_W
SENT_OUT = ["clip_id", "source_key", "split", "speaker_id", "channel_id", "channel_type",
            "text", "word_spans", "frame_start", "frame_end", "n_frames", "fps"] + COVARIATES_S
GT_TAGS = ("auto", "verified", "verified-only")


# --------------------------------------------------------------- pseudonyms ----
def private_dir() -> Path:
    return C.p5() / "release" / "private"


def channel_types() -> dict:
    t = pd.read_csv(C.HERE / "channel_types.csv", keep_default_na=False)
    return dict(zip(t.channel, t.channel_type))


def pseudonym_map(names, prefix, path: Path, seed: int) -> dict:
    """real name -> prefix_NN. Existing entries in `path` are kept (stable across
    versions); new names get the next numbers in a seeded random order (so the numbers
    do not follow the alphabet of the real names)."""
    old = {}
    if path.exists():
        t = pd.read_csv(path, keep_default_na=False, dtype=str)
        old = dict(zip(t.real, t.pseudonym))
    new = sorted(set(names) - set(old))
    rng = np.random.default_rng(seed)
    order = [new[i] for i in rng.permutation(len(new))]
    used = [int(v.split("_")[-1]) for v in old.values()] or [0]
    width = max(2, len(str(len(old) + len(new))))
    out = dict(old)
    for k, name in enumerate(order, start=max(used) + 1):
        out[name] = f"{prefix}_{k:0{width}d}"
    t = pd.DataFrame(sorted(out.items(), key=lambda kv: kv[1]), columns=["real", "pseudonym"])
    C.write_csv(t, path)
    return out


def source_key(npz_path: str, spk_pseudo: str) -> str:
    return f"{spk_pseudo}_{hashlib.sha1(npz_path.encode('utf-8')).hexdigest()[:10]}"


SUFFIX = re.compile(r"_([ws])(\d+)$")


def new_clip_id(old: str, key: str) -> str:
    m = SUFFIX.search(old)
    if not m:
        raise SystemExit(f"clip_id without a _w<k> / _s<k> suffix: {old}")
    return f"{key}_{m.group(1)}{int(m.group(2))}"


def replace_names(obj, mapping):
    """Recursively replace every string equal to a real name (JSON-like objects)."""
    if isinstance(obj, dict):
        return {replace_names(k, mapping): replace_names(v, mapping) for k, v in obj.items()}
    if isinstance(obj, list):
        return [replace_names(v, mapping) for v in obj]
    if isinstance(obj, str):
        return mapping.get(obj, obj)
    return obj


# ------------------------------------------------------------------- inputs ----
def load_inputs(speakers=None):
    rel = C.require(C.phase3() / "release" / "words_train.csv",
                    "scripts/phase3/make_release.py").parent
    C.require(rel / "norm_stats.json", "scripts/phase3/make_release.py (without --norm-sample 0)")
    words, sents = {}, {}
    for split in C.SPLITS:
        w = C.read_csv(rel / f"words_{split}.csv")
        p3w = C.phase3() / f"word_{split}.csv"
        head = pd.read_csv(p3w, nrows=0).columns
        cov = C.read_csv(p3w, usecols=["clip_id", "npz_path"] +
                         [c for c in COVARIATES_W if c in head])
        cov = cov.rename(columns={"npz_path": "npz_full"})
        w = w.merge(cov, on="clip_id", how="left", validate="one_to_one")
        if speakers:
            w = w[w.speaker_id.isin(speakers)]
        words[split] = w
    for split in ("val", "test"):
        s = C.read_csv(rel / f"sentences_{split}.csv")
        p3s = C.phase3() / f"sentence_{split}.csv"
        head = pd.read_csv(p3s, nrows=0).columns
        cov = C.read_csv(p3s, usecols=["clip_id", "npz_path"] +
                         [c for c in COVARIATES_S if c in head])
        cov = cov.rename(columns={"npz_path": "npz_full"})
        s = s.merge(cov, on="clip_id", how="left", validate="one_to_one")
        if speakers:
            s = s[s.speaker_id.isin(speakers)]
        sents[split] = s
    return rel, words, sents


# ---------------------------------------------------------------- metadata ----
class Mapper:
    def __init__(self, words, sents, seed):
        frames = list(words.values()) + list(sents.values())
        spk = set().union(*[set(f.speaker_id) for f in frames])
        ch = set().union(*[set(f.channel) for f in frames])
        info = C.read_json(C.phase3() / "splits.json", {}) or {}
        for lst in (info.get("speakers") or {}).values():
            spk |= set(lst)
        for lst in (info.get("channels") or {}).values():
            ch |= set(lst)
        self.spk = pseudonym_map(spk, "spk", private_dir() / "speaker_map.csv", seed)
        self.ch = pseudonym_map(ch, "ch", private_dir() / "channel_map.csv", seed + 1)
        types = channel_types()
        self.unknown_channels = sorted(c for c in ch if c not in types)
        self.ch_type = {c: types.get(c, "personal") for c in ch}
        self.ids = []

    def apply(self, df: pd.DataFrame, split: str) -> pd.DataFrame:
        df = df.copy()
        spk = df.speaker_id.map(self.spk)
        df["source_key"] = [source_key(p, s) for p, s in zip(df.npz_full, spk)]
        new = [new_clip_id(o, k) for o, k in zip(df.clip_id, df.source_key)]
        self.ids.append(pd.DataFrame({"orig_clip_id": df.clip_id, "clip_id": new,
                                      "source_key": df.source_key, "npz_path": df.npz_full,
                                      "split": split}))
        df["clip_id"] = new
        df["speaker_id"] = spk
        df["channel_type"] = df.channel.map(self.ch_type)
        df["channel_id"] = df.channel.map(self.ch)
        return df

    def all_names(self) -> dict:
        return {**self.spk, **self.ch}


def public_splits(mapper, words):
    info = C.read_json(C.phase3() / "release" / "splits.json", {}) or {}
    pub = replace_names(info, mapper.all_names())
    pub.pop("input", None)
    pub["clip_ids"] = "opaque: <speaker>_<sha1(source clip)[:10]>_{w,s}<index>"
    pub["speakers_pseudonymous"] = True
    pub["rows_released"] = {s: int(len(w)) for s, w in words.items()}
    return pub


def speaker_table(words, sents):
    w = pd.concat(words.values(), ignore_index=True)
    s = pd.concat(sents.values(), ignore_index=True) if sents else pd.DataFrame()
    w["face_height_px"] = pd.to_numeric(w.face_height_px, errors="coerce")
    t = w.groupby("speaker_id").agg(
        split=("split", "first"), channel_ids=("channel_id", lambda x: " | ".join(sorted(set(x)))),
        channel_type=("channel_type", lambda x: " | ".join(sorted(set(x)))),
        word_clips=("clip_id", "size"), source_clips=("source_key", "nunique"),
        in_vocab_surface=("in_vocab_surface", lambda x: int((x == "1").sum())),
        in_vocab_lemma=("in_vocab_lemma", lambda x: int((x == "1").sum())),
        median_face_height_px=("face_height_px", "median")).reset_index()
    if len(s):
        t["sentences"] = t.speaker_id.map(s.groupby("speaker_id").size()).fillna(0).astype(int)
    return t.sort_values(["split", "speaker_id"])


def remap_stats(rel, out, mapper):
    src = rel / "stats"
    if not src.exists():
        return []
    written = []
    for f in sorted(src.glob("*.csv")):
        df = pd.read_csv(f, dtype=str, keep_default_na=False)
        if "speaker_id" in df.columns:
            df["speaker_id"] = df.speaker_id.map(lambda x: mapper.spk.get(x, x))
        if "channel" in df.columns:
            df["channel_type"] = df.channel.map(lambda x: mapper.ch_type.get(x, ""))
            df["channel"] = df.channel.map(lambda x: mapper.ch.get(x, x))
            df = df.rename(columns={"channel": "channel_id"})
        C.write_csv(df, out / "stats" / f.name)
        written.append(f.name)
    return written


def spotting_gt(out, idmap, rep):
    """Remapped Phase 3 GT files + resolved/<tag>_<labeling>.csv via Phase 4's GT loader."""
    from lipspot.spotting import gt as G
    gdir = C.phase3() / "spotting_gt"
    m = dict(zip(idmap.orig_clip_id, idmap.clip_id))
    od = out / "spotting_gt"
    for name in ("queries.csv", "negatives.csv", "classes.csv", "test_gt_verified.csv"):
        p = gdir / name
        if not p.exists():
            continue
        df = pd.read_csv(p, dtype=str, keep_default_na=False)
        if "clip_id" in df.columns:
            df = df[df.clip_id.isin(m)]
            df["clip_id"] = df.clip_id.map(m)
        C.write_csv(df, od / name)
    sent = C.read_csv(C.phase3() / "sentence_test.csv", usecols=["clip_id", "n_frames",
                                                                 "n_words"])
    sent = sent[sent.n_words.astype(int) > 0]      # Phase 4's sentence table does the same
    n_frames = dict(zip(sent.clip_id, sent.n_frames.astype(int)))
    tags = ["auto"] + (["verified", "verified-only"] if (gdir / "test_gt_verified.csv").exists()
                       else [])
    for tag in tags:
        for lab in C.LABELINGS:
            gt = G.load(tag, "test", lab, n_frames)
            ev = set(G.evaluable_classes(lab)) & set(gt.classes)
            nw = G.negative_weights(lab, "test")
            rows = []
            for cls in sorted(ev):
                pos, neg = gt.pool(cls)
                for clip in pos:
                    for a, b, v in gt.positives[cls][clip]:
                        rows.append((cls, "pos", clip, a, b, v, ""))
                for clip in neg:
                    rows.append((cls, "neg", clip, "", "", "", round(nw.get(cls, 1.0), 6)))
                for clip, occ in gt.ignore.get(cls, {}).items():
                    for a, b in occ:
                        rows.append((cls, "ignore", clip, a, b, "", ""))
            df = pd.DataFrame(rows, columns=["class", "kind", "clip_id", "start_frame",
                                             "end_frame", "verified", "neg_weight"])
            df = df[df.clip_id.isin(m)]
            df["clip_id"] = df.clip_id.map(m)
            C.write_csv(df, od / "resolved" / f"{tag}_{lab}.csv")
            rep(f"  spotting_gt/resolved/{tag}_{lab}.csv: {len(ev)} classes, "
                f"{(df.kind == 'pos').sum():,} occurrences")
    return tags


# -------------------------------------------------------------------- crops ----
def shard_plan(idmap, clips_per_shard):
    src = (idmap.drop_duplicates("source_key")[["source_key", "npz_path", "split"]]
           .sort_values(["split", "source_key"]).reset_index(drop=True))
    plan = []
    for split, g in src.groupby("split", sort=True):
        g = g.reset_index(drop=True)
        for k in range(0, len(g), clips_per_shard):
            part = g.iloc[k:k + clips_per_shard]
            plan.append((split, f"{split}-{k // clips_per_shard:05d}", part))
    return plan


def normalise(frames: np.ndarray, mean: float, std: float) -> np.ndarray:
    return ((frames.astype(np.float32) / 255.0 - mean) / std).astype(np.float16)


def write_shard(path: Path, part, norm, need_frames):
    """Stream one tar to <path>.tmp, fsync, rename (a crash never leaves half a shard)."""
    members, index = [], []
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh, tarfile.open(fileobj=fh, mode="w") as tar:
        for r in part.itertuples(index=False):
            z = np.load(C.resolve(r.npz_path))
            fr = z["frames"]
            if fr.ndim != 3 or fr.shape[1:] != (88, 88):
                raise SystemExit(f"{r.npz_path}: frames {fr.shape}, expected (T, 88, 88)")
            if need_frames.get(r.source_key, 0) > len(fr):
                raise SystemExit(f"{r.npz_path}: rows reach frame {need_frames[r.source_key]} "
                                 f"but the clip has {len(fr)}")
            arrays = {"frames": normalise(fr, norm["mean"], norm["std"]),
                      "good": z["good"].astype(bool) if "good" in z.files
                      else np.ones(len(fr), bool),
                      "fps": np.int16(z["fps"]) if "fps" in z.files else np.int16(C.FPS)}
            if "sync_conf" in z.files:
                arrays["sync_conf"] = z["sync_conf"].astype(np.float16)
            b = io.BytesIO()
            np.savez_compressed(b, **arrays)
            data = b.getvalue()
            info = tarfile.TarInfo(f"{r.source_key}.npz")
            info.size, info.mtime = len(data), 0
            tar.addfile(info, io.BytesIO(data))
            members.append(r.source_key)
            index.append((r.source_key, len(fr)))
    with open(tmp, "rb+") as fh:
        os.fsync(fh.fileno())
    ATOMIC._replace(tmp, path)          # retried: Defender / OneDrive can hold a file
    return members, index


def crops(out, idmap, words, sents, norm, clips_per_shard, rep):
    need = pd.concat([w[["source_key", "frame_end"]] for w in words.values()] +
                     [s[["source_key", "frame_end"]] for s in sents.values()])
    need = need.assign(frame_end=need.frame_end.astype(int)).groupby("source_key").frame_end.max()
    need = need.to_dict()
    spk_of = dict(zip(idmap.source_key, idmap.source_key.str.rsplit("_", n=1).str[0]))
    rows = []
    plan = shard_plan(idmap, clips_per_shard)
    for i, (split, name, part) in enumerate(plan, 1):
        path = out / "crops" / split / f"{name}.tar"
        side = C.p5() / "release" / "shard_state" / out.name / f"{name}.json"
        want = list(part.source_key)
        st = C.read_json(side, {}) or {}
        if path.exists() and st.get("members") == want and st.get("norm") == norm:
            idx = st["index"]
        else:
            members, idx = write_shard(path, part, norm, need)
            C.write_json(side, {"members": members, "index": idx, "norm": norm,
                                "bytes": path.stat().st_size})
        rows += [(k, split, spk_of[k], f"crops/{split}/{name}.tar", f"{k}.npz", n)
                 for k, n in idx]
        if i == 1 or i % 10 == 0 or i == len(plan):
            rep(f"  crops: shard {i}/{len(plan)} ({path.stat().st_size / 1e6:.0f} MB)")
    t = pd.DataFrame(rows, columns=["source_key", "split", "speaker_id", "shard", "member",
                                    "n_frames"])
    C.write_csv(t, out / "crops_index.csv")
    return t


# ---------------------------------------------------------------------- card ----
LOAD_EXAMPLE = '''"""Read one clip of the Turkish News Lip Reading Spotting Benchmark release.

    python load_example.py            # first test word clip
"""
import io
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def load_source(source_key, index=None):
    """frames (T, 88, 88) float16, already normalised: (pixel / 255 - mean) / std."""
    index = index if index is not None else pd.read_csv(HERE / "crops_index.csv")
    row = index[index.source_key == source_key].iloc[0]
    with tarfile.open(HERE / row.shard) as tar:
        data = tar.extractfile(row.member).read()
    return np.load(io.BytesIO(data))


def load_clip(row, index=None):
    z = load_source(row.source_key, index)
    return z["frames"][int(row.frame_start):int(row.frame_end)]


if __name__ == "__main__":
    words = pd.read_csv(HERE / "words_test.csv", keep_default_na=False)
    row = words[words.in_vocab_lemma == 1].iloc[0]
    x = load_clip(row)
    print(row.clip_id, row.label_lemma, x.shape, x.dtype, float(x.mean()))
'''


def card(out, words, sents, pub, tags, crops_t, norm, mapper, version, kappa_text):
    n_spk = {s: w.speaker_id.nunique() for s, w in words.items()}
    n_ch = {s: w.channel_id.nunique() for s, w in words.items()}
    ach = pub.get("achieved", {})
    total_words = sum(len(w) for w in words.values())
    size = sum(p.stat().st_size for p in (out / "crops").rglob("*.tar")) if (out / "crops").exists() else 0
    n_frames = int(crops_t.n_frames.sum()) if crops_t is not None and len(crops_t) else 0
    split_rows = "\n".join(
        f"| {s} | {n_spk[s]} | {n_ch[s]} | {len(words[s]):,} | "
        f"{int((words[s].in_vocab_lemma == '1').sum()):,} | "
        f"{len(sents[s]) if s in sents else 0:,} |" for s in C.SPLITS)
    vocab_rows = "\n".join(
        f"| {lab} | {a.get('classes', '?')} | {a.get('train_clips_in_vocab', 0):,} | "
        f"{a.get('val_clips_in_vocab', 0):,} | {a.get('test_clips_in_vocab', 0):,} |"
        for lab, a in ach.items())
    size_cat = "1M<n<10M" if total_words >= 1_000_000 else (
        "100K<n<1M" if total_words >= 100_000 else "n<100K")
    verified = "verified" in tags
    return f"""---
pretty_name: Turkish News Lip Reading Spotting Benchmark
language:
- tr
size_categories:
- {size_cat}
tags:
- lip-reading
- visual-speech-recognition
- keyword-spotting
- turkish
---

# Turkish News Lip Reading Spotting Benchmark (v{version})

The first word-spotting lip-reading benchmark for Turkish: 88x88 grayscale mouth crops of
news presenters on Turkish YouTube news channels, labelled with Whisper large-v3 word
timings, split by speaker, with an isolated-word set (training) and a sentence set
(spotting evaluation).

> **License: not chosen yet.** This package must not be published before the project
> owner sets one and adds it here and in the `license:` field above.
> **Contact / takedown:** <to be filled in by the project owner>

## What is in it

| split | speakers | channels | word clips | in-vocab (lemma) | sentences |
|-------|---------:|---------:|-----------:|-----------------:|----------:|
{split_rows}

Splits are by speaker; no channel is shared between train and test. Validation and test
word clips whose ASR confidence is below 0.7 are excluded; train keeps them.

| labeling | classes | train clips | val clips | test clips |
|----------|--------:|------------:|----------:|-----------:|
{vocab_rows}

A class has at least {pub.get('parameters', {}).get('min_train', '?')} training examples
from at least {pub.get('parameters', {}).get('min_speakers', '?')} training speakers.
`lemma` is a context-free zeyrek lemma: a grouping key, not gold morphology.

Crops: {len(crops_t) if crops_t is not None else 0:,} source clips, {n_frames:,} frames at
25 fps, {size / 1e9:.1f} GB in `crops/`. Only mouth crops are released: no raw video, no
full-face frames, no audio.

## Pixels are normalised

Following the LRW-1000 release convention, every frame is stored normalised with the
global mean and standard deviation of the training crops:

    x = (pixel / 255 - {norm['mean']}) / {norm['std']}        (float16)

`norm_stats.json` holds the values; `pixel = (x * std + mean) * 255` undoes it.

## Loading

```python
import pandas as pd
from load_example import load_clip, load_source
words = pd.read_csv("words_test.csv", keep_default_na=False)
x = load_clip(words.iloc[0])            # (T, 88, 88) float16, 25 fps, +-15 frames context
```

A word clip is `frames[frame_start:frame_end]` of its source clip (`source_key`, found in
`crops_index.csv`). Sentence `word_spans` times are seconds from the sentence clip's first
frame. `good` marks frames where the face tracker held.

## Benchmark tasks and scoring

* **Isolated words:** Top-1 / Top-5 on `words_test.csv` (in-vocabulary rows) under the
  lemma (primary) or surface labeling.
* **Word spotting:** sentence-level AP / ROC-AUC and localisation mAP and P / R / F1 at
  IoU 0.25 / 0.5 / 0.75 on `sentences_test.csv`.

```
python benchmark_eval.py words --pred my_predictions.csv --labeling lemma
python benchmark_eval.py spotting --detections my_detections.csv --labeling lemma --gt {'verified' if verified else 'auto'}
```

Ground truth tags available: {', '.join(tags)}. `auto` comes from ASR word timings;
{'`verified` applies the hand-checked test occurrences.' if verified else 'the hand-checked test ground truth is not included yet, so spotting numbers are provisional.'}

## Labels and their noise

Labels are ASR output (Whisper large-v3), not human transcripts.
{kappa_text}

## Speakers

Speakers and channels are pseudonymous (`spk_NN`, `ch_NN`); `channel_type` says whether a
channel is a broadcaster (`outlet`) or the presenter's own channel (`personal`).
Transcripts are left as spoken, so a presenter who says their own name can still be named
in a sentence's text.

## Known limitations

* Labels are ASR output; the evaluation splits exclude low-confidence words only.
* The held-out speakers are few (see the table above) and all large-face personal
  channels: results do not describe TV-studio footage or speakers in general.
* Head pose is near-frontal only: the collection pipeline kept frontal faces.
* Speaker imbalance: the largest train speaker holds about 12% of train clips after capping.
* Domain: political talk and commentary on Turkish news channels across editorial lines.
* The vocabulary is frequency-selected (>= 300 train examples), so it leans towards short,
  frequent words.

## Versioning

v{version}. Built by `scripts/phase5/make_hf_release.py`; every file is listed in
`checksums.sha256`.
"""


def checksums(out):
    lines = []
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.name != "checksums.sha256":
            lines.append(f"{C.sha256_file(p)}  {p.relative_to(out).as_posix()}")
    C.write_text(out / "checksums.sha256", "\n".join(lines) + "\n")
    return len(lines)


# --------------------------------------------------------------------- main ----
def build(out=None, version=VERSION, speakers=None, with_crops=True,
          clips_per_shard=CLIPS_PER_SHARD, dry_run=False, rep=None) -> dict:
    rep = rep or C.Report()
    out = Path(out) if out else C.p5() / "release" / f"v{version}"
    rep(f"Phase 5 make_hf_release -> {C.show(out)}")
    seed = C.seed_from_splits()
    rel, words, sents = load_inputs(speakers)
    norm = C.read_json(rel / "norm_stats.json")
    norm = {"mean": float(norm["mean"]), "std": float(norm["std"])}
    cache = C.read_json(C.p4() / "cache" / "norm.json")
    if cache and (abs(cache["mean"] - norm["mean"]) > 1e-6 or abs(cache["std"] - norm["std"]) > 1e-6):
        rep(f"  WARNING: Phase 4 trained with cache/norm.json ({cache['mean']}/{cache['std']}), "
            f"not with release/norm_stats.json ({norm['mean']}/{norm['std']}): released "
            f"baselines would expect other input statistics (plan §4.2)")
    n_src = len(set().union(*[set(w.npz_full) for w in words.values()]))
    n_frames_est = sum(int(pd.to_numeric(w.n_frames).sum()) for w in words.values())
    rep(f"  word rows {sum(len(w) for w in words.values()):,}, sentence rows "
        f"{sum(len(s) for s in sents.values()):,}, source clips {n_src:,}; normalisation "
        f"mean {norm['mean']} std {norm['std']} (applied, float16)")
    if dry_run:
        rep(f"  dry run: crops would be ~{n_src:,} npz in "
            f"{-(-n_src // clips_per_shard)} shards; word frames (with overlap) "
            f"{n_frames_est:,} -> raw float16 >= {n_frames_est * 88 * 88 * 2 / 1e9:.1f} GB "
            f"before compression")
        return {"dry_run": True, "source_clips": n_src}
    if out.exists():
        for p in out.iterdir():           # rebuild metadata; crops/ is reused per shard
            if p.name != "crops":
                shutil.rmtree(p) if p.is_dir() else p.unlink()
    out.mkdir(parents=True, exist_ok=True)
    mapper = Mapper(words, sents, seed)
    if mapper.unknown_channels:
        rep(f"  NOTE: channels not in channel_types.csv (typed 'personal'): "
            f"{len(mapper.unknown_channels)}")
    for split in C.SPLITS:
        words[split] = mapper.apply(words[split], split)
    for split in list(sents):
        sents[split] = mapper.apply(sents[split], split)
    idmap = pd.concat(mapper.ids, ignore_index=True)
    dup = idmap.clip_id.duplicated()
    if dup.any():
        raise SystemExit(f"release clip_id collision: {idmap.clip_id[dup].iloc[0]}")
    C.write_csv_gz(idmap, private_dir() / f"id_map_{out.name}.csv.gz")    # per package
    for split, w in words.items():
        C.write_csv(w[[c for c in WORD_OUT if c in w.columns] +
                      [c for c in ("verified", "label_fix") if c in w.columns]],
                    out / f"words_{split}.csv")
    for split, s in sents.items():
        C.write_csv(s[[c for c in SENT_OUT if c in s.columns]], out / f"sentences_{split}.csv")
    for name in ("vocab_surface.csv", "vocab_lemma.csv", "surface_to_lemma.csv"):
        shutil.copy2(rel / name, out / name)
    pub = public_splits(mapper, words)
    C.write_json(out / "splits.json", pub)
    C.write_csv(speaker_table(words, sents), out / "speaker_table.csv")
    remap_stats(rel, out, mapper)
    tags = spotting_gt(out, idmap, rep)
    norm_out = dict(C.read_json(rel / "norm_stats.json"))
    norm_out.update(applied_to_crops=True, dtype="float16",
                    formula="x = (pixel / 255 - mean) / std",
                    inverse="pixel = (x * std + mean) * 255")
    C.write_json(out / "norm_stats.json", norm_out)
    shutil.copy2(C.HERE / "benchmark_eval.py", out / "benchmark_eval.py")
    C.write_text(out / "load_example.py", LOAD_EXAMPLE)
    kappa = rel / "verification_kappa.txt"
    if kappa.exists():
        shutil.copy2(kappa, out / "verification_kappa.txt")
        kappa_text = ("A hand-checked sample carries `verified` / `label_fix`; inter-annotator "
                      "agreement (Cohen's kappa) is in `verification_kappa.txt`.")
    else:
        kappa_text = "The manual verification sample is not included yet."
    crops_t = None
    if with_crops:
        crops_t = crops(out, idmap, words, sents, norm, clips_per_shard, rep)
        missing = set(idmap.source_key) - set(crops_t.source_key)
        if missing:
            raise SystemExit(f"{len(missing)} source clips without crops")
    else:
        rep("  --no-crops: metadata only")
    C.write_text(out / "README.md", card(out, words, sents, pub, tags, crops_t, norm_out,
                                         mapper, version, kappa_text))
    n = checksums(out)
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    rep(f"  {n} files, {size / 1e9:.2f} GB; private maps in {C.show(private_dir())} "
        f"(never publish)")
    return {"out": out.as_posix(), "files": n, "bytes": size, "gt_tags": tags,
            "speakers": len(mapper.spk), "unknown_channels": mapper.unknown_channels}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--version", default=VERSION)
    ap.add_argument("--speakers", nargs="*", default=None,
                    help="real speaker slugs to include (a mini package for gate P5)")
    ap.add_argument("--no-crops", action="store_true")
    ap.add_argument("--clips-per-shard", type=int, default=CLIPS_PER_SHARD)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    C.utf8_stdout()
    build(args.out, args.version, args.speakers, not args.no_crops, args.clips_per_shard,
          args.dry_run)


if __name__ == "__main__":
    main()
