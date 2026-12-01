"""Phase 3 manifests as numpy tables (plan §1.3).

* Word rows: data/phase3/word_{train,val,test}.csv filtered to `in_vocab_<labeling> == 1`,
  read as str and then cast, held as numpy arrays -- never a list of dicts -- so a
  spawned DataLoader worker unpickles a few flat arrays, not a 1M-row structure.
  Eval splits never contain manual_review == 1 rows (Phase 3 dropped them); train keeps
  them.
* Class index = sorted(class names of vocab_<labeling>.csv), frozen in
  cache/classes_<labeling>.json with its sha256. vocab_*.csv is ordered by train_n,
  classes.csv / negatives.csv alphabetically: every join is by NAME, never by position.
* Sentence rows: data/phase3/sentence_{val,test}.csv.
"""
import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .. import contract, paths
from ..utils.atomic import read_json, sha256_text, write_json


def read_csv(path, usecols=None) -> pd.DataFrame:
    """All-string CSV, tolerant of a NUL tail / cut last row (Phase 2 power cuts)."""
    raw = Path(path).read_bytes()
    clean = raw.rstrip(b"\0")
    if clean and not clean.endswith(b"\n"):
        clean = clean[:clean.rfind(b"\n") + 1]
    df = pd.read_csv(io.BytesIO(clean), dtype=str, keep_default_na=False, na_filter=False,
                     encoding="utf-8", usecols=usecols)
    missing = [c for c in (usecols or []) if c not in df.columns]
    if missing:
        raise SystemExit(f"{paths.show(path)}: missing columns {missing}")
    return df


def require(path, made_by: str) -> Path:
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"missing {paths.show(path)} - run {made_by} first")
    return path


# ---------------------------------------------------------------- classes ----
@dataclass
class ClassIndex:
    labeling: str
    names: List[str]
    sha256: str
    index: Dict[str, int] = field(default_factory=dict)

    def __post_init__(self):
        self.index = {c: i for i, c in enumerate(self.names)}

    def __len__(self):
        return len(self.names)


def vocab_names(labeling: str) -> List[str]:
    p = require(paths.phase3() / f"vocab_{labeling}.csv", "scripts/phase3/build_splits.py")
    return sorted(read_csv(p, usecols=["class"])["class"].tolist())


def class_index(labeling: str, write_cache: bool = True) -> ClassIndex:
    names = vocab_names(labeling)
    digest = sha256_text("\n".join(names))
    ci = ClassIndex(labeling, names, digest)
    cache = paths.cache() / f"classes_{labeling}.json"
    old = read_json(cache)
    if write_cache and (not old or old.get("sha256") != digest):
        if old:
            print(f"  note: vocab_{labeling}.csv changed since {paths.show(cache)} was "
                  f"written ({old.get('sha256', '')[:12]} -> {digest[:12]}); checkpoints of "
                  f"the old class list will refuse to resume", flush=True)
        write_json(cache, {"labeling": labeling, "n_classes": len(names), "sha256": digest,
                           "classes": names})
    return ci


# ------------------------------------------------------------------ words ----
WORD_USECOLS = ["clip_id", "npz_path", "frame_start", "frame_end", "speaker_id", "channel",
                "syncnet_score", "syncnet_offset", "word_start_sec", "word_end_sec",
                "manual_review", "word_sync_conf", "track_ok", "label_surface", "label_lemma",
                "in_vocab_surface", "in_vocab_lemma", "source_clip"]


@dataclass
class WordTable:
    """One split's in-vocab word rows. Arrays only; strings in short lookup lists."""
    split: str
    labeling: str
    clip_id: np.ndarray            # object; main process only (Dataset does not carry it)
    npz_paths: List[str]           # unique npz paths
    npz_id: np.ndarray             # int32 -> npz_paths
    speakers: List[str]
    speaker: np.ndarray            # int16 -> speakers
    channels: List[str]
    channel: np.ndarray            # int16 -> channels
    frame_start: np.ndarray        # int32
    frame_end: np.ndarray
    core0: np.ndarray
    core1: np.ndarray
    offset: np.ndarray             # int16 syncnet_offset
    label: np.ndarray              # int32 class index
    word_sync_conf: np.ndarray     # float32
    syncnet_score: np.ndarray
    manual_review: np.ndarray      # int8
    track_ok: np.ndarray           # int8
    source_clips: List[str]        # per npz id: the mp4 (audio)

    def __len__(self):
        return len(self.label)

    @property
    def core_len(self) -> np.ndarray:
        return self.core1 - self.core0

    def subset(self, mask) -> "WordTable":
        idx = np.flatnonzero(mask) if np.asarray(mask).dtype == bool else np.asarray(mask)
        kw = {}
        for name, val in self.__dict__.items():
            kw[name] = val[idx] if isinstance(val, np.ndarray) else val
        return WordTable(**kw)


def _codes(values: pd.Series):
    cat = pd.Categorical(values)
    return list(cat.categories), cat.codes


def load_words(split: str, ci: ClassIndex, limit: Optional[int] = None) -> WordTable:
    p = require(paths.phase3() / f"word_{split}.csv", "scripts/phase3/build_splits.py")
    df = read_csv(p, usecols=WORD_USECOLS)
    lab = ci.labeling
    df = df[df[f"in_vocab_{lab}"] == "1"]
    labels = df[f"label_{lab}"].map(ci.index)
    unknown = labels.isna()
    if unknown.any():
        bad = sorted(set(df.loc[unknown, f"label_{lab}"]))[:5]
        raise SystemExit(f"word_{split}.csv: {int(unknown.sum())} in-vocab rows carry a "
                         f"label not in vocab_{lab}.csv (e.g. {bad}): Phase 3 outputs are "
                         f"out of sync, re-run build_splits.py")
    if limit:
        df = df.iloc[:limit]
        labels = labels.iloc[:limit]
    npz_paths, npz_id = _codes(df["npz_path"])
    first = df.drop_duplicates("npz_path").set_index("npz_path")["source_clip"]
    speakers, speaker = _codes(df["speaker_id"])
    channels, channel = _codes(df["channel"])
    fs = df["frame_start"].astype(np.int64).to_numpy()
    fe = df["frame_end"].astype(np.int64).to_numpy()
    off = df["syncnet_offset"].astype(np.int64).to_numpy()
    core0, core1 = contract.core_span(df["word_start_sec"].astype(float).to_numpy(),
                                      df["word_end_sec"].astype(float).to_numpy(), off, fe)
    num = lambda c, t: pd.to_numeric(df[c], errors="coerce").to_numpy(t)  # noqa: E731
    return WordTable(
        split=split, labeling=lab, clip_id=df["clip_id"].to_numpy(object),
        npz_paths=npz_paths, npz_id=npz_id.astype(np.int32),
        speakers=speakers, speaker=speaker.astype(np.int16),
        channels=channels, channel=channel.astype(np.int16),
        frame_start=fs.astype(np.int32), frame_end=fe.astype(np.int32),
        core0=core0.astype(np.int32), core1=core1.astype(np.int32),
        offset=off.astype(np.int16), label=labels.to_numpy(np.int32),
        word_sync_conf=num("word_sync_conf", np.float32),
        syncnet_score=num("syncnet_score", np.float32),
        manual_review=(df["manual_review"] == "1").to_numpy(np.int8),
        track_ok=(df["track_ok"] == "1").to_numpy(np.int8),
        source_clips=[first[p] for p in npz_paths])


# -------------------------------------------------------------- sentences ----
SENT_USECOLS = ["clip_id", "npz_path", "frame_start", "frame_end", "speaker_id", "channel",
                "source_clip", "n_frames", "syncnet_offset", "n_words", "word_spans"]


@dataclass
class SentenceTable:
    split: str
    clip_id: np.ndarray            # object
    npz_paths: List[str]
    npz_id: np.ndarray
    speakers: List[str]
    speaker: np.ndarray
    frame_start: np.ndarray
    frame_end: np.ndarray
    offset: np.ndarray
    source_clips: List[str]
    word_spans: np.ndarray         # object (JSON strings); GT/diagnostics only

    def __len__(self):
        return len(self.clip_id)

    @property
    def n_frames(self) -> np.ndarray:
        return self.frame_end - self.frame_start

    def row_of(self) -> Dict[str, int]:
        return {c: i for i, c in enumerate(self.clip_id)}


def load_sentences(split: str, limit: Optional[int] = None) -> SentenceTable:
    p = require(paths.phase3() / f"sentence_{split}.csv",
                "scripts/phase3/build_spotting_set.py")
    df = read_csv(p, usecols=SENT_USECOLS)
    df = df[df["n_words"].astype(int) > 0]
    if limit:
        df = df.iloc[:limit]
    npz_paths, npz_id = _codes(df["npz_path"])
    first = df.drop_duplicates("npz_path").set_index("npz_path")["source_clip"]
    speakers, speaker = _codes(df["speaker_id"])
    return SentenceTable(
        split=split, clip_id=df["clip_id"].to_numpy(object), npz_paths=npz_paths,
        npz_id=npz_id.astype(np.int32), speakers=speakers, speaker=speaker.astype(np.int16),
        frame_start=df["frame_start"].astype(np.int32).to_numpy(),
        frame_end=df["frame_end"].astype(np.int32).to_numpy(),
        offset=df["syncnet_offset"].astype(np.int16).to_numpy(),
        source_clips=[first[p] for p in npz_paths],
        word_spans=df["word_spans"].to_numpy(object))


def manifest_inputs() -> List[Path]:
    """The Phase 3 files a run depends on (their hashes key done.json)."""
    p3 = paths.phase3()
    return [p3 / f"word_{s}.csv" for s in contract.SPLITS] + [
        p3 / "vocab_surface.csv", p3 / "vocab_lemma.csv", p3 / "splits.json"]


def splits_info() -> dict:
    return json.loads(require(paths.phase3() / "splits.json",
                              "scripts/phase3/build_splits.py").read_text("utf-8"))
