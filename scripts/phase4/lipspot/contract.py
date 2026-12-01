"""The Phase 2/3 -> Phase 4 data contract (plan §1): constants, schemas, frame math.

Copied, not imported: scripts/phase2/segments.py and video_io.py pull in whisper,
zeyrek, cv2 and scenedetect, which spawned DataLoader workers must not load.
tests/test_constants_in_sync.py parses those files with `ast` and fails when a copy
here drifts from its source (constants, `frame_of`, `span_frames`, `padded_window`).

Frame math (segments.py:71-91):
  core0 = frame_of(word_start_sec) + offset
  core1 = max(core0 + 1, frame_of(word_end_sec) + offset)      (unclamped core0)
  both clamped to [0, T); the stored item is [core0 - PAD, core1 + PAD) grown only over
  good frames and clipped to the clip, so track_ok == 1 means the full pad was kept.
`frame_of` is Python's round(): banker's rounding, and Whisper's 0.02 s grid puts half
the boundaries on an exact .5 tie. Sentence word_spans are computed in a different
order (round(t*25 + offset - a)), so word and sentence frames can differ by one frame
(plan §1.1); that is documented, not "fixed".
"""
import hashlib
from typing import Optional, Tuple

import numpy as np

# ---- copied constants (asserted equal to their source by test_constants_in_sync) ----
FPS = 25                # video_io.FPS
AUDIO_RATE = 16000      # video_io.AUDIO_RATE
PAD_FRAMES = 15         # segments.PAD_FRAMES
APOSTROPHES = "'’"      # segments.APOSTROPHES

CROP = 88
FBANK_FILTERS = 26
FBANK_STACK = 4         # 100 Hz fbank rows stacked x4 -> one row per 25 fps frame
FBANK_DIM = FBANK_FILTERS * FBANK_STACK   # 104, AV-HuBERT's audio_feat_dim

LABELINGS = ("surface", "lemma")
SPLITS = ("train", "val", "test")
LENGTH_BINS = ((0, 8, "<8"), (8, 16, "8-15"), (16, 10**9, ">15"))   # core frames

# ---- schemas (Phase 2 manifests.py WORD_FIELDS / SENTENCE_FIELDS + Phase 3 columns) ----
WORD_COLUMNS = (
    "clip_id", "npz_path", "frame_start", "frame_end", "speaker_id", "channel",
    "source_clip", "n_frames", "syncnet_score", "syncnet_offset", "surface_form", "lemma",
    "word_start_sec", "word_end_sec", "manual_review", "word_sync_conf", "track_ok",
    "label_surface", "label_lemma", "split", "in_vocab_surface", "in_vocab_lemma")
SENTENCE_COLUMNS = (
    "clip_id", "npz_path", "frame_start", "frame_end", "speaker_id", "channel",
    "source_clip", "n_frames", "syncnet_offset", "n_words", "word_spans", "split")
QUERY_COLUMNS = ("class", "labeling", "split", "clip_id", "start_sec", "end_sec",
                 "start_frame", "end_frame", "surface_form")
NEGATIVE_COLUMNS = ("class", "labeling", "split", "clip_id")
CLASSES_COLUMNS = ("class", "labeling", "val_pos_sentences", "test_pos_sentences",
                   "val_neg_sentences", "test_neg_sentences", "evaluable")
# score_kappa.py:160-161; `unsure` rows are absent from the file
VERIFIED_COLUMNS = ("class", "labeling", "clip_id", "start_sec", "end_sec", "present",
                    "auto_start_sec", "auto_end_sec")
VOCAB_COLUMNS = ("class", "train_n", "val_n", "test_n", "n_speakers", "n_channels")


def frame_of(t_sec: float) -> int:
    """Frame index of a time in seconds at the canonical FPS (video_io.frame_of)."""
    return int(round(t_sec * FPS))


def span_frames(n: int, offset: int, start_sec: float, end_sec: float
                ) -> Optional[Tuple[int, int]]:
    """segments.span_frames with the Track replaced by (n frames, offset)."""
    f0 = frame_of(start_sec) + offset
    f1 = max(f0 + 1, frame_of(end_sec) + offset)
    f0, f1 = max(0, f0), min(n, f1)
    return (f0, f1) if f0 < f1 else None


def padded_window(good: np.ndarray, f0: int, f1: int) -> Tuple[int, int, bool]:
    """segments.padded_window: [f0, f1) grown by PAD_FRAMES over good frames."""
    n = len(good)
    want0, want1 = max(0, f0 - PAD_FRAMES), min(n, f1 + PAD_FRAMES)
    a = f0
    while a > want0 and good[a - 1]:
        a -= 1
    b = f1
    while b < want1 and good[b]:
        b += 1
    return a, b, (a == want0 and b == want1)


def core_span(word_start_sec, word_end_sec, offset, frame_end):
    """Core [core0, core1) of word rows from the manifest alone (vectorised).

    The upper clamp needs the clip length T, which the manifest does not carry, but
    `min(core1, frame_end)` is the same thing: when the core fits the clip, the stored
    item ends at or after it; when it does not, the item stops at T (segments.py).
    """
    ws = np.asarray(word_start_sec, np.float64)
    we = np.asarray(word_end_sec, np.float64)
    off = np.asarray(offset, np.int64)
    # Python floats + round(): the exact operations segments.py performs
    f0u = np.array([frame_of(float(t)) for t in ws.ravel()], np.int64).reshape(ws.shape) + off
    f1u = np.array([frame_of(float(t)) for t in we.ravel()], np.int64).reshape(we.shape) + off
    f1u = np.maximum(f0u + 1, f1u)
    core0 = np.maximum(f0u, 0)
    core1 = np.minimum(f1u, np.asarray(frame_end, np.int64))
    return core0, core1


def core_invariant(core0, core1, frame_start, frame_end, track_ok, n_total=None):
    """Bool per row: the stored [frame_start, frame_end) is the core +-PAD_FRAMES.

    Checked where it must hold exactly: track_ok == 1. With the clip length `n_total`
    the end is checked exactly too, else only "PAD frames, or stopped early by the clip
    end" (frame_end < core1 + PAD can then only mean the clip ended there).
    """
    core0, core1 = np.asarray(core0), np.asarray(core1)
    fs, fe = np.asarray(frame_start), np.asarray(frame_end)
    ok = (fs <= core0) & (core0 < core1) & (core1 <= fe)
    full = np.asarray(track_ok) == 1
    start_ok = fs == np.maximum(0, core0 - PAD_FRAMES)
    if n_total is None:
        end_ok = fe <= core1 + PAD_FRAMES
    else:
        end_ok = fe == np.minimum(np.asarray(n_total), core1 + PAD_FRAMES)
    return ok & (~full | (start_ok & end_ok))


def length_bin(core_len: int) -> str:
    for lo, hi, name in LENGTH_BINS:
        if lo <= core_len < hi:
            return name
    return LENGTH_BINS[-1][2]


def hashed_name(npz_path: str, n: int = 12) -> str:
    """Short, stable file name for a long npz path (Windows MAX_PATH)."""
    return hashlib.sha1(str(npz_path).encode("utf-8")).hexdigest()[:n]


def fbank_rel(npz_path: str, speaker: str) -> str:
    """cache-relative fbank file of a source clip: fbank/<speaker>/<sha1[:12]>.npy"""
    return f"fbank/{speaker}/{hashed_name(npz_path)}.npy"
