"""Audio features for the AV models (plan §1.3): cached, never decoded on the fly.

Per source clip: mono 16 kHz int16 (as video_io.read_audio) -> python_speech_features
logfbank (26 filters, 25 ms window, 10 ms step) -> stacked x4 (AV-HuBERT's `stacker`:
zero-pad to a multiple of 4, reshape) -> (T_a, 104) float16, one row per 40 ms of
AUDIO time, i.e. per 25 fps frame of the audio timeline.

The mouth lags the audio by `syncnet_offset` frames (segments.py, CLAUDE.md invariant
12), so the audio for video frames [a, b) is fbank rows [a - offset, b - offset);
rows outside [0, T_a) are edge-padded.

Files: cache/fbank/<speaker>/<sha1(npz_path)[:12]>.npy (short names: Windows MAX_PATH);
cache/clip_index.csv: npz_path, speaker, T_frames, fbank_file, T_audio, has_audio.
"""
import shutil
import subprocess

import numpy as np

from .. import contract as K


def ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg     # a project dependency; the bundled binary as a fallback
    return imageio_ffmpeg.get_ffmpeg_exe()


def decode_audio(path, exe=None) -> np.ndarray:
    """Mono 16 kHz int16 samples (empty if the file has no audio)."""
    cmd = [exe or ffmpeg_exe(), "-v", "error", "-nostdin", "-i", str(path), "-vn", "-ac", "1",
           "-ar", str(K.AUDIO_RATE), "-f", "s16le", "-acodec", "pcm_s16le", "-"]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    return np.frombuffer(res.stdout, np.int16)


def stack(feats: np.ndarray, order: int = K.FBANK_STACK) -> np.ndarray:
    """AV-HuBERT `stacker`: (n, d) -> (ceil(n/order), d*order), zero-padded."""
    n, d = feats.shape
    if n % order:
        feats = np.concatenate([feats, np.zeros((order - n % order, d), feats.dtype)])
    return feats.reshape(-1, order * d)


def fbank_from_wave(wave: np.ndarray) -> np.ndarray:
    from python_speech_features import logfbank
    if len(wave) < K.AUDIO_RATE // 40:          # < 25 ms: no frame
        return np.zeros((0, K.FBANK_DIM), np.float16)
    f = logfbank(wave, samplerate=K.AUDIO_RATE, winlen=0.025, winstep=0.01,
                 nfilt=K.FBANK_FILTERS).astype(np.float32)
    return stack(f).astype(np.float16)


def take_rows(fb: np.ndarray, a: int, b: int, offset: int) -> np.ndarray:
    """fbank rows for video frames [a, b): audio rows [a-offset, b-offset), edge-padded."""
    n = b - a
    if len(fb) == 0:
        return np.zeros((n, K.FBANK_DIM), np.float16)
    idx = np.clip(np.arange(a - offset, b - offset), 0, len(fb) - 1)
    return fb[idx]


class FbankStore:
    """Picklable view of the fbank cache for Dataset workers."""

    def __init__(self, cache_dir, index: dict):
        self.cache_dir = str(cache_dir)
        self.index = index          # npz_path -> fbank file relative to cache_dir ("" = none)

    def has(self, npz_path) -> bool:
        return bool(self.index.get(npz_path))

    def load(self, npz_path) -> np.ndarray:
        rel = self.index.get(npz_path)
        if not rel:
            return np.zeros((0, K.FBANK_DIM), np.float16)
        from pathlib import Path
        return np.load(Path(self.cache_dir).joinpath(*rel.split("/")))

    def window(self, npz_path, a, b, offset) -> np.ndarray:
        return take_rows(self.load(npz_path), a, b, offset)

    @classmethod
    def from_cache(cls, cache_dir):
        import pandas as pd
        from pathlib import Path
        p = Path(cache_dir) / "clip_index.csv"
        if not p.exists():
            raise SystemExit(f"{p.as_posix()} missing: run the prep stage "
                             f"(tools/extract_fbank.py) before an AV model")
        df = pd.read_csv(p, dtype=str, keep_default_na=False)
        idx = {r.npz_path: (r.fbank_file if r.has_audio == "1" else "")
               for r in df.itertuples(index=False)}
        return cls(cache_dir, idx)


def extract_one(job):
    """Worker task of tools/extract_fbank.py: one source clip -> one .npy (atomic).

    job = (cache_dir, npz_path, speaker, source_abs, npz_abs) -> index row dict.
    """
    from pathlib import Path

    from ..utils.atomic import save_npy
    from .crops import npz_length
    cache_dir, npz_path, speaker, source_abs, npz_abs = job
    rel = K.fbank_rel(npz_path, speaker)
    out = Path(cache_dir).joinpath(*rel.split("/"))
    row = {"npz_path": npz_path, "speaker": speaker, "T_frames": "", "fbank_file": rel,
           "T_audio": 0, "has_audio": 0, "error": ""}
    try:
        row["T_frames"] = npz_length(npz_abs) if Path(npz_abs).exists() else ""
    except Exception as e:   # noqa: BLE001 - reported per clip
        row["error"] = f"npz: {type(e).__name__}"
    if out.exists():
        try:   # header + size check, no memmap (a live memmap locks the file on Windows)
            with open(out, "rb") as f:
                version = np.lib.format.read_magic(f)
                shape, _, dtype = (np.lib.format.read_array_header_1_0(f) if version == (1, 0)
                                   else np.lib.format.read_array_header_2_0(f))
                complete = out.stat().st_size - f.tell() == int(np.prod(shape)) * dtype.itemsize
            if not complete:
                raise ValueError("truncated")
            row["T_audio"] = int(shape[0])
            row["has_audio"] = int(row["T_audio"] > 0)
            return row
        except (ValueError, OSError):
            out.unlink()                       # truncated by a crash: redo
    if not Path(source_abs).exists():
        row["error"] = row["error"] or "no mp4"
        return row
    try:
        fb = fbank_from_wave(decode_audio(source_abs))
    except Exception as e:   # noqa: BLE001
        row["error"] = f"decode: {type(e).__name__}: {e}"[:200]
        return row
    save_npy(out, fb)
    row["T_audio"], row["has_audio"] = int(len(fb)), int(len(fb) > 0)
    return row
