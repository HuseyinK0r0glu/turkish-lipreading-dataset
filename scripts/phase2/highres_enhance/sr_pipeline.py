"""One clip through one SR model -> a Phase-2-ready video.

What Phase 2 sees (the "canvas"): the whole original frame upscaled by
`phase2_scale` (default 2) with bicubic, with the SR'd face region pasted in (its
edges feathered over a few pixels). Frame count, frame rate and timestamps are the
original's and the audio is the original's packets copied bit for bit; this is
verified (video.check_conservation) before the file gets its final name.

Why x2 for Phase 2: the 88x88 mouth crop spans ~1.8 mouth widths. In the low and mid
tiers that is 40-90 source pixels, so at x2 the crop is cut from 80-180 SR pixels
and loses nothing the model added; a x4 canvas would only quadruple decode cost.
Models with a native x4 output are reduced to x2 with area resampling; the native
output of the face region is saved separately for inspection.

The bicubic control arm is the plain full-frame bicubic canvas (no paste).
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np

from .common import VramMonitor, atomic_output, ensure_dir
from .sr_models import Backend
from .video import VideoEncoder, check_conservation, iter_frames, probe

FEATHER = 8  # px at source scale


def feather_mask(h: int, w: int, f: int, touches: tuple) -> np.ndarray:
    """(h, w, 1) float32 weights: 1 inside, linear ramp over f px on edges not on the frame border."""
    my, mx = np.ones(h, np.float32), np.ones(w, np.float32)
    f = max(1, min(f, h // 4, w // 4))
    ramp = (np.arange(f, dtype=np.float32) + 0.5) / f
    top, bottom, left, right = touches
    if not top:
        my[:f] = np.minimum(my[:f], ramp)
    if not bottom:
        my[-f:] = np.minimum(my[-f:], ramp[::-1])
    if not left:
        mx[:f] = np.minimum(mx[:f], ramp)
    if not right:
        mx[-f:] = np.minimum(mx[-f:], ramp[::-1])
    return (my[:, None] * mx[None, :])[..., None]


class _Timed:
    """Iterator wrapper that adds the time spent producing each item to `.seconds`."""

    def __init__(self, it: Iterator):
        self._it = iter(it)
        self.seconds = 0.0

    def __iter__(self):
        return self

    def __next__(self):
        t0 = time.perf_counter()
        try:
            return next(self._it)
        finally:
            self.seconds += time.perf_counter() - t0


def process_clip(src: Path, out_mp4: Path, backend: Backend, roi: Optional[dict], device: str,
                 workdir: Path, phase2_scale: int = 2, native_out: Optional[Path] = None,
                 crf: int = 12, preset: str = "fast") -> dict:
    t_start = time.perf_counter()
    info = probe(src)
    W, H, n, ps = info.width, info.height, info.n_frames, phase2_scale
    if n <= 0:
        raise RuntimeError(f"{src}: no frames")
    is_control = backend.kind == "control"
    if roi is None and not is_control:
        raise ValueError("an SR model needs a face region (roi)")
    x, y, w, h = (roi["x"], roi["y"], roi["w"], roi["h"]) if roi else (0, 0, W, H)
    s = backend.native_scale
    mask = None
    if not is_control:
        mask = feather_mask(h * ps, w * ps, FEATHER * ps,
                            (y == 0, y + h >= H, x == 0, x + w >= W))
    ensure_dir(workdir)
    native_ctx = atomic_output(native_out) if (native_out is not None and not is_control) else None
    native_tmp = native_ctx.__enter__() if native_ctx else None
    native_enc = None
    sr_iter = None
    try:
        with VramMonitor(device) as vram, atomic_output(out_mp4) as tmp:
            if native_tmp is not None:
                native_enc = VideoEncoder(native_tmp, w * s, h * s, info.fps_str, crf=crf, preset=preset)
            with VideoEncoder(tmp, W * ps, H * ps, info.fps_str, audio_src=src, crf=crf, preset=preset,
                              video_start=info.v_start) as enc:
                full = iter_frames(src, W, H)
                if is_control:
                    for f in full:
                        enc.write(cv2.resize(f, (W * ps, H * ps), interpolation=cv2.INTER_CUBIC))
                else:
                    sr_iter = _Timed(backend.upscale_stream(iter_frames(src, W, H, crop=(x, y, w, h)),
                                                            n, workdir))
                    for k, (sr, f) in enumerate(zip(sr_iter, full, strict=True)):
                        if sr.shape != (h * s, w * s, 3):
                            raise RuntimeError(f"frame {k}: SR output {sr.shape} != {(h * s, w * s, 3)}")
                        if native_enc is not None:
                            native_enc.write(sr)
                        sr2 = sr if s == ps else cv2.resize(
                            sr, (w * ps, h * ps), interpolation=cv2.INTER_AREA if s > ps else cv2.INTER_CUBIC)
                        big = cv2.resize(f, (W * ps, H * ps), interpolation=cv2.INTER_CUBIC)
                        region = big[y * ps:(y + h) * ps, x * ps:(x + w) * ps].astype(np.float32)
                        big[y * ps:(y + h) * ps, x * ps:(x + w) * ps] = np.clip(
                            mask * sr2.astype(np.float32) + (1.0 - mask) * region + 0.5, 0, 255).astype(np.uint8)
                        enc.write(big)
                written = enc.n
            if native_enc is not None:
                native_enc.close()
                native_enc = None
            if written != n:
                raise RuntimeError(f"wrote {written} frames, source has {n}")
            t_encoded = time.perf_counter()
            check = check_conservation(src, tmp, ps)
        if native_ctx is not None:
            native_ctx.__exit__(None, None, None)
            native_ctx = None
    except BaseException as exc:
        if native_enc is not None:
            native_enc.abort()
        if native_ctx is not None:
            native_ctx.__exit__(type(exc), exc, exc.__traceback__)
        raise
    t_end = time.perf_counter()
    sr_sec = sr_iter.seconds if sr_iter is not None else 0.0
    total = t_end - t_start
    return {
        "n_frames": n, "fps": info.fps_str, "duration_sec": round(info.duration, 3),
        "src_size": [W, H], "roi": [x, y, w, h], "native_scale": s, "phase2_scale": ps,
        "sr_seconds": round(sr_sec, 2), "check_seconds": round(t_end - t_encoded, 2),
        "total_seconds": round(total, 2),
        "sec_per_frame_sr": round(sr_sec / n, 4), "sec_per_frame_total": round(total / n, 4),
        "realtime_factor_total": round(info.duration / total, 4) if total else None,
        "peak_vram_torch_mb": vram.torch_peak_mb, "peak_vram_smi_mb": vram.smi_peak_mb,
        "conservation": check,
    }
