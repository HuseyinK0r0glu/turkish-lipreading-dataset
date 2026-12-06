"""Static face region (ROI) per clip, found with the same YuNet model and score/size
floors as Phase 1 (`presenter_filter`), but without importing it (that module pulls
in dlib/scenedetect, which the SR environment does not have).

SR runs only on this region: full-frame 4x SR of 1080p is unaffordable for the
diffusion models and at 190 h scale, and the mouth crop only ever sees the face.
The region is the union of the presenter's face boxes over the clip, grown by
`EXPAND` face sides on each side -- enough for Phase 2's MediaPipe crop (2 face
sides around the face) and SyncNet's face crop (~1.4 sides, lower face). It is
static, so video SR models see a temporally consistent crop.
"""
from __future__ import annotations

import statistics
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from .common import YUNET_MODEL
from .video import VideoInfo, iter_frames

# Copied from scripts/presenter_filter.py (Phase 1); test_phase2_harness checks they match.
DETECT_WIDTH = 960
YUNET_MIN_SCORE = 0.5
FACE_SCORE_MIN = 0.80
MIN_FACE_FRACTION = 0.045

EXPAND = 0.6        # face sides added on each side of the union box
SAMPLE_EVERY = 5    # frames between YuNet samples (native rate)
ALIGN = 8           # ROI sides are multiples of this
MIN_SIDE = 64       # BasicVSR++'s flow network needs >= 64 px


class NoFaceError(RuntimeError):
    pass


_detector = None


def _yunet():
    global _detector
    if _detector is None:
        if not YUNET_MODEL.exists():
            raise FileNotFoundError(f"YuNet model missing: {YUNET_MODEL} (it is committed in the repo)")
        _detector = cv2.FaceDetectorYN.create(str(YUNET_MODEL), "", (320, 320), YUNET_MIN_SCORE, 0.3, 5000)
    return _detector


def detect_faces(frame_rgb: np.ndarray) -> List[tuple]:
    """(score, x, y, w, h) in frame pixels, largest first -- Phase 1's detect_faces."""
    fh, fw = frame_rgb.shape[:2]
    bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    s = min(1.0, DETECT_WIDTH / fw)
    small = cv2.resize(bgr, (int(fw * s), int(fh * s))) if s < 1.0 else bgr
    det = _yunet()
    det.setInputSize((small.shape[1], small.shape[0]))
    _, raw = det.detect(small)
    faces = [] if raw is None else [
        (float(r[14]), float(r[0]) / s, float(r[1]) / s, float(r[2]) / s, float(r[3]) / s) for r in raw]
    faces.sort(key=lambda f: f[4], reverse=True)
    return faces


def is_on_set(face, frame_h: int) -> bool:
    return face[0] >= FACE_SCORE_MIN and face[4] >= MIN_FACE_FRACTION * frame_h


def _align_span(lo: float, hi: float, limit: int, align: int, min_side: int) -> tuple:
    """Integer [a, a+n) covering [lo, hi), n a multiple of `align`, clamped to [0, limit)."""
    a, b = int(np.floor(lo)), int(np.ceil(hi))
    n = max(b - a, min_side)
    n = int(np.ceil(n / align) * align)
    n = min(n, limit - limit % align if limit >= align else limit)
    centre = (lo + hi) / 2
    a = int(round(centre - n / 2))
    a = max(0, min(a, limit - n))
    return a, n


def compute_roi(boxes: List[tuple], frame_w: int, frame_h: int, expand: float = EXPAND) -> dict:
    """ROI dict from per-sample face boxes (x, y, w, h)."""
    if not boxes:
        raise NoFaceError("no presenter face found in the sampled frames")
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[0] + b[2] for b in boxes)
    y1 = max(b[1] + b[3] for b in boxes)
    side = statistics.median(max(b[2], b[3]) for b in boxes)
    pad = expand * side
    x, w = _align_span(x0 - pad, x1 + pad, frame_w, ALIGN, MIN_SIDE)
    y, h = _align_span(y0 - pad, y1 + pad, frame_h, ALIGN, MIN_SIDE)
    return {"x": x, "y": y, "w": w, "h": h, "median_face_px": round(float(side), 1),
            "union": [round(v, 1) for v in (x0, y0, x1, y1)], "frame_w": frame_w, "frame_h": frame_h}


def detect_roi(path: Path, info: VideoInfo, sample_every: int = SAMPLE_EVERY,
               max_frames: Optional[int] = None) -> dict:
    boxes, n_samples = [], 0
    for k, frame in enumerate(iter_frames(path, info.width, info.height)):
        if max_frames is not None and k >= max_frames:
            break
        if k % sample_every:
            continue
        n_samples += 1
        on_set = [f for f in detect_faces(frame) if is_on_set(f, info.height)]
        if on_set:
            boxes.append(max(on_set, key=lambda f: f[3] * f[4])[1:])
    roi = compute_roi(boxes, info.width, info.height)
    roi.update(n_samples=n_samples, n_detections=len(boxes))
    if len(boxes) < max(1, n_samples // 4):
        roi["warning"] = f"face found in only {len(boxes)}/{n_samples} samples"
    return roi
