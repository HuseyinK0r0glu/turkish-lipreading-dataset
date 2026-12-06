"""PSNR gate: a model counts as "working" only if it beats bicubic on a known answer.

A short sequence of sharp face crops (from the high tier, largest face) is shrunk by
the model's scale s, upscaled back by the model and by bicubic, and both are compared
with the original on the luma channel (BT.601), ignoring an s-pixel border.
Pass = PSNR(model) > PSNR(bicubic). For x4 models this is exactly "4x-downscaled frame,
PSNR above bicubic"; a x2 model is checked at x2.

The downscale that decides pass/fail is antialiased bicubic (torch, MATLAB-imresize
style) -- the standard "BI" degradation SR models are trained and benchmarked on, so a
correctly installed PSNR-trained model must win there. The same test with area
downscaling is recorded too, for information: it shows how much a model depends on the
exact degradation (real YouTube low-res faces are not BI-degraded). GAN/diffusion
restorers (Real-ESRGAN, SeedVR2, FlashVSR) optimise perceptual quality, not PSNR, and
may lose to bicubic here while working as designed; the gate reports that, it does not
hide it.

The same code path (backend.upscale_stream) is used as in the real run, so the GPU
models are checked the same way once they run on the Windows machine.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from .sr_models import Backend

# Bump when the gate's procedure changes: cached results of another version are not reused.
# v1: area downscale only. v2: antialiased bicubic decides, area recorded.
GATE_VERSION = 2


def luma(rgb: np.ndarray) -> np.ndarray:
    r, g, b = [rgb[..., i].astype(np.float64) for i in range(3)]
    return 16.0 + (65.481 * r + 128.553 * g + 24.966 * b) / 255.0


def psnr_y(a: np.ndarray, b: np.ndarray, border: int) -> float:
    ya, yb = luma(a), luma(b)
    if border:
        ya, yb = ya[border:-border, border:-border], yb[border:-border, border:-border]
    mse = float(np.mean((ya - yb) ** 2))
    return float("inf") if mse == 0 else 10.0 * np.log10(255.0 ** 2 / mse)


def make_sequence(frames: List[np.ndarray], face_box: Optional[tuple], side: int = 256) -> List[np.ndarray]:
    """Square crops of `side` px around the face (or the frame centre), same box for all frames."""
    h, w = frames[0].shape[:2]
    if face_box is not None:
        x, y, bw, bh = face_box
        cx, cy = x + bw / 2, y + bh / 2
        side = int(min(max(side, 1.6 * max(bw, bh)), h, w))
    else:
        cx, cy = w / 2, h / 2
        side = min(side, h, w)
    side -= side % 16
    x0 = int(max(0, min(w - side, round(cx - side / 2))))
    y0 = int(max(0, min(h - side, round(cy - side / 2))))
    return [f[y0:y0 + side, x0:x0 + side].copy() for f in frames]


def synthetic_sequence(n: int = 13, side: int = 256, seed: int = 0) -> List[np.ndarray]:
    """Fallback when no real face clip is available: smooth shapes + text, slowly moving."""
    rng = np.random.default_rng(seed)
    base = np.zeros((side * 2, side * 2, 3), np.uint8)
    for _ in range(40):
        c = tuple(int(v) for v in rng.integers(0, 255, 3))
        cv2.circle(base, tuple(int(v) for v in rng.integers(0, side * 2, 2)), int(rng.integers(8, 60)), c, -1)
    for i in range(6):
        cv2.putText(base, "LIP READING TR", (10, 60 + i * 70), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                    (255, 255, 255), 2, cv2.LINE_AA)
    base = cv2.GaussianBlur(base, (3, 3), 0)
    return [base[k:k + side, k:k + side].copy() for k in range(n)]


def downscale_bicubic_aa(frame: np.ndarray, s: int) -> np.ndarray:
    """Antialiased bicubic downscale by s (MATLAB imresize style), uint8 RGB in/out."""
    import torch
    import torch.nn.functional as F
    t = torch.from_numpy(np.ascontiguousarray(frame)).permute(2, 0, 1)[None].float() / 255.0
    y = F.interpolate(t, scale_factor=1.0 / s, mode="bicubic", antialias=True, align_corners=False)
    return (y.clamp(0, 1)[0].permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)


def _psnr_pair(backend: Backend, hr: List[np.ndarray], lr: List[np.ndarray], workdir: Path, s: int):
    sr = list(backend.upscale_stream(iter(lr), len(lr), workdir))
    if len(sr) != len(lr):
        raise RuntimeError(f"sanity: {backend.name} returned {len(sr)} frames for {len(lr)}")
    h, w = hr[0].shape[:2]
    bic = [cv2.resize(f, (w, h), interpolation=cv2.INTER_CUBIC) for f in lr]
    p_sr = float(np.mean([psnr_y(a, b, s) for a, b in zip(sr, hr)]))
    p_bic = float(np.mean([psnr_y(a, b, s) for a, b in zip(bic, hr)]))
    return p_sr, p_bic, sr, bic


def run_sanity(backend: Backend, hr: List[np.ndarray], workdir: Path) -> dict:
    s = backend.native_scale
    side_h, side_w = hr[0].shape[:2]
    side_h, side_w = side_h - side_h % s, side_w - side_w % s
    hr = [f[:side_h, :side_w] for f in hr]
    lr_bi = [downscale_bicubic_aa(f, s) for f in hr]
    p_sr, p_bic, sr, bic = _psnr_pair(backend, hr, lr_bi, workdir, s)
    lr_area = [cv2.resize(f, (side_w // s, side_h // s), interpolation=cv2.INTER_AREA) for f in hr]
    a_sr, a_bic, _, _ = _psnr_pair(backend, hr, lr_area, workdir, s)
    res = {"model": backend.name, "gate_version": GATE_VERSION, "scale": s, "n_frames": len(hr),
           "hr_size": [side_w, side_h], "degradation": "antialiased bicubic (BI)",
           "psnr_model": round(p_sr, 3), "psnr_bicubic": round(p_bic, 3),
           "area_psnr_model": round(a_sr, 3), "area_psnr_bicubic": round(a_bic, 3)}
    res["delta_db"] = round(res["psnr_model"] - res["psnr_bicubic"], 3)
    res["area_delta_db"] = round(res["area_psnr_model"] - res["area_psnr_bicubic"], 3)
    res["passed"] = bool(res["psnr_model"] > res["psnr_bicubic"])
    mid = len(hr) // 2
    res["_preview"] = np.concatenate([hr[mid], bic[mid], sr[mid]], axis=1)
    return res
