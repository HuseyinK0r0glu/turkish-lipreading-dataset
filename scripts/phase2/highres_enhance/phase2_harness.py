"""Run the real Phase 2 code (scripts/phase2/source_clip.process) on the pilot's clips.

Runs in the repo's uv environment. No Phase 2 file is edited; three things are
changed at run time, in this process (and its workers) only:

1. `video_io.ANALYSIS_MAX_HEIGHT` -- Phase 2 decodes at most 1080 lines. For an SR arm
   it is raised to the canvas height, otherwise the SR pixels would be scaled away
   before the mouth crop is cut. The baseline arm keeps 1080, exactly as production.
2. `source_clip.track_clip` is wrapped (calls the original) to keep the per-frame
   track and SyncNet result of EVERY clip -- Phase 2 itself saves crops only for clips
   that pass -- so tracking, flicker and crops can be compared for failed clips too.
   They go to <arm>/diag/<stem>.npz.
3. `manifests.PROJECT` is pointed at the out-root while `manifests.write_result`
   runs, so npz paths in the manifests are relative to the out-root (Phase 2's
   `rel()` refuses paths outside the repo). The CSV schemas are Phase 2's own.

Phase 2's weights (face_landmarker.task, syncnet_v2.model) are taken from <repo>/models
when present (the Windows machine) or from <weights-dir>/phase2; Phase 2 is never
allowed to download them itself (that would write outside the out-root).
"""
from __future__ import annotations

import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from .common import (Layout, append_csv, atomic_output, bootstrap_paths, ensure_dir, guard,
                     posix_rel, read_csv, stem_of)
from .weights import phase2_weight

bootstrap_paths()

ERROR_FIELDS = ["time", "arm", "source_clip", "error"]
_CAPTURE: Dict[str, object] = {}
_INSTALLED = False


@dataclass
class ArmJob:
    arm: str                 # "baseline" or a model name
    source_clip: str         # original clip_file (the join key with production manifests)
    clip_path: str           # what Phase 2 decodes (local copy or SR canvas)
    transcript_path: str     # the ORIGINAL transcript (local copy), same for every arm
    npz_path: str            # Phase 2's crop stack
    diag_path: str
    device: str
    max_height: int          # decode cap for this arm
    weights_dir: str


def install_overrides(weights_dir: Path) -> None:
    """Patch Phase 2 module globals in THIS process (idempotent)."""
    global _INSTALLED
    import landmarks
    import source_clip
    import syncnet
    lm, sn = phase2_weight(weights_dir, "face_landmarker.task"), phase2_weight(weights_dir, "syncnet_v2.model")
    missing = [n for n, p in (("face_landmarker.task", lm), ("syncnet_v2.model", sn)) if p is None]
    if missing:
        raise FileNotFoundError(
            f"Phase 2 weights {missing} not found in <repo>/models or {Path(weights_dir) / 'phase2'}; run "
            f"test/download_weights.py --include phase2")
    landmarks.MODEL_PATH = lm
    syncnet.MODEL_PATH = sn
    if _INSTALLED:
        return
    original = source_clip.track_clip

    def capturing_track_clip(clip, device):
        roi, scorer = original(clip, device)
        _CAPTURE["roi"] = roi
        finish = scorer.finish

        def capturing_finish(audio):
            res = finish(audio)
            _CAPTURE["sync"] = res
            return res

        scorer.finish = capturing_finish
        return roi, scorer

    source_clip.track_clip = capturing_track_clip
    _INSTALLED = True


def thresholds():
    import run_phase2
    import segments
    return segments.Thresholds(word_sync_min=run_phase2.WORD_SYNC_MIN,
                               lip_motion_min=run_phase2.LIP_MOTION_MIN,
                               sent_offscreen_max_frac=run_phase2.SENT_OFFSCREEN_MAX_FRAC)


def run_job(job: ArmJob) -> dict:
    """Worker entry point (top level, so it pickles under Windows' spawn)."""
    import video_io
    import source_clip
    import run_phase2
    install_overrides(Path(job.weights_dir))
    video_io.ANALYSIS_MAX_HEIGHT = job.max_height
    _CAPTURE.clear()
    pjob = source_clip.Job(stem=stem_of(job.source_clip), clip_path=job.clip_path,
                           transcript_path=job.transcript_path, npz_path=job.npz_path,
                           device=job.device, sync_min=run_phase2.SYNC_MIN, thresholds=thresholds())
    result = source_clip.process(pjob)
    diag = None
    roi = _CAPTURE.get("roi")
    if roi is not None:
        sync = _CAPTURE.get("sync")
        w, h, scale = video_io.decode_size(Path(job.clip_path))
        diag = {"crops": roi.crops, "status": roi.status, "good": roi.good,
                "aperture": roi.aperture, "yaw": roi.yaw, "pitch": roi.pitch,
                "mouth_width_px": roi.mouth_width_px,
                "frame_conf": (sync.frame_conf if sync is not None else np.zeros(0, np.float32)),
                "sync_offset": np.int16(sync.offset if sync is not None else 0),
                "sync_conf": np.float32(sync.conf if sync is not None else np.nan),
                "decode_wh": np.array([w, h], np.int32), "decode_scale": np.float32(scale)}
    return {"result": result, "diag": diag}


def save_diag(path: Path, diag: dict) -> None:
    with atomic_output(path) as tmp:
        np.savez_compressed(tmp, **diag)


def write_outputs(layout: Layout, arm_dir: Path, clip_row: dict, job: ArmJob, out: dict) -> None:
    """Phase 2's own writer, with npz paths made relative to the out-root."""
    import manifests
    guard().check(arm_dir)
    if out["diag"] is not None:
        diag_path = Path(job.diag_path)
        if not diag_path.exists():
            save_diag(diag_path, out["diag"])
    saved = manifests.PROJECT
    manifests.PROJECT = layout.out_root
    try:
        manifests.write_result(arm_dir, clip_row, Path(job.npz_path), out["result"])
    finally:
        manifests.PROJECT = saved


def prepare_arm_dir(arm_dir: Path) -> int:
    """Create the arm folder and clear rows of a clip that crashed mid-write (Phase 2's resume)."""
    import manifests
    ensure_dir(arm_dir)
    return manifests.drop_unfinished(arm_dir)


def done_clips(arm_dir: Path) -> set:
    import manifests
    return manifests.done_clips(arm_dir)


def log_error(arm_dir: Path, arm: str, source_clip: str, exc: BaseException) -> None:
    append_csv(arm_dir / "_errors.csv", ERROR_FIELDS, [{
        "time": time.strftime("%Y-%m-%d %H:%M:%S"), "arm": arm, "source_clip": source_clip,
        "error": "".join(traceback.format_exception_only(type(exc), exc)).strip()[:2000]}])
