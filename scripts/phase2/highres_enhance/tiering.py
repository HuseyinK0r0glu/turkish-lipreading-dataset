"""Reading the manifest and deriving the face-height tier thresholds (steps 01 and 02)."""
from __future__ import annotations

import csv
import hashlib
import io
import statistics
from pathlib import Path

from . import common as C

CROP_PX = 88
MOUTH_MARGIN = 0.4           # scripts/phase2/mouth_roi.py (checked by test_phase2_harness)
README_ANCHOR_FACE_PX = 260  # CLAUDE.md: "the 88x88 lip crop wants a face around 260 px"


def load_manifest(data_dir: Path, log):
    """reporter_clips.csv rows (+ `_fh` face height or None, `_dur` seconds) and its sha256."""
    path = Path(data_dir) / "reporter_clips.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found (check --data-dir)")
    raw = C.with_retries(lambda: path.read_bytes(), f"read {path}", logger=log)
    sha = hashlib.sha256(raw).hexdigest()
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8")))
    C.check_columns(reader.fieldnames or [], path)
    rows = list(reader)
    for r in rows:
        fh = C.parse_float(r["face_height_px"])
        r["_fh"] = fh if fh and fh > 0 else None
        r["_dur"] = C.parse_float(r["duration_sec"]) or 0.0
    log.info(f"{path}: {len(rows)} rows, {len(raw) / 2**20:.1f} MB, sha256 {sha[:12]}...")
    return rows, sha


def read_data_csv(path: Path, log) -> list:
    """A (possibly large) CSV from the data folder, read once with retries, or [] if absent."""
    if not path.exists():
        return []
    raw = C.with_retries(lambda: path.read_bytes(), f"read {path}", logger=log)
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))


def mouth_ratio(data_dir: Path, by_clip: dict, log):
    """Median mouth_width_px / face_height_px over clips Phase 2 measured -> (ratio or None, n)."""
    path = Path(data_dir) / "phase2" / "face_track_report.csv"
    rows = read_data_csv(path, log)
    if not rows:
        log.warning(f"{path} not found: using the README anchor ({README_ANCHOR_FACE_PX} px face <-> 88 px crop)")
        return None, 0
    ratios = []
    for r in rows:
        mw = C.parse_float(r.get("mouth_width_px"))
        fh = by_clip.get(r.get("source_clip", ""))
        if mw and fh and mw > 0 and fh > 0:
            ratios.append(mw / fh)
    if len(ratios) < 100:
        log.warning(f"only {len(ratios)} clips with a measured mouth width: using the README anchor")
        return None, len(ratios)
    return statistics.median(ratios), len(ratios)


def suggest(ratio):
    """-> (T_low, T_high, ratio used, where the ratio came from); thresholds rounded to 10 px."""
    crop_factor = 1 + 2 * MOUTH_MARGIN
    if ratio is None:
        ratio = CROP_PX / crop_factor / README_ANCHOR_FACE_PX
        source = "README anchor (260 px face <-> 88 px crop)"
    else:
        source = "median mouth_width_px / face_height_px from data/phase2/face_track_report.csv"
    t_high = CROP_PX / (crop_factor * ratio)
    t_low = (CROP_PX / 2) / (crop_factor * ratio)
    return round(t_low / 10) * 10, round(t_high / 10) * 10, ratio, source


def thresholds_for(args, layout, log, rows=None):
    """Tier thresholds: tiers.json if step 01 ran, else --t-low/--t-high, else the suggestion."""
    if layout.tiers_json.exists():
        t = C.read_json(layout.tiers_json)
        for name in ("t_low", "t_high"):
            given = getattr(args, name, None)
            if given is not None and given != t[name]:
                raise ValueError(f"--{name.replace('_', '-')} {given} differs from {layout.tiers_json} "
                                 f"({t[name]}); use a new --out-root")
        return t["t_low"], t["t_high"], "tiers.json"
    if getattr(args, "t_low", None) is not None and getattr(args, "t_high", None) is not None:
        return args.t_low, args.t_high, "command line"
    if rows is None:
        rows, _ = load_manifest(args.data_dir, log)
    by_clip = {r["clip_file"]: r["_fh"] for r in rows if r["_fh"]}
    s_low, s_high, _, _ = suggest(mouth_ratio(args.data_dir, by_clip, log)[0])
    return (args.t_low if getattr(args, "t_low", None) is not None else s_low,
            args.t_high if getattr(args, "t_high", None) is not None else s_high, "suggested (step 01 not run)")
