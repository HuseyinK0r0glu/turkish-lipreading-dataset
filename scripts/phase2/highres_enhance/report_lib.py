"""Metrics and aggregation for step 05 (pure functions over the pilot's own outputs)."""
from __future__ import annotations

import math
import statistics
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from . import common as C


def load_diag(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def gap_count(good: np.ndarray) -> int:
    """Number of runs of not-good frames."""
    if good.size == 0:
        return 0
    bad = ~good.astype(bool)
    return int(np.sum(bad[1:] & ~bad[:-1]) + (1 if bad[0] else 0))


def flicker_metrics(crops: np.ndarray, good: np.ndarray) -> dict:
    """Temporal stability of the 88x88 mouth crops over runs of consecutive good frames.

    tdiff_mean  mean |c[t] - c[t-1]| (all temporal change, includes real lip motion)
    tdiff_std   std over t of the per-pair mean |c[t] - c[t-1]| (the "std of consecutive
                differences" -- bursts of change)
    flicker_hf  mean |c[t+1] - 2c[t] + c[t-1]| (second temporal difference: frame-to-frame
                jitter; smooth motion contributes little)
    flicker_hf_norm  flicker_hf / mean spatial gradient: SR sharpens crops, which alone
                raises every temporal difference; this normalises that away.
    """
    out = {"tdiff_mean": float("nan"), "tdiff_std": float("nan"), "flicker_hf": float("nan"),
           "flicker_hf_norm": float("nan"), "n_pairs": 0}
    if crops is None or len(crops) < 3:
        return out
    c = crops.astype(np.float32)
    g = good.astype(bool)
    pair = g[1:] & g[:-1]
    trip = g[2:] & g[1:-1] & g[:-2]
    if pair.sum() < 2 or trip.sum() < 1:
        return out
    d1 = np.abs(c[1:] - c[:-1]).mean(axis=(1, 2))[pair]
    d2 = np.abs(c[2:] - 2 * c[1:-1] + c[:-2]).mean(axis=(1, 2))[trip]
    gx = np.abs(np.diff(c[g], axis=2)).mean()
    gy = np.abs(np.diff(c[g], axis=1)).mean()
    grad = float((gx + gy) / 2)
    out.update(tdiff_mean=float(d1.mean()), tdiff_std=float(d1.std()), flicker_hf=float(d2.mean()),
               flicker_hf_norm=float(d2.mean() / grad) if grad > 0 else float("nan"), n_pairs=int(pair.sum()))
    return out


def sign_test_p(n_up: int, n_down: int) -> float:
    """Two-sided exact binomial sign test (ties dropped)."""
    n = n_up + n_down
    if n == 0:
        return float("nan")
    k = min(n_up, n_down)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def fnum(x) -> Optional[float]:
    return C.parse_float(x)


def med(vals) -> float:
    v = [x for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return statistics.median(v) if v else float("nan")


def mean(vals) -> float:
    v = [x for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return statistics.fmean(v) if v else float("nan")


def r3(x):
    return "" if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))) else round(float(x), 3)


def word_confs(arm_dir: Path) -> Dict[str, float]:
    """clip_id -> word_sync_conf for every word SyncNet scored (kept + dropped as off-screen)."""
    out = {}
    for r in C.read_csv(arm_dir / "word_clips.csv"):
        v = fnum(r.get("word_sync_conf"))
        if v is not None:
            out[r["clip_id"]] = v
    for r in C.read_csv(arm_dir / "discarded.csv"):
        if r.get("level") == "word" and r.get("reason") == "offscreen_speech":
            d = r.get("detail", "")
            if d.startswith("word_sync_conf="):
                v = fnum(d.split("=", 1)[1])
                if v is not None:
                    out[r["item_id"]] = v
    return out


def verdict(row: dict, bicubic_row: Optional[dict]) -> str:
    """Rule-of-thumb reading of one tier x model row; meant to be checked against the visuals."""
    n = row.get("n_pairs", 0) or 0
    if n < 5:
        return "insufficient data (< 5 paired clips)"
    ds, dw = row.get("d_sync_median"), row.get("d_words_kept_sum")
    up, down = row.get("n_sync_up", 0), row.get("n_sync_down", 0)
    fl = row.get("flicker_norm_ratio_median")
    fl = fl if isinstance(fl, (int, float)) and not math.isnan(fl) else 1.0
    harm = ((isinstance(ds, (int, float)) and ds < -0.1) or (isinstance(dw, (int, float)) and dw < 0
            and row.get("n_words_down", 0) > row.get("n_words_up", 0))
            or fl > 1.5 or row.get("lost_pass", 0) > row.get("gained_pass", 0))
    benefit = (isinstance(ds, (int, float)) and ds > 0.1 and (dw or 0) >= 0 and up > down and fl <= 1.25)
    if harm and not benefit:
        return "HURTS"
    if benefit:
        if bicubic_row and row["model"] != "bicubic":
            b = bicubic_row.get("d_sync_median")
            bw = bicubic_row.get("d_words_kept_sum") or 0
            if isinstance(b, (int, float)) and b >= ds and bw >= (dw or 0):
                return "helps, but no more than plain bicubic x2 (the gain is resolution, not SR)"
        return "HELPS"
    return "no clear effect"
