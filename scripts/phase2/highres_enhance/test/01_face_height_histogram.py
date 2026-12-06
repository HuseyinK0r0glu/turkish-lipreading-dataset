"""Step 01: face_height_px distribution (hour-weighted) and the two tier thresholds.

    python 01_face_height_histogram.py --out-root ~/sr_pilot/phase2_sr_test
    python 01_face_height_histogram.py --t-low 140 --t-high 260      # thresholds by hand

Reads <data-dir>/reporter_clips.csv (and, if present, <data-dir>/phase2/face_track_report.csv
for the measured mouth width) -- read only. Writes <out-root>/histogram/:
face_height_hist.png, face_height_cumulative.png, per_reporter.png, tiers.json,
tier_summary.csv, reporter_summary.csv, summary.md.

Threshold rule (when not given by hand). Phase 2's 88x88 mouth crop spans
(1 + 2*0.4) = 1.8 mouth widths (mouth_roi.MOUTH_MARGIN). With the median measured
ratio r = mouth_width / face_height, the crop covers 1.8*r*face_height source pixels:
  T_high = face height where the crop is cut from exactly 88 source px (no upsampling);
           above it SR cannot add pixels the crop would use -> no SR.
  T_low  = face height where the crop is upsampled 2x (44 source px);
           below it the crop is mostly interpolation -> the "worst" tier.
Empty face_height_px means "not measured": reported separately, never counted as 0.
"""
import argparse
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # scripts/phase2

from highres_enhance import common as C  # noqa: E402
from highres_enhance.tiering import MOUTH_MARGIN, load_manifest, mouth_ratio, suggest  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    C.add_common_args(p)
    p.add_argument("--t-low", type=float, help="override the suggested low threshold (px)")
    p.add_argument("--t-high", type=float, help="override the suggested high threshold (px)")
    p.add_argument("--bin-width", type=int, default=10)
    p.add_argument("--max-px", type=int, default=1000, help="histogram x range; larger faces go in the last bin")
    p.add_argument("--force", action="store_true",
                   help="recompute and overwrite this step's files (refused once samples exist)")
    return p.parse_args()


def tier_stats(rows, t_low, t_high):
    stats = {t: {"clips": 0, "hours": 0.0, "reporters": defaultdict(float)} for t in C.TIERS}
    for r in rows:
        t = C.assign_tier(r["_fh"], t_low, t_high)
        if t is None:
            continue
        stats[t]["clips"] += 1
        stats[t]["hours"] += r["_dur"] / 3600
        stats[t]["reporters"][r["reporter"]] += r["_dur"] / 3600
    return stats


def plots(rows, t_low, t_high, layout, args, reporter_rows):
    from highres_enhance import plots as P
    import numpy as np
    measured = [r for r in rows if r["_fh"] is not None]
    fh = np.array([min(r["_fh"], args.max_px) for r in measured])
    hours = np.array([r["_dur"] / 3600 for r in measured])
    bins = np.arange(0, args.max_px + args.bin_width, args.bin_width)
    total = hours.sum()

    fig, (ax,) = P.new_figure(10, 4.5)
    ax.hist(fh, bins=bins, weights=hours, color=P.SERIES[0], edgecolor=P.SURFACE, linewidth=0.5)
    for t, name, ha in ((t_low, "T_low", "right"), (t_high, "T_high", "left")):
        ax.axvline(t, color=P.INK, linewidth=1, linestyle="--")
        ax.text(t, ax.get_ylim()[1] * 0.96, f" {name} = {t:g} px " if ha == "left" else f"{name} = {t:g} px ",
                color=P.INK, fontsize=9, va="top", ha=ha)
    P.style(ax, f"Hours of clips by presenter face height (n={len(measured)} clips, {total:.1f} h; "
                f"faces >= {args.max_px} px in the last bin)", "face_height_px (source pixels)", "hours")
    P.save(fig, layout.histogram / "face_height_hist.png", overwrite=args.force)

    order = np.argsort(fh)
    fig, (ax,) = P.new_figure(10, 4.5)
    ax.plot(fh[order], np.cumsum(hours[order]) / total * 100, color=P.SERIES[0], linewidth=2)
    for t in (t_low, t_high):
        ax.axvline(t, color=P.INK, linewidth=1, linestyle="--")
        share = hours[fh < t].sum() / total * 100
        ax.text(t, share, f"  {share:.1f}% of hours below {t:g} px", color=P.INK, fontsize=9, va="bottom")
    P.style(ax, "Cumulative share of hours by face height", "face_height_px (source pixels)",
            "% of hours at or below")
    ax.set_ylim(0, 100)
    P.save(fig, layout.histogram / "face_height_cumulative.png", overwrite=args.force)

    reps = sorted(reporter_rows, key=lambda r: r["median_px"])
    fig, axes = P.new_figure(13, max(5, 0.3 * len(reps) + 1.5), ncols=2)
    ax = axes[0]
    y = np.arange(len(reps))
    ax.hlines(y, [r["p10_px"] for r in reps], [r["p90_px"] for r in reps], color=P.SERIES[0], linewidth=2)
    ax.plot([r["median_px"] for r in reps], y, "o", color=P.SERIES[0], markersize=6,
            markeredgecolor=P.SURFACE, markeredgewidth=1.5)
    for t in (t_low, t_high):
        ax.axvline(t, color=P.INK, linewidth=1, linestyle="--")
    ax.set_yticks(y, [r["reporter"] for r in reps])
    P.style(ax, "Face height per reporter (dot = median, line = p10-p90)", "face_height_px", "")
    ax.grid(True, axis="x", color=P.GRID, linewidth=0.8)
    ax = axes[1]
    left = np.zeros(len(reps))
    for t in C.TIERS:
        vals = np.array([r[f"hours_{t}"] for r in reps])
        ax.barh(y, vals, left=left, color=P.TIER_COLORS[t], edgecolor=P.SURFACE, linewidth=1, label=f"{t} tier")
        left += vals
    ax.set_yticks(y, [""] * len(reps))
    for yi, tot in zip(y, left):
        ax.text(tot, yi, f" {tot:.1f} h", va="center", fontsize=8, color=P.INK2)
    P.style(ax, "Hours per reporter by tier", "hours", "")
    ax.grid(True, axis="x", color=P.GRID, linewidth=0.8)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    P.save(fig, layout.histogram / "per_reporter.png", overwrite=args.force)


def main() -> int:
    args = parse_args()
    layout, log = C.resolve_common(args, "01_histogram")
    if layout.tiers_json.exists() and not args.force:
        tiers = C.read_json(layout.tiers_json)
        if ((args.t_low is not None and args.t_low != tiers["t_low"])
                or (args.t_high is not None and args.t_high != tiers["t_high"])):
            log.error(f"{layout.tiers_json} already holds T_low={tiers['t_low']} T_high={tiers['t_high']}; "
                      f"use a new --out-root (or --force before step 02 has sampled)")
            return C.EXIT_FATAL
        log.info(f"already done: {layout.tiers_json} (T_low={tiers['t_low']}, T_high={tiers['t_high']}); "
                 f"--force to recompute")
        return C.EXIT_OK
    if args.force and layout.samples_csv.exists():
        log.error(f"{layout.samples_csv} exists: changing the tiers now would make the samples inconsistent. "
                  f"Use a new --out-root.")
        return C.EXIT_FATAL

    rows, sha = load_manifest(args.data_dir, log)
    unmeasured = [r for r in rows if r["_fh"] is None]
    by_clip = {r["clip_file"]: r["_fh"] for r in rows if r["_fh"]}
    ratio, n_ratio = mouth_ratio(args.data_dir, by_clip, log)
    s_low, s_high, used_ratio, source = suggest(ratio)
    t_low = args.t_low if args.t_low is not None else s_low
    t_high = args.t_high if args.t_high is not None else s_high
    if not t_low < t_high:
        raise ValueError(f"need T_low < T_high, got {t_low} and {t_high}")

    measured = [r for r in rows if r["_fh"] is not None]
    total_h = sum(r["_dur"] for r in measured) / 3600
    fh_sorted = sorted(r["_fh"] for r in measured)
    q = {f"p{p}": fh_sorted[min(len(fh_sorted) - 1, int(len(fh_sorted) * p / 100))] for p in (5, 10, 25, 50, 75, 90, 95)}
    stats = tier_stats(rows, t_low, t_high)

    reporters = defaultdict(list)
    for r in measured:
        reporters[r["reporter"]].append(r)
    reporter_rows = []
    for rep, rs in sorted(reporters.items()):
        v = sorted(x["_fh"] for x in rs)
        row = {"reporter": rep, "clips": len(rs), "hours": round(sum(x["_dur"] for x in rs) / 3600, 3),
               "median_px": statistics.median(v), "p10_px": v[int(len(v) * 0.1)], "p90_px": v[min(len(v) - 1, int(len(v) * 0.9))]}
        for t in C.TIERS:
            row[f"hours_{t}"] = round(stats[t]["reporters"].get(rep, 0.0), 3)
        reporter_rows.append(row)

    tier_rows = []
    for t in C.TIERS:
        st = stats[t]
        top = sorted(st["reporters"].items(), key=lambda kv: -kv[1])
        tier_rows.append({
            "tier": t, "range_px": {"low": f"< {t_low:g}", "mid": f"{t_low:g} - {t_high:g}", "high": f">= {t_high:g}"}[t],
            "clips": st["clips"], "hours": round(st["hours"], 2),
            "share_hours_pct": round(100 * st["hours"] / total_h, 1) if total_h else 0,
            "n_reporters": len(top),
            "top_reporters": "; ".join(f"{k} {v:.1f} h" for k, v in top[:8])})
    tiers = {
        "t_low": t_low, "t_high": t_high, "suggested_t_low": s_low, "suggested_t_high": s_high,
        "thresholds_source": "manual" if (args.t_low is not None or args.t_high is not None) else "suggested",
        "rule": "T_high: mouth crop cut from 88 source px; T_low: crop upsampled 2x (44 source px)",
        "mouth_to_face_ratio": round(used_ratio, 4), "ratio_source": source, "ratio_n_clips": n_ratio,
        "crop_factor": 1 + 2 * MOUTH_MARGIN,
        "manifest": {"path": str(args.data_dir / "reporter_clips.csv"), "sha256": sha, "rows": len(rows)},
        "measured_clips": len(measured), "measured_hours": round(total_h, 2),
        "unmeasured_clips": len(unmeasured),
        "unmeasured_hours": round(sum(r["_dur"] for r in unmeasured) / 3600, 2),
        "quantiles_px": q, "tiers": tier_rows,
    }
    for tr in tier_rows:
        log.info(f"tier {tr['tier']:<4} {tr['range_px']:>12} px: {tr['clips']:6d} clips {tr['hours']:7.2f} h "
                 f"({tr['share_hours_pct']:.1f}%) {tr['n_reporters']} reporters; top: {tr['top_reporters']}")
    log.info(f"suggested T_low={s_low:g} T_high={s_high:g} (mouth/face ratio {used_ratio:.3f} from {source}); "
             f"using T_low={t_low:g} T_high={t_high:g}. Unmeasured: {len(unmeasured)} clips")
    if args.dry_run:
        log.info("dry run: nothing written")
        return C.EXIT_OK

    C.ensure_dir(layout.histogram)
    plots(rows, t_low, t_high, layout, args, reporter_rows)
    C.write_csv(layout.histogram / "tier_summary.csv", list(tier_rows[0]), tier_rows, overwrite=args.force)
    C.write_csv(layout.histogram / "reporter_summary.csv", list(reporter_rows[0]), reporter_rows,
                overwrite=args.force)
    md = ["# Face height tiers", "",
          f"Manifest: {len(rows)} clips, {total_h:.1f} h measured; {len(unmeasured)} clips without "
          f"face_height_px (reported separately, not counted as 0).", "",
          f"Quantiles (clips): " + ", ".join(f"{k} {v:g}" for k, v in q.items()), "",
          f"Thresholds: **T_low = {t_low:g} px, T_high = {t_high:g} px** ({tiers['thresholds_source']}; "
          f"suggested {s_low:g} / {s_high:g}).", "",
          f"Rule: the 88x88 mouth crop spans 1.8 mouth widths; mouth width = {used_ratio:.3f} x face height "
          f"({source}). T_high is where the crop is cut from 88 source pixels (no upsampling), T_low where it "
          f"is upsampled 2x.", "",
          "| tier | face px | clips | hours | % hours | reporters | top reporters |", "|---|---|---|---|---|---|---|"]
    md += [f"| {t['tier']} | {t['range_px']} | {t['clips']} | {t['hours']} | {t['share_hours_pct']} | "
           f"{t['n_reporters']} | {t['top_reporters']} |" for t in tier_rows]
    C.atomic_write_text(layout.histogram / "summary.md", "\n".join(md) + "\n", overwrite=args.force)
    C.atomic_write_json(layout.tiers_json, tiers, overwrite=args.force)
    log.info(f"wrote {layout.histogram}")
    return C.EXIT_OK


if __name__ == "__main__":
    C.main_wrapper(main)
