"""Step 05: compare every SR arm with the baseline, make visuals, write REPORT.md.

    python 05_compare_report.py --out-root <out>
    python 05_compare_report.py --out-root <out> --force          # regenerate comparison/ and report/

READS ONLY the pilot's own outputs (samples/, sr_clips/, phase2_baseline/, phase2_sr/)
and, for the integrity check, the data folder (stat + sha256, read only). WRITES ONLY
<out-root>/comparison/ and <out-root>/report/ (the write guard enforces it):

comparison/ per_clip.csv (one row per arm x clip), paired.csv (SR - baseline per clip),
  summary_tier_model.csv, words_paired.csv, discard_reasons.csv, timing.csv,
  baseline_vs_production.csv, delta_*.png, flicker_ratio.png, timing.png,
  contact_sheets/ (88x88 mouth crops, arms as rows), faces/ (face region, side by side),
  videos/ (mouth crops of all arms side by side, mp4 + gif)
report/ REPORT.md, integrity_end_<time>.json

Pairing: an SR arm is compared with the baseline on the same clips only (both finished).
Existing comparison/report files are not replaced unless --force.
"""
import argparse
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # scripts/phase2

from highres_enhance import common as C  # noqa: E402
from highres_enhance import report_lib as L  # noqa: E402

PER_CLIP_FIELDS = ["arm", "tier", "reporter", "stem", "status", "syncnet_score", "syncnet_offset", "passed",
                   "n_frames", "good_frames", "good_ratio", "gaps", "no_face", "multi_face", "jump", "bad_landmarks",
                   "words_total", "words_kept", "sentences_kept", "mouth_width_src_px", "tdiff_mean", "tdiff_std",
                   "flicker_hf", "flicker_hf_norm", "decode_height", "phase2_seconds"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_common_args(p)
    p.add_argument("--force", action="store_true", help="replace existing comparison/report files")
    p.add_argument("--n-videos", type=int, default=6, help="side-by-side crop videos to render")
    p.add_argument("--skip-integrity", action="store_true", help="do not re-check the data folder")
    p.add_argument("--integrity-quick", action="store_true", help="size + mtime only (slow mounts)")
    return p.parse_args()


# ------------------------------------------------------------------ loading

def arm_names(layout):
    arms = ["baseline"] if (layout.phase2_baseline / "face_track_report.csv").exists() else []
    root = layout.out_root / "phase2_sr"
    if root.is_dir():
        arms += sorted(d.name for d in root.iterdir() if (d / "face_track_report.csv").exists())
    return arms


def sr_scale(layout, arm, stem):
    if arm == "baseline":
        return 1
    meta = layout.sr_model(arm) / f"{stem}.json"
    return int(C.read_json(meta).get("phase2_scale", 2)) if meta.exists() else 2


def per_clip_rows(layout, arm, samples_by_clip):
    arm_dir = layout.arm_dir(arm)
    sync = {r["source_clip"]: r for r in C.read_csv(arm_dir / "syncnet_scores.csv")}
    rows = []
    for rep in C.read_csv(arm_dir / "face_track_report.csv"):
        s = samples_by_clip.get(rep["source_clip"])
        if s is None:
            continue
        stem = C.stem_of(rep["source_clip"])
        diag = L.load_diag(arm_dir / "diag" / f"{C.short_id(stem)}.npz")
        n, g = L.fnum(rep.get("n_frames")), L.fnum(rep.get("good_frames"))
        fl = L.flicker_metrics(diag["crops"], diag["good"]) if diag is not None else {}
        mw = L.fnum(rep.get("mouth_width_px"))
        sc = sync.get(rep["source_clip"], {})
        rows.append({
            "arm": arm, "tier": s["tier"], "reporter": s["reporter"], "stem": stem, "status": rep["status"],
            "syncnet_score": L.fnum(sc.get("syncnet_score")), "syncnet_offset": L.fnum(sc.get("syncnet_offset")),
            "passed": int(rep["status"] == "ok"), "n_frames": n, "good_frames": g,
            "good_ratio": (g / n) if n and g is not None else None,
            "gaps": L.gap_count(diag["good"]) if diag is not None else None,
            **{k: L.fnum(rep.get(k)) for k in ("no_face", "multi_face", "jump", "bad_landmarks")},
            "words_total": L.fnum(rep.get("words_total")), "words_kept": L.fnum(rep.get("words_kept")) or 0,
            "sentences_kept": L.fnum(rep.get("sentences_kept")) or 0,
            "mouth_width_src_px": (mw / sr_scale(layout, arm, stem)) if mw else None,
            **{k: fl.get(k) for k in ("tdiff_mean", "tdiff_std", "flicker_hf", "flicker_hf_norm")},
            "decode_height": int(diag["decode_wh"][1]) if diag is not None else None,
            "phase2_seconds": L.fnum(rep.get("seconds"))})
    return rows


# ------------------------------------------------------------------ aggregation

def paired_rows(per_clip, arms, word_conf):
    base = {r["stem"]: r for r in per_clip if r["arm"] == "baseline"}
    bic = {r["stem"]: r for r in per_clip if r["arm"] == "bicubic"}
    out, words = [], []
    for arm in arms:
        if arm == "baseline":
            continue
        for r in [x for x in per_clip if x["arm"] == arm]:
            b = base.get(r["stem"])
            if b is None:
                continue

            def d(k, a=r, z=b):
                return (a[k] - z[k]) if a.get(k) is not None and z.get(k) is not None else None

            def ratio(k, a=r, z=b):
                return (a[k] / z[k]) if a.get(k) and z.get(k) else None
            row = {"model": arm, "tier": r["tier"], "reporter": r["reporter"], "stem": r["stem"],
                   "base_status": b["status"], "sr_status": r["status"],
                   "base_sync": b["syncnet_score"], "sr_sync": r["syncnet_score"], "d_sync": d("syncnet_score"),
                   "offset_changed": int(r["syncnet_offset"] != b["syncnet_offset"])
                   if r["syncnet_offset"] is not None and b["syncnet_offset"] is not None else "",
                   "base_passed": b["passed"], "sr_passed": r["passed"], "d_good_ratio": d("good_ratio"),
                   "d_gaps": d("gaps"), "base_words_kept": b["words_kept"], "sr_words_kept": r["words_kept"],
                   "d_words_kept": d("words_kept"), "d_sentences_kept": d("sentences_kept"),
                   "flicker_ratio": ratio("flicker_hf"), "flicker_norm_ratio": ratio("flicker_hf_norm"),
                   "d_sync_vs_bicubic": (r["syncnet_score"] - bic[r["stem"]]["syncnet_score"])
                   if r["stem"] in bic and r["syncnet_score"] is not None and bic[r["stem"]]["syncnet_score"] is not None
                   else None}
            out.append(row)
            bw, sw = word_conf["baseline"], word_conf[arm]
            for wid in sorted(set(bw) & set(sw)):
                if wid.startswith(r["stem"] + "_w"):
                    words.append({"model": arm, "tier": r["tier"], "stem": r["stem"], "clip_id": wid,
                                  "base_conf": L.r3(bw[wid]), "sr_conf": L.r3(sw[wid]),
                                  "d_conf": L.r3(sw[wid] - bw[wid])})
    return out, words


def summarize(paired, words, tiers):
    rows = []
    groups = defaultdict(list)
    for p in paired:
        groups[(p["tier"], p["model"])].append(p)
    wgroups = defaultdict(list)
    for w in words:
        wgroups[(w["tier"], w["model"])].append(w["d_conf"])
    for (tier, model), ps in sorted(groups.items(), key=lambda kv: (C.TIERS.index(kv[0][0]), kv[0][1])):
        ds = [p["d_sync"] for p in ps if p["d_sync"] is not None]
        up, down = sum(1 for x in ds if x > 0), sum(1 for x in ds if x < 0)
        dwk = [p["d_words_kept"] for p in ps if p["d_words_kept"] is not None]
        wd = [x for x in wgroups[(tier, model)] if x != ""]
        rows.append({
            "tier": tier, "model": model, "n_pairs": len(ps),
            "base_sync_median": L.r3(L.med([p["base_sync"] for p in ps])),
            "sr_sync_median": L.r3(L.med([p["sr_sync"] for p in ps])),
            "d_sync_mean": L.r3(L.mean(ds)), "d_sync_median": L.r3(L.med(ds)),
            "n_sync_up": up, "n_sync_down": down, "sign_test_p": L.r3(L.sign_test_p(up, down)),
            "base_pass": sum(p["base_passed"] for p in ps), "sr_pass": sum(p["sr_passed"] for p in ps),
            "gained_pass": sum(1 for p in ps if p["sr_passed"] and not p["base_passed"]),
            "lost_pass": sum(1 for p in ps if p["base_passed"] and not p["sr_passed"]),
            "d_good_ratio_mean": L.r3(L.mean([p["d_good_ratio"] for p in ps])),
            "d_good_ratio_median": L.r3(L.med([p["d_good_ratio"] for p in ps])),
            "d_gaps_mean": L.r3(L.mean([p["d_gaps"] for p in ps])),
            "base_words_kept": sum(p["base_words_kept"] or 0 for p in ps),
            "sr_words_kept": sum(p["sr_words_kept"] or 0 for p in ps),
            "d_words_kept_sum": sum(dwk), "n_words_up": sum(1 for x in dwk if x > 0),
            "n_words_down": sum(1 for x in dwk if x < 0),
            "d_sentences_kept_sum": sum(p["d_sentences_kept"] or 0 for p in ps),
            "n_words_scored_both": len(wd), "d_word_conf_mean": L.r3(L.mean(wd)), "d_word_conf_median": L.r3(L.med(wd)),
            "offset_changed": sum(1 for p in ps if p["offset_changed"] == 1),
            "flicker_ratio_median": L.r3(L.med([p["flicker_ratio"] for p in ps])),
            "flicker_norm_ratio_median": L.r3(L.med([p["flicker_norm_ratio"] for p in ps])),
            "d_sync_vs_bicubic_median": L.r3(L.med([p["d_sync_vs_bicubic"] for p in ps]))})
    by = {(r["tier"], r["model"]): r for r in rows}
    for r in rows:
        r["verdict"] = L.verdict(r, by.get((r["tier"], "bicubic")))
    return rows


def timing_rows(layout, models, tiers_json):
    tier_hours = {t["tier"]: t["hours"] for t in tiers_json.get("tiers", [])} if tiers_json else {}
    out = []
    for m in models:
        runs = [r for r in C.read_csv(layout.sr_model(m) / "_runs.csv") if r.get("status") == "ok"]
        by_tier = defaultdict(list)
        for r in runs:
            by_tier[r["tier"]].append(r)
        for tier, rs in sorted(by_tier.items()):
            tot = sum(L.fnum(r["total_seconds"]) or 0 for r in rs)
            vid = sum(L.fnum(r["duration_sec"]) or 0 for r in rs)
            cost = tot / vid if vid else float("nan")
            vram = [L.fnum(r["peak_vram_torch_mb"]) for r in rs if L.fnum(r["peak_vram_torch_mb"]) is not None]
            smi = [L.fnum(r["peak_vram_smi_mb"]) for r in rs if L.fnum(r["peak_vram_smi_mb"]) is not None]
            th = tier_hours.get(tier)
            out.append({"model": m, "tier": tier, "clips": len(rs), "device": rs[0].get("device", ""),
                        "median_sec_per_clip": L.r3(L.med([L.fnum(r["total_seconds"]) for r in rs])),
                        "median_sec_per_frame_total": L.r3(L.med([L.fnum(r["sec_per_frame_total"]) for r in rs])),
                        "median_sec_per_frame_sr": L.r3(L.med([L.fnum(r["sec_per_frame_sr"]) for r in rs])),
                        "compute_sec_per_video_sec": L.r3(cost),
                        "peak_vram_torch_mb_max": L.r3(max(vram)) if vram else "",
                        "peak_vram_smi_mb_max": L.r3(max(smi)) if smi else "",
                        "tier_hours": th if th is not None else "",
                        "projected_hours_for_tier": L.r3(cost * th) if th is not None and not math.isnan(cost) else ""})
    return out


# ------------------------------------------------------------------ visuals

def strip_plot(paired, key, title, ylabel, path, force, ref=0.0):
    from highres_enhance import plots as P
    import numpy as np
    tiers = [t for t in ("low", "mid") if any(p["tier"] == t for p in paired)]
    if not tiers:
        return None
    models = sorted({p["model"] for p in paired}, key=lambda m: list(P.MODEL_COLORS).index(m)
                    if m in P.MODEL_COLORS else 99)
    fig, axes = P.new_figure(5 * len(tiers), 4.5, ncols=len(tiers), sharey=True)
    rng = np.random.default_rng(0)
    for ax, tier in zip(axes, tiers):
        for i, m in enumerate(models):
            vals = [p[key] for p in paired if p["tier"] == tier and p["model"] == m and p[key] is not None]
            if not vals:
                continue
            x = i + rng.uniform(-0.15, 0.15, len(vals))
            ax.plot(x, vals, "o", color=P.model_color(m), markersize=6, alpha=0.85,
                    markeredgecolor=P.SURFACE, markeredgewidth=1)
            mdn = float(np.median(vals))
            ax.hlines(mdn, i - 0.3, i + 0.3, color=P.INK, linewidth=2)
            ax.text(i + 0.32, mdn, f"{mdn:+.2f}" if ref == 0 else f"{mdn:.2f}", fontsize=8, color=P.INK, va="center")
        ax.axhline(ref, color=P.AXIS, linewidth=1)
        ax.set_xticks(range(len(models)), models, rotation=25, ha="right")
        P.style(ax, f"{tier} tier", "", ylabel if tier == tiers[0] else "")
    fig.suptitle(title + " (dot = clip, bar = median)", color=P.INK, fontsize=11, x=0.01, ha="left")
    return P.save(fig, path, overwrite=force)


def timing_plot(timing, path, force):
    from highres_enhance import plots as P
    rows = [t for t in timing if t["compute_sec_per_video_sec"] != ""]
    if not rows:
        return None
    labels = [f"{t['model']} ({t['tier']})" for t in rows]
    fig, (ax,) = P.new_figure(9, 0.45 * len(rows) + 1.5)
    vals = [t["compute_sec_per_video_sec"] for t in rows]
    ax.barh(range(len(rows)), vals, color=[P.model_color(t["model"]) for t in rows], height=0.6)
    for i, v in enumerate(vals):
        ax.text(v, i, f" {v:.1f}", va="center", fontsize=8, color=P.INK2)
    ax.set_yticks(range(len(rows)), labels)
    P.style(ax, f"SR compute seconds per second of video (device: {rows[0]['device']})", "seconds / video second", "")
    ax.grid(True, axis="x", color=P.GRID, linewidth=0.8)
    return P.save(fig, path, overwrite=force)


def label_panel(text, h, w):
    import cv2
    import numpy as np
    img = np.full((h, w, 3), 255, np.uint8)
    cv2.putText(img, text[:22], (4, h // 2 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (25, 25, 25), 1, cv2.LINE_AA)
    return img


def write_png(path, rgb, force):
    import cv2
    with C.atomic_output(path, overwrite=force) as tmp:
        cv2.imwrite(str(tmp), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def contact_sheet(layout, stem, tier, arms, path, force, n_cols=8, zoom=2):
    import cv2
    import numpy as np
    diags = {a: L.load_diag(layout.arm_dir(a) / "diag" / f"{C.short_id(stem)}.npz") for a in arms}
    diags = {a: d for a, d in diags.items() if d is not None and len(d["crops"])}
    if "baseline" not in diags or len(diags) < 2:
        return None
    n = min(len(d["crops"]) for d in diags.values())
    good = np.where(diags["baseline"]["good"][:n])[0]
    pool = good if len(good) >= n_cols else np.arange(n)
    idx = pool[np.linspace(0, len(pool) - 1, min(n_cols, len(pool))).astype(int)]
    side = 88 * zoom
    rows = []
    for a, d in diags.items():
        tiles = [cv2.resize(d["crops"][k], (side, side), interpolation=cv2.INTER_NEAREST) for k in idx]
        strip = np.concatenate([cv2.cvtColor(t, cv2.COLOR_GRAY2RGB) for t in tiles], axis=1)
        rows.append(np.concatenate([label_panel(a, side, 170), strip], axis=1))
    header = label_panel(f"{tier} | {stem[:60]} | frames {', '.join(map(str, idx))}", 24, rows[0].shape[1])
    write_png(path, np.concatenate([header] + rows, axis=0), force)
    return path


def grab_frame_bytes(clip, t_sec, w, h):
    import subprocess
    import numpy as np
    p = subprocess.run([C.find_tool("ffmpeg"), "-v", "error", "-nostdin", "-ss", f"{t_sec:.3f}", "-i", str(clip),
                        "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, timeout=120)
    raw = p.stdout
    return None if len(raw) < w * h * 3 else np.frombuffer(raw[:w * h * 3], np.uint8).reshape(h, w, 3)


def face_sheet(layout, sample, arms, path, force):
    import cv2
    import numpy as np
    from highres_enhance import video as V
    stem = C.stem_of(sample["clip_file"])
    roi_p = layout.roi_dir / f"{C.short_id(stem)}.json"
    if not roi_p.exists():
        return None
    roi = C.read_json(roi_p)
    x, y, w, h = roi["x"], roi["y"], roi["w"], roi["h"]
    src = layout.out_root / sample["local_clip"]
    info = V.probe(src, count=False)
    t = max(0.0, info.duration / 2)
    f0 = grab_frame_bytes(src, t, info.width, info.height)
    if f0 is None:
        return None
    tiles = [("original (bicubic x2 view)", cv2.resize(f0[y:y + h, x:x + w], (w * 2, h * 2), interpolation=cv2.INTER_CUBIC))]
    for a in arms:
        if a == "baseline":
            continue
        clip = layout.sr_model(a) / f"{stem}.mp4"
        if not clip.exists():
            continue
        ps = int(C.read_json(layout.sr_model(a) / f"{stem}.json").get("phase2_scale", 2))
        fr = grab_frame_bytes(clip, t, info.width * ps, info.height * ps)
        if fr is None:
            continue
        crop = fr[y * ps:(y + h) * ps, x * ps:(x + w) * ps]
        tiles.append((a, cv2.resize(crop, (w * 2, h * 2), interpolation=cv2.INTER_AREA if ps > 2 else cv2.INTER_CUBIC)))
    if len(tiles) < 2:
        return None
    cols = [np.concatenate([label_panel(name, 24, img.shape[1]), img], axis=0) for name, img in tiles]
    write_png(path, np.concatenate(cols, axis=1), force)
    return path


def crop_video(layout, stem, arms, out_mp4, out_gif, force, zoom=3, max_frames=250):
    import cv2
    import numpy as np
    from highres_enhance.video import VideoEncoder
    diags = {a: L.load_diag(layout.arm_dir(a) / "diag" / f"{C.short_id(stem)}.npz") for a in arms}
    diags = {a: d for a, d in diags.items() if d is not None and len(d["crops"])}
    if "baseline" not in diags or len(diags) < 2:
        return None
    n = min(min(len(d["crops"]) for d in diags.values()), max_frames)
    side = 88 * zoom
    header = np.concatenate([label_panel(a, 24, side) for a in diags], axis=1)
    with C.atomic_output(out_mp4, overwrite=force) as tmp:
        with VideoEncoder(tmp, side * len(diags), side + 24, "25/1", crf=18, preset="fast") as enc:
            for k in range(n):
                tiles = [cv2.cvtColor(cv2.resize(d["crops"][k], (side, side), interpolation=cv2.INTER_NEAREST),
                                      cv2.COLOR_GRAY2RGB) for d in diags.values()]
                enc.write(np.concatenate([header, np.concatenate(tiles, axis=1)], axis=0))
    with C.atomic_output(out_gif, overwrite=force) as tmp:
        C.run_cmd([C.find_tool("ffmpeg"), "-v", "error", "-nostdin", "-y", "-i", out_mp4, "-t", "6", "-vf",
                   "fps=12.5,split[a][b];[a]palettegen[p];[b][p]paletteuse", tmp], timeout=600)
    return out_mp4


# ------------------------------------------------------------------ report

def md_table(rows, cols):
    if not rows:
        return "_(no rows)_\n"
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(out) + "\n"


def latest(paths):
    paths = sorted(paths)
    return paths[-1] if paths else None


def write_report(layout, ctx, force):
    tiers = ctx["tiers"] or {}
    status = ctx["status"]
    lines = ["# Super-resolution pilot -- report", "",
             f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `05_compare_report.py` from `{layout.out_root}`.", ""]
    devices = sorted({t["device"] for t in ctx["timing"]})
    if any(d == "cpu" for d in devices) or ctx["trimmed"]:
        lines += ["> **Smoke-test run.** " + ("SR ran on the CPU. " if "cpu" in devices else "")
                  + ("Clips were trimmed to their first seconds (`--max-seconds`). " if ctx["trimmed"] else "")
                  + "These numbers check that the pipeline works end to end; they say nothing about which model "
                    "helps. Use the full GPU run for decisions.", ""]
    lines += ["## 1. What was done", "",
              "1. `01` histogram of `face_height_px` (hour-weighted) and two thresholds -> three tiers.",
              "2. `02` stratified sample per tier (round-robin over reporters), copied locally (read only).",
              "3. `03` SR of the face region of low/mid-tier clips; Phase 2 sees the whole frame upscaled x2 (bicubic) "
              "with the SR face pasted in; frame count, frame rate, timestamps and audio packets are verified identical "
              "to the original. A `bicubic` arm (plain x2) is the control: it separates the effect of more pixels "
              "from the effect of SR.",
              "4. `04` the real Phase 2 code (`source_clip.process`) on the originals (baseline, 1080-line decode as in "
              "production) and on every SR arm (decode cap raised to the canvas height, at run time only).",
              "5. `05` paired comparison per clip, visuals, this report.", "",
              "Outputs: `histogram/`, `samples/`, `sr_clips/<model>/`, `phase2_baseline/`, `phase2_sr/<model>/`, "
              "`comparison/`, `report/`. No Phase 1/2/3 file was edited; the data folder is only read.", ""]
    lines += ["## 2. Face-height tiers", ""]
    if tiers:
        src = ("suggested from the data" if tiers["thresholds_source"] == "suggested" else
               f"set by hand; the data suggested {tiers['suggested_t_low']:g} / {tiers['suggested_t_high']:g}")
        lines += [f"Thresholds: **T_low = {tiers['t_low']:g} px, T_high = {tiers['t_high']:g} px** ({src}).",
                  f"Rule: {tiers['rule']}; mouth width = {tiers['mouth_to_face_ratio']} x face height "
                  f"({tiers['ratio_source']}, n={tiers['ratio_n_clips']}).",
                  f"Manifest: {tiers['manifest']['rows']} clips, {tiers['measured_hours']} h measured; "
                  f"{tiers['unmeasured_clips']} clips without face_height_px ({tiers['unmeasured_hours']} h), "
                  f"reported separately.", "",
                  md_table(tiers["tiers"], ["tier", "range_px", "clips", "hours", "share_hours_pct", "n_reporters",
                                            "top_reporters"]),
                  "![histogram](../histogram/face_height_hist.png)", "",
                  "![per reporter](../histogram/per_reporter.png)", ""]
    lines += ["## 3. Samples", "", md_table(ctx["sample_counts"], ["tier", "clips", "reporters", "seconds"]), ""]
    lines += ["## 4. SR models: installed / working / cost", ""]
    srows = []
    for m, s in status.items():
        san = s.get("sanity") or {}
        srows.append({"model": m, "status": s.get("status", ""), "reason": (s.get("reason") or "")[:160],
                      "PSNR gate (BI) model/bicubic dB": f"{san.get('psnr_model', '')} / {san.get('psnr_bicubic', '')}"
                      if san else "", "gate": ("PASS" if san.get("passed") else "FAIL") if san else "",
                      "area-downscale delta dB": san.get("area_delta_db", ""),
                      "clips ok/failed": f"{s.get('clips_ok', '')}/{s.get('clips_failed', '')}"})
    lines += [md_table(srows, ["model", "status", "gate", "PSNR gate (BI) model/bicubic dB", "area-downscale delta dB",
                               "clips ok/failed", "reason"]),
              "Gate = the model must beat bicubic PSNR on a sharp face downscaled by its scale (antialiased bicubic). "
              "GAN/diffusion restorers can fail it while working as designed; `--ignore-sanity-fail` runs them anyway "
              "and this table still shows the failure. Models never run here are listed with their reason.", ""]
    lines += ["### Timing and VRAM (per tier) and projection", "",
              md_table(ctx["timing"], ["model", "tier", "clips", "device", "median_sec_per_clip",
                                       "median_sec_per_frame_total", "compute_sec_per_video_sec",
                                       "peak_vram_torch_mb_max", "peak_vram_smi_mb_max", "tier_hours",
                                       "projected_hours_for_tier"]),
              f"Projection = tier hours x (SR compute seconds / video second) measured here. The whole manifest is "
              f"{tiers.get('measured_hours', '?')} h; SR is meant only for the low/mid tiers. The high tier has larger "
              f"faces (bigger ROI), so its cost per second would be higher than the mid tier's.", "",
              "![timing](../comparison/timing.png)", ""]
    lines += [f"### Conservation checks", "",
              f"{ctx['conservation_ok']} of {ctx['conservation_total']} SR clips verified: same frame count, frame rate, "
              f"duration, start times and bit-identical audio packets as the original (`sr_clips/<model>/<stem>.json`). "
              f"Phase 2 used the same transcript file for every arm (`_inputs.csv` records its sha256).", ""]
    lines += ["## 5. SR vs baseline (paired, per tier x model)", "",
              md_table(ctx["summary"], ["tier", "model", "n_pairs", "base_sync_median", "sr_sync_median", "d_sync_median",
                                        "n_sync_up", "n_sync_down", "sign_test_p", "base_pass", "sr_pass", "gained_pass",
                                        "lost_pass", "d_good_ratio_median", "d_gaps_mean", "base_words_kept",
                                        "sr_words_kept", "d_words_kept_sum", "d_word_conf_median",
                                        "flicker_norm_ratio_median", "d_sync_vs_bicubic_median", "verdict"]),
              "Columns: d_* = SR minus baseline; pass = SyncNet score >= 3 (Phase 2's clip gate); gained/lost = clips "
              "that cross it; d_word_conf = per-word `word_sync_conf` change over words SyncNet scored in both arms; "
              "flicker_norm_ratio = SR/baseline second-temporal-difference of the 88x88 crops normalised by their "
              "sharpness (1 = same stability, >1 = more jitter). Full tables: `comparison/*.csv`.", "",
              "![d sync](../comparison/delta_syncnet.png)", "", "![d words](../comparison/delta_words_kept.png)", "",
              "![d good](../comparison/delta_good_ratio.png)", "", "![flicker](../comparison/flicker_ratio.png)", "",
              "### Discard reasons (counts, all words and sentences)", "",
              md_table(ctx["discards_md"], ["arm", "tier", "level", "reason", "count"]), ""]
    lines += ["### Harness check: baseline re-run vs production Phase 2", "",
              md_table(ctx["prod"], ["stem", "tier", "prod_status", "baseline_status", "prod_syncnet", "baseline_syncnet",
                                     "prod_words_kept", "baseline_words_kept", "comparable"]),
              "Not comparable when the local copy was trimmed (`--max-seconds`) -- production ran on the full clip -- "
              "or when the baseline ran on a different device (CPU vs GPU SyncNet gives slightly different scores).", ""]
    lines += ["## 6. Visual inspection", "",
              f"Contact sheets of the 88x88 mouth crops (arms as rows, same frames): `comparison/contact_sheets/` "
              f"({ctx['n_sheets']} files). Face region side by side: `comparison/faces/` ({ctx['n_faces']}). "
              f"Side-by-side crop videos: `comparison/videos/` ({ctx['n_videos']} mp4 + gif).", "",
              "Notes from looking at them (fill in): lip shape preserved? texture invented? temporal shimmer? "
              "pasted-region seams?", ""]
    lines += ["## 7. Recommendation (automatic, rule of thumb -- confirm with the visuals)", ""]
    lines += [f"- **{r['tier']} / {r['model']}**: {r['verdict']} (median d_sync {r['d_sync_median']}, "
              f"d_words {r['d_words_kept_sum']}, flicker x{r['flicker_norm_ratio_median']})" for r in ctx["summary"]]
    lines += ["", ctx["low_tier_text"], ""]
    lines += ["## 8. Problems, assumptions, open questions", ""] + [f"- {x}" for x in ctx["notes"]] + [""]
    lines += ["## 9. Data integrity", ""]
    integ = ctx["integrity"]
    if integ is None:
        lines += ["Not checked in this run (`--skip-integrity`).", ""]
    elif "error" in integ:
        lines += [f"Could not check: {integ['error']}", ""]
    else:
        lines += [f"**{'OK -- nothing in the data folder changed' if integ['ok'] else 'FAILED -- see below'}.** "
                  f"Start snapshot {integ['start_taken_at']}, end {integ['end_taken_at']}, "
                  f"sha256 {'compared' if integ['full_hash'] else 'NOT compared (size + mtime only)'}; "
                  f"{integ['checked_files']} manifest files (reporter_clips.csv, phase2/*.csv) and "
                  f"{len(integ['samples'])} sampled source files re-hashed against step 02's record "
                  f"({'all equal' if integ['samples_ok'] else 'MISMATCH'}). Top-level entries removed: "
                  f"{integ['top_level_removed'] or 'none'}; changed: {integ['top_level_files_changed'] or 'none'}; "
                  f"added: {integ['top_level_added'] or 'none'}.", ""]
        if not integ["ok"]:
            lines += ["```", str({k: integ[k] for k in ('changed', 'missing')}), "```", ""]
    text = "\n".join(lines) + "\n"
    C.atomic_write_text(layout.report / "REPORT.md", text, overwrite=force)
    return text


# ------------------------------------------------------------------ main

def main() -> int:
    args = parse_args()
    layout, log = C.resolve_common(args, "05_report")
    report_md = layout.report / "REPORT.md"
    if report_md.exists() and not args.force:
        log.info(f"{report_md} exists; --force to regenerate comparison/ and report/")
        return C.EXIT_OK
    samples = C.read_csv(layout.samples_csv)
    arms = arm_names(layout)
    if args.dry_run:
        log.info(f"dry run: {len(samples)} samples, arms with Phase 2 output: {arms or 'none yet'}; "
                 f"would write {layout.comparison} and {report_md}")
        return C.EXIT_OK
    if not samples or "baseline" not in arms:
        raise FileNotFoundError("need samples.csv and phase2_baseline/ (run steps 02 and 04 first)")
    by_clip = {r["clip_file"]: r for r in samples}
    tiers = C.read_json(layout.tiers_json) if layout.tiers_json.exists() else None
    C.ensure_dir(layout.comparison)

    per_clip = []
    for a in arms:
        per_clip += per_clip_rows(layout, a, by_clip)
    word_conf = {a: L.word_confs(layout.arm_dir(a)) for a in arms}
    paired, words = paired_rows(per_clip, arms, word_conf)
    summary = summarize(paired, words, tiers)
    sr_models = sorted(d.name for d in layout.sr_root.iterdir() if d.is_dir() and not d.name.startswith("_")) \
        if layout.sr_root.is_dir() else []
    timing = timing_rows(layout, sr_models, tiers)

    fmt = lambda rows: [{k: L.r3(v) if isinstance(v, float) else v for k, v in r.items()} for r in rows]  # noqa: E731
    C.write_csv(layout.comparison / "per_clip.csv", PER_CLIP_FIELDS, fmt(per_clip), overwrite=args.force)
    if paired:
        C.write_csv(layout.comparison / "paired.csv", list(paired[0]), fmt(paired), overwrite=args.force)
    if summary:
        C.write_csv(layout.comparison / "summary_tier_model.csv", list(summary[0]), summary, overwrite=args.force)
    C.write_csv(layout.comparison / "words_paired.csv", ["model", "tier", "stem", "clip_id", "base_conf", "sr_conf",
                                                         "d_conf"], words, overwrite=args.force)
    if timing:
        C.write_csv(layout.comparison / "timing.csv", list(timing[0]), timing, overwrite=args.force)

    disc = Counter()
    for a in arms:
        for r in C.read_csv(layout.arm_dir(a) / "discarded.csv"):
            s = by_clip.get(r["source_clip"])
            if s:
                disc[(a, s["tier"], r["level"], r["reason"])] += 1
    discards_md = [{"arm": a, "tier": t, "level": lv, "reason": rs, "count": n}
                   for (a, t, lv, rs), n in sorted(disc.items())]
    C.write_csv(layout.comparison / "discard_reasons.csv", ["arm", "tier", "level", "reason", "count"], discards_md,
                overwrite=args.force)

    base = {r["stem"]: r for r in per_clip if r["arm"] == "baseline"}
    devices = sorted({t["device"] for t in timing})
    trimmed = any(str(s.get("trimmed_to_sec", "")).strip() not in ("", "0", "None") for s in samples)
    prod = []
    for s in samples:
        b = base.get(C.stem_of(s["clip_file"]))
        if not b:
            continue
        prod.append({"stem": C.stem_of(s["clip_file"])[:50], "tier": s["tier"], "prod_status": s.get("prod_status", ""),
                     "baseline_status": b["status"], "prod_syncnet": s.get("prod_syncnet_score", ""),
                     "baseline_syncnet": L.r3(b["syncnet_score"]), "prod_words_kept": s.get("prod_words_kept", ""),
                     "baseline_words_kept": b["words_kept"], "comparable": "no (trimmed copy)" if trimmed else "yes"})
    C.write_csv(layout.comparison / "baseline_vs_production.csv", list(prod[0]) if prod else ["stem"], prod,
                overwrite=args.force)

    strip_plot(paired, "d_sync", "SyncNet score change, SR - baseline", "d SyncNet score",
               layout.comparison / "delta_syncnet.png", args.force)
    strip_plot(paired, "d_words_kept", "Kept word clips change per clip, SR - baseline", "d words kept",
               layout.comparison / "delta_words_kept.png", args.force)
    strip_plot(paired, "d_good_ratio", "Tracking good-frame ratio change, SR - baseline", "d good-frame ratio",
               layout.comparison / "delta_good_ratio.png", args.force)
    strip_plot(paired, "flicker_norm_ratio", "Mouth-crop jitter, SR / baseline (normalised by sharpness)",
               "flicker ratio (1 = same)", layout.comparison / "flicker_ratio.png", args.force, ref=1.0)
    timing_plot(timing, layout.comparison / "timing.png", args.force)

    n_sheets = n_faces = n_videos = 0
    sr_samples = [s for s in samples if s["tier"] in ("low", "mid")]
    for s in sr_samples:
        stem = C.stem_of(s["clip_file"])
        try:
            if contact_sheet(layout, stem, s["tier"], arms, layout.comparison / "contact_sheets" /
                             f"{s['tier']}_{C.short_id(stem)}.png", args.force):
                n_sheets += 1
            if face_sheet(layout, s, arms, layout.comparison / "faces" / f"{s['tier']}_{C.short_id(stem)}.png",
                          args.force):
                n_faces += 1
        except Exception as exc:  # noqa: BLE001 -- a visual must not stop the report
            log.warning(f"visuals for {stem} failed: {exc!r}")
    C.write_csv(layout.comparison / "visuals_index.csv", ["file_id", "tier", "reporter", "clip_file"],
                [{"file_id": C.short_id(C.stem_of(s["clip_file"])), "tier": s["tier"], "reporter": s["reporter"],
                  "clip_file": s["clip_file"]} for s in sr_samples], overwrite=args.force)
    picks = []
    for t in ("low", "mid"):
        picks += [s for s in sr_samples if s["tier"] == t][: max(1, args.n_videos // 2)]
    for s in picks[:args.n_videos]:
        stem = C.stem_of(s["clip_file"])
        try:
            if crop_video(layout, stem, arms, layout.comparison / "videos" / f"{s['tier']}_{C.short_id(stem)}.mp4",
                          layout.comparison / "videos" / f"{s['tier']}_{C.short_id(stem)}.gif", args.force):
                n_videos += 1
        except Exception as exc:  # noqa: BLE001
            log.warning(f"video for {stem} failed: {exc!r}")

    status_file = latest(layout.sr_root.glob("_status_*.json")) if layout.sr_root.is_dir() else None
    status = {}
    for f in sorted(layout.sr_root.glob("_status_*.json")) if layout.sr_root.is_dir() else []:
        for m, st in C.read_json(f).get("models", {}).items():  # later runs override earlier ones
            if st.get("status") == "available" and m in status:
                continue
            status[m] = {**status.get(m, {}), **st}
    for m in sr_models:
        from highres_enhance.sanity import GATE_VERSION
        san = layout.sr_model(m) / f"_sanity_v{GATE_VERSION}.json"
        san = san if san.exists() else None
        if san:  # the current gate version's file wins over what a run's status recorded
            status.setdefault(m, {})["sanity"] = C.read_json(san)
        elif (status.get(m, {}).get("sanity") or {}).get("gate_version") != GATE_VERSION:
            status.get(m, {}).pop("sanity", None)
        runs = [r for r in C.read_csv(layout.sr_model(m) / "_runs.csv")]
        ok = {r["stem"] for r in runs if r["status"] == "ok"}
        failed = {r["stem"] for r in runs if r["status"] == "failed"} - ok
        status.setdefault(m, {}).update(clips_ok=len(ok), clips_failed=len(failed))
    cons_total = cons_ok = 0
    for m in sr_models:
        for meta in layout.sr_model(m).glob("*.json"):
            if meta.name.startswith("_"):
                continue
            cons_total += 1
            cons_ok += bool(C.read_json(meta).get("conservation", {}).get("ok"))

    counts = defaultdict(lambda: {"clips": 0, "reporters": set(), "seconds": 0.0})
    for s in samples:
        c = counts[s["tier"]]
        c["clips"] += 1
        c["reporters"].add(s["reporter"])
        c["seconds"] += float(s.get("local_duration_sec") or 0)
    sample_counts = [{"tier": t, "clips": counts[t]["clips"], "reporters": len(counts[t]["reporters"]),
                      "seconds": round(counts[t]["seconds"], 1)} for t in C.TIERS if t in counts]

    low = [r for r in summary if r["tier"] == "low"]
    mid_base = [p for p in per_clip if p["arm"] == "baseline" and p["tier"] == "mid"]
    low_base = [p for p in per_clip if p["arm"] == "baseline" and p["tier"] == "low"]
    secs = {s["clip_file"]: float(s.get("local_duration_sec") or 0) for s in samples}

    def wpm(rows):
        sec = sum(secs.get(next((k for k in secs if C.stem_of(k) == r["stem"]), ""), 0) for r in rows)
        return (sum(r["words_kept"] or 0 for r in rows) / (sec / 60)) if sec else float("nan")
    if low:
        best = max(low, key=lambda r: (r["sr_words_kept"], r["d_sync_median"] if r["d_sync_median"] != "" else -99))
        mid_w, low_w = wpm(mid_base), wpm(low_base)
        low_sr_w = (best["sr_words_kept"] / (sum(secs.get(next((k for k in secs if C.stem_of(k) == p["stem"]), ""), 0)
                                                 for p in paired if p["tier"] == "low" and p["model"] == best["model"]) / 60)
                    if best["n_pairs"] else float("nan"))
        low_text = (f"**Low tier: SR or drop?** Kept words per minute of video -- low tier baseline {L.r3(low_w)}, "
                    f"low tier with the best arm ({best['model']}) {L.r3(low_sr_w)}, mid tier baseline {L.r3(mid_w)}. "
                    + ("If SR does not bring the low tier close to the mid tier and the visuals show invented mouth "
                       "detail, dropping (or down-weighting) the low tier is the safer choice: it is "
                       f"{next((t['share_hours_pct'] for t in (tiers or {}).get('tiers', []) if t['tier'] == 'low'), '?')}% "
                       f"of the hours."))
    else:
        low_text = "Low tier: no paired SR results."

    notes = [
        "Thresholds come from Phase 2's measured mouth width (crop geometry), not from the README's 260 px rule of "
        "thumb; `--t-low/--t-high` override them.",
        "SR is applied to a static face region per clip (union of YuNet face boxes + 0.6 face sides); outside it the "
        "frame is bicubic x2. Phase 2 sees a x2 canvas: enough for the 88x88 crop in the low/mid tiers.",
        "Phase 2 run-time overrides (no file edited): decode cap raised for SR arms; track_clip wrapped to save "
        "diagnostics; manifests.PROJECT pointed at the out-root while writing; Phase 2 weight paths.",
        "The PSNR gate uses antialiased-bicubic downscaling (the standard BI protocol); area-downscale numbers are "
        "reported too. BasicVSR++ (REDS, BI-trained) loses to bicubic on area-downscaled input: it is sensitive to "
        "the degradation, and real YouTube low-res faces are not BI-degraded.",
        "SyncNet scores from a CPU run differ slightly from GPU scores; compare arms within one device only.",
    ]
    for m, s in status.items():
        if s.get("status") in ("unavailable", "load_failed", "sanity_failed", "sanity_error"):
            notes.append(f"`{m}` {s['status']}: {(s.get('reason') or 'did not beat bicubic in the PSNR gate')[:300]}")
    for a in arms:
        errs = C.read_csv(layout.arm_dir(a) / "_errors.csv")
        if errs:
            notes.append(f"Phase 2 arm `{a}`: {len(errs)} error row(s), see `{a}/_errors.csv`.")
    for m in sr_models:
        errs = C.read_csv(layout.sr_model(m) / "_errors.csv")
        if errs:
            notes.append(f"SR `{m}`: {len(errs)} error row(s) in `sr_clips/{m}/_errors.csv` (resolved ones included).")

    integrity = None
    if not args.skip_integrity:
        start_p = layout.report / "integrity_start.json"
        if not start_p.exists():
            integrity = {"error": f"{start_p} missing (run `integrity_check.py snapshot` before step 01)"}
        else:
            start = C.read_json(start_p)
            end = C.integrity_snapshot(args.data_dir, list(start["files"]),
                                       full_hash=start["full_hash"] and not args.integrity_quick, logger=log,
                                       hash_max_mb=start.get("hash_max_mb"))
            integrity = C.integrity_compare(start, end)
            sample_checks = []
            for s in samples:
                for rel, key in ((s["clip_file"], "source_sha256"), (s["transcript_json"], "transcript_sha256")):
                    p = C.data_path(args.data_dir, rel)
                    now = C.with_retries(lambda: C.sha256_file(p), f"hash {rel}", logger=log) if p.exists() else None
                    sample_checks.append({"file": rel, "ok": now == s.get(key)})
            integrity.update(samples=sample_checks, samples_ok=all(x["ok"] for x in sample_checks),
                             start_taken_at=start["taken_at"], end_taken_at=end["taken_at"], full_hash=end["full_hash"])
            integrity["ok"] = integrity["ok"] and integrity["samples_ok"]
            C.atomic_write_json(layout.report / f"integrity_end_{time.strftime('%Y%m%d-%H%M%S')}.json",
                                {"snapshot": end, "comparison": integrity})
            log.info(f"integrity: {'OK' if integrity['ok'] else 'FAILED'}")

    ctx = {"tiers": tiers, "status": status, "timing": timing, "summary": summary, "trimmed": trimmed,
           "sample_counts": sample_counts, "conservation_ok": cons_ok, "conservation_total": cons_total,
           "discards_md": discards_md, "prod": prod, "n_sheets": n_sheets, "n_faces": n_faces, "n_videos": n_videos,
           "low_tier_text": low_text, "notes": notes, "integrity": integrity, "status_file": status_file}
    write_report(layout, ctx, args.force)
    for r in summary:
        log.info(f"{r['tier']:<4} {r['model']:<22} n={r['n_pairs']:<3} d_sync={r['d_sync_median']} "
                 f"d_words={r['d_words_kept_sum']} flicker={r['flicker_norm_ratio_median']} -> {r['verdict']}")
    log.info(f"wrote {report_md} (devices: {devices or '-'})")
    return C.EXIT_OK if (integrity is None or integrity.get("ok", True)) else 1


if __name__ == "__main__":
    C.main_wrapper(main)
