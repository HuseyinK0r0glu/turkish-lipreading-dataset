"""Step 02: pick N clips per tier, spread over reporters, and copy them locally.

    python 02_sample_clips.py --out-root ~/sr_pilot/phase2_sr_test --per-tier 25
    python 02_sample_clips.py --per-tier 2 --max-seconds 3      # CPU smoke test: 3 s copies

Selection is deterministic (--seed): candidates are grouped by reporter, each group
shuffled, and reporters are taken round-robin, so no reporter fills a tier while
others have clips. A candidate must be >= --min-duration (2 s, Phase 1's floor) and
<= --max-duration long (diffusion SR on minute-long clips would take hours each), have
a non-empty transcript with at least one word, and not belong to --exclude-reporters.

The chosen clip + transcript are COPIED (read only) into <out-root>/samples/clips and
samples/transcripts; every later step reads only those copies. With --max-seconds the
copy keeps the first N seconds (stream copy, no re-encode) and the transcript keeps the
words that end inside it -- the same trimmed copy is every arm's input, so comparisons
stay paired. Resumable: the selection is written first (selection.csv) and reused;
copies that already exist are verified and skipped. samples.csv is written last.
"""
import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # scripts/phase2

from highres_enhance import common as C  # noqa: E402
from highres_enhance.tiering import load_manifest, read_data_csv, thresholds_for  # noqa: E402

SELECTION_FIELDS = ["tier", "reporter", "clip_file", "transcript_json", "source_video", "source_url",
                    "face_height_px", "duration_sec", "n_words"]
SAMPLE_FIELDS = SELECTION_FIELDS + [
    "channel", "local_clip", "local_transcript", "source_sha256", "transcript_sha256", "trimmed_to_sec",
    "local_duration_sec", "local_n_words", "prod_status", "prod_syncnet_score", "prod_syncnet_offset",
    "prod_n_frames", "prod_good_frames", "prod_words_total", "prod_words_kept"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    C.add_common_args(p)
    p.add_argument("--per-tier", type=int, default=25)
    p.add_argument("--tiers", nargs="+", default=list(C.TIERS), choices=C.TIERS)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--min-duration", type=float, default=2.0)
    p.add_argument("--max-duration", type=float, default=20.0)
    p.add_argument("--max-seconds", type=float, default=None,
                   help="keep only the first N seconds of each copied clip (CPU smoke tests)")
    p.add_argument("--exclude-reporters", nargs="*", default=["selcuk_tepeli"])
    p.add_argument("--t-low", type=float, help="only if step 01 has not run")
    p.add_argument("--t-high", type=float, help="only if step 01 has not run")
    return p.parse_args()


def transcript_words(path: Path, log) -> int:
    data = C.with_retries(lambda: json.loads(path.read_text(encoding="utf-8")), f"read {path}", logger=log)
    return sum(len(s.get("words", [])) for s in data.get("segments", []))


def select(rows, args, t_low, t_high, log):
    cands = defaultdict(lambda: defaultdict(list))
    skipped = defaultdict(int)
    for r in rows:
        if r["reporter"] in args.exclude_reporters:
            skipped["excluded_reporter"] += 1
            continue
        if r["_fh"] is None:
            skipped["no_face_height"] += 1
            continue
        if r["_dur"] < args.min_duration:
            skipped["too_short"] += 1
            continue
        if r["_dur"] > args.max_duration:
            skipped["too_long"] += 1
            continue
        if not (r.get("transcript_text") or "").strip():
            skipped["empty_transcript_text"] += 1
            continue
        cands[C.assign_tier(r["_fh"], t_low, t_high)][r["reporter"]].append(r)
    log.info(f"candidates per tier: { {t: sum(len(v) for v in cands[t].values()) for t in C.TIERS} }; "
             f"filtered out: {dict(skipped)}")
    chosen = []
    for tier in args.tiers:
        rng = random.Random(f"{args.seed}-{tier}")
        reps = sorted(cands[tier])
        rng.shuffle(reps)
        queues = {}
        for rep in reps:
            lst = sorted(cands[tier][rep], key=lambda r: r["clip_file"])
            rng.shuffle(lst)
            queues[rep] = lst
        picked = []
        while len(picked) < args.per_tier and any(queues.values()):
            for rep in reps:
                if len(picked) >= args.per_tier:
                    break
                while queues[rep]:
                    r = queues[rep].pop(0)
                    clip = C.data_path(args.data_dir, r["clip_file"])
                    tr = C.data_path(args.data_dir, r["transcript_json"])
                    if not clip.exists() or not tr.exists():
                        log.warning(f"skip {r['clip_file']}: clip or transcript file missing")
                        continue
                    n = transcript_words(tr, log)
                    if n == 0:
                        continue
                    picked.append(dict(r, tier=tier, n_words=n))
                    break
        by_rep = defaultdict(int)
        for r in picked:
            by_rep[r["reporter"]] += 1
        log.info(f"tier {tier}: {len(picked)}/{args.per_tier} clips from {len(by_rep)} reporters {dict(by_rep)}")
        if len(picked) < args.per_tier:
            log.warning(f"tier {tier}: only {len(picked)} usable candidates")
        chosen += picked
    return chosen


def trim_transcript(data: dict, max_sec: float) -> dict:
    segs = []
    for s in data.get("segments", []):
        words = [w for w in s.get("words", []) if float(w["end_sec"]) <= max_sec]
        if not words:
            continue
        segs.append(dict(s, words=words, end_sec=min(float(s["end_sec"]), max_sec),
                         text=" ".join(w["surface_form"] for w in words)))
    return dict(data, segments=segs, trimmed_to_sec=max_sec)


def copy_sample(r, args, layout, log) -> dict:
    from highres_enhance import video as V
    src = C.data_path(args.data_dir, r["clip_file"])
    tr_src = C.data_path(args.data_dir, r["transcript_json"])
    stem = C.stem_of(r["clip_file"])
    dst = layout.sample_clips / f"{stem}.mp4"
    tr_dst = layout.sample_transcripts / f"{stem}.json"
    src_sha = C.with_retries(lambda: C.sha256_file(src), f"hash {src}", logger=log)
    tr_raw = C.with_retries(lambda: tr_src.read_bytes(), f"read {tr_src}", logger=log)
    tr_sha = hashlib.sha256(tr_raw).hexdigest()
    trimmed = ""
    if args.max_seconds:
        if not dst.exists():
            # Re-encoded, not stream-copied: a stream-copy cut keeps reordered B-frames with
            # timestamps past the cut, so its timeline is not uniform. Video is lossless (qp 0)
            # at the source's constant rate; this trimmed copy is every arm's baseline.
            fps = V.probe(src, count=False).fps_str

            def cut():
                with C.atomic_output(dst) as tmp:
                    C.run_cmd([C.find_tool("ffmpeg"), "-v", "error", "-nostdin", "-y", "-i", src, "-t",
                               f"{args.max_seconds:.3f}", "-map", "0:v:0", "-map", "0:a:0?", "-c:v", "libx264",
                               "-qp", "0", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-fps_mode", "cfr",
                               "-r", fps, "-c:a", "aac", "-b:a", "192k", tmp], timeout=1200)
            C.with_retries(cut, f"trim {src}", logger=log)
        info = V.probe(dst)
        trimmed = args.max_seconds
        data = trim_transcript(json.loads(tr_raw.decode("utf-8")), info.duration)
        if not tr_dst.exists():
            C.atomic_write_json(tr_dst, data)
        local_dur = info.duration
    else:
        if dst.exists():
            if C.sha256_file(dst) != src_sha:
                raise RuntimeError(f"{dst} exists but differs from its source; inspect it (not overwriting)")
        else:
            C.copy_file_atomic(src, dst, logger=log)
        if not tr_dst.exists():
            C.atomic_write_bytes(tr_dst, tr_raw)
        local_dur = V.probe(dst).duration
    local = C.read_json(tr_dst)
    return dict(r, local_clip=C.posix_rel(dst, layout.out_root), local_transcript=C.posix_rel(tr_dst, layout.out_root),
                source_sha256=src_sha, transcript_sha256=tr_sha, trimmed_to_sec=trimmed,
                local_duration_sec=round(local_dur, 3),
                local_n_words=sum(len(s.get("words", [])) for s in local.get("segments", [])))


def main() -> int:
    args = parse_args()
    layout, log = C.resolve_common(args, "02_sample")
    args.data_dir = Path(C.norm(args.data_dir))
    if layout.samples_csv.exists():
        rows = C.read_csv(layout.samples_csv)
        missing = [r for r in rows if not (layout.out_root / r["local_clip"]).exists()]
        log.info(f"already done: {layout.samples_csv} ({len(rows)} clips, {len(missing)} local copies missing)")
        if missing:
            log.error("local copies are missing; restore them or use a new --out-root")
            return C.EXIT_FATAL
        return C.EXIT_OK
    sel_path = layout.samples / "selection.csv"
    if sel_path.exists():
        chosen = C.read_csv(sel_path)
        log.info(f"reusing {sel_path} ({len(chosen)} clips)")
        meta = C.read_json(layout.samples / "selection_meta.json")
        if args.max_seconds != meta.get("max_seconds"):
            raise ValueError(f"--max-seconds {args.max_seconds} differs from the earlier selection "
                             f"({meta.get('max_seconds')}); use a new --out-root")
    else:
        rows, _ = load_manifest(args.data_dir, log)
        t_low, t_high, src = thresholds_for(args, layout, log, rows)
        log.info(f"thresholds T_low={t_low:g} T_high={t_high:g} ({src})")
        chosen = select(rows, args, t_low, t_high, log)
        if args.dry_run:
            for r in chosen:
                log.info(f"  would copy [{r['tier']}] {r['clip_file']} ({r['_dur']:.1f}s, face {r['_fh']:g}px)")
            log.info("dry run: nothing written")
            return C.EXIT_OK
        C.write_csv(sel_path, SELECTION_FIELDS, chosen)
        C.atomic_write_json(layout.samples / "selection_meta.json", {
            "seed": args.seed, "per_tier": args.per_tier, "tiers": args.tiers, "t_low": t_low, "t_high": t_high,
            "min_duration": args.min_duration, "max_duration": args.max_duration,
            "max_seconds": args.max_seconds, "exclude_reporters": args.exclude_reporters})
    if args.dry_run:
        log.info("dry run: would copy the clips listed in selection.csv")
        return C.EXIT_OK

    prod = {r["source_clip"]: r for r in read_data_csv(args.data_dir / "phase2" / "face_track_report.csv", log)}
    sync = {r["source_clip"]: r for r in read_data_csv(args.data_dir / "phase2" / "syncnet_scores.csv", log)}
    out, failed = [], 0
    for i, r in enumerate(chosen, 1):
        try:
            row = C.with_retries(lambda: copy_sample(r, args, layout, log), f"copy {r['clip_file']}", logger=log,
                                 attempts=3)
        except Exception as exc:  # noqa: BLE001 -- one bad clip must not stop the step
            failed += 1
            log.error(f"[{i}/{len(chosen)}] FAILED {r['clip_file']}: {exc!r}")
            continue
        p, s = prod.get(r["clip_file"], {}), sync.get(r["clip_file"], {})
        row.update(channel=p.get("channel", ""), prod_status=p.get("status", ""),
                   prod_syncnet_score=s.get("syncnet_score", ""), prod_syncnet_offset=s.get("syncnet_offset", ""),
                   prod_n_frames=p.get("n_frames", ""), prod_good_frames=p.get("good_frames", ""),
                   prod_words_total=p.get("words_total", ""), prod_words_kept=p.get("words_kept", ""))
        out.append(row)
        log.info(f"[{i}/{len(chosen)}] {row['tier']:<4} {row['reporter']:<20} {row['local_duration_sec']:6.1f}s "
                 f"{row['local_n_words']:3d} words  {C.stem_of(row['clip_file'])}")
    if failed:
        log.error(f"{failed} clip(s) failed to copy; rerun to retry (samples.csv not written yet)")
        return C.EXIT_PARTIAL
    C.write_csv(layout.samples_csv, SAMPLE_FIELDS, out)
    log.info(f"wrote {layout.samples_csv} ({len(out)} clips)")
    return C.EXIT_OK


if __name__ == "__main__":
    C.main_wrapper(main)
