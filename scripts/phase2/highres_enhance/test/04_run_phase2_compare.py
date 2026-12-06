"""Step 04: run Phase 2 on the original clips (baseline) and on every SR clip.

    <repo .venv python> 04_run_phase2_compare.py --out-root <out> --device cuda
    <repo .venv python> 04_run_phase2_compare.py --device cpu --arms baseline bicubic

Runs in the REPO's uv environment (MediaPipe, SyncNet, Phase 2 code). For each arm it
calls Phase 2's own worker, scripts/phase2/source_clip.process, and writes Phase 2's own
five CSVs plus crops under
  <out>/phase2_baseline/            original local copies, decode cap 1080 (as production)
  <out>/phase2_sr/<model>/          SR canvases, decode cap raised to the canvas height
together with diag/<stem>.npz (per-frame track, crops and SyncNet confidence for every
clip, also failed ones) and _inputs.csv (what each run was fed). Every arm uses the SAME
original transcript; an SR clip is only used if step 03 verified that it keeps the
original's frame count, frame rate, duration and bit-identical audio -- this step checks
that record again (and re-probes the file) before running.

Resumable exactly like Phase 2 (a clip is done once its face_track_report row exists);
one clip's failure is logged to <arm>/_errors.csv and the run continues. See
phase2_harness.py for the three run-time overrides; no Phase 2 file is modified.
"""
import argparse
import multiprocessing as mp
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # scripts/phase2

from highres_enhance import common as C  # noqa: E402

INPUT_FIELDS = ["arm", "source_clip", "clip_path", "transcript_path", "transcript_sha256", "decode_max_height",
                "sr_conservation_ok", "sr_audio_md5", "n_frames"]
BASELINE_MAX_HEIGHT = 1080


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_common_args(p)
    p.add_argument("--device", default="cuda", help="cuda, cuda:N or cpu (cpu only for tests)")
    p.add_argument("--arms", nargs="+", help="default: baseline + every model with SR clips in sr_clips/")
    p.add_argument("--weights-dir", type=Path, default=C.DEFAULT_WEIGHTS_DIR,
                   help="Phase 2 weights fallback (<weights-dir>/phase2) when <repo>/models lacks them")
    p.add_argument("--workers", type=int, default=1, help="parallel clips (each loads MediaPipe + SyncNet)")
    p.add_argument("--limit", type=int, help="at most N clips per arm (tests)")
    return p.parse_args()


def discover_arms(layout, samples):
    arms = {"baseline": []}
    for r in samples:
        arms["baseline"].append((r, layout.out_root / r["local_clip"], None))
    if layout.sr_root.is_dir():
        for d in sorted(layout.sr_root.iterdir()):
            if not d.is_dir() or d.name.startswith("_"):
                continue
            items = []
            for r in samples:
                stem = C.stem_of(r["clip_file"])
                mp4, meta = d / f"{stem}.mp4", d / f"{stem}.json"
                if mp4.exists() and meta.exists():
                    items.append((r, mp4, meta))
            if items:
                arms[d.name] = items
    return arms


def make_job(layout, arm, row, clip_path, meta_path, args):
    from highres_enhance import video as V
    from highres_enhance.phase2_harness import ArmJob
    stem = C.stem_of(row["clip_file"])
    arm_dir = layout.arm_dir(arm)
    transcript = layout.out_root / row["local_transcript"]
    info = V.probe(clip_path, count=meta_path is not None)
    sr_ok, md5 = "", ""
    if meta_path is not None:
        meta = C.read_json(meta_path)
        cons = meta.get("conservation", {})
        if not cons.get("ok"):
            raise RuntimeError(f"{clip_path}: step 03 did not verify frame/audio conservation; not using it")
        orig = V.probe(layout.out_root / row["local_clip"])
        if info.n_frames != orig.n_frames or V.fps_fraction(info) != V.fps_fraction(orig):
            raise RuntimeError(f"{clip_path}: {info.n_frames} frames @ {info.fps_str} != original "
                               f"{orig.n_frames} @ {orig.fps_str}")
        sr_ok, md5 = True, cons.get("audio_md5", "")
        max_h = info.height
    else:
        max_h = BASELINE_MAX_HEIGHT
    job = ArmJob(arm=arm, source_clip=row["clip_file"], clip_path=str(clip_path), transcript_path=str(transcript),
                 npz_path=str(arm_dir / "lip_crops" / row["reporter"] / f"{C.short_id(stem)}.npz"),
                 diag_path=str(arm_dir / "diag" / f"{C.short_id(stem)}.npz"), device=args.device, max_height=max_h,
                 weights_dir=str(Path(args.weights_dir).expanduser()))
    for pth in (job.npz_path, job.diag_path):
        C.guard().check(pth)
    inputs = {"arm": arm, "source_clip": row["clip_file"], "clip_path": C.posix_rel(clip_path, layout.out_root),
              "transcript_path": C.posix_rel(transcript, layout.out_root),
              "transcript_sha256": C.sha256_file(transcript), "decode_max_height": max_h,
              "sr_conservation_ok": sr_ok, "sr_audio_md5": md5, "n_frames": info.n_frames}
    return job, inputs


def main() -> int:
    args = parse_args()
    layout, log = C.resolve_common(args, "04_phase2")
    from highres_enhance import phase2_harness as H
    C.find_tool("ffmpeg")
    C.find_tool("ffprobe")
    C.require_device(args.device)
    H.install_overrides(Path(args.weights_dir).expanduser())  # fail fast on missing Phase 2 weights
    samples = C.read_csv(layout.samples_csv)
    if not samples:
        if args.dry_run:
            log.info(f"dry run: {layout.samples_csv} does not exist yet (step 02); nothing to plan")
            return C.EXIT_OK
        raise FileNotFoundError(f"{layout.samples_csv} not found: run 02_sample_clips.py first")
    arms = discover_arms(layout, samples)
    if args.arms:
        unknown = [a for a in args.arms if a not in arms]
        if unknown:
            raise ValueError(f"--arms {unknown}: no SR clips for them in {layout.sr_root}")
        arms = {a: arms[a] for a in args.arms}

    plan = []
    for arm, items in arms.items():
        arm_dir = layout.arm_dir(arm)
        done = H.done_clips(arm_dir) if arm_dir.exists() else set()
        pending = [it for it in items if it[0]["clip_file"] not in done]
        if args.limit:
            pending = pending[:args.limit]
        secs = sum(float(r["local_duration_sec"]) for r, _, _ in pending)
        log.info(f"arm {arm:<22} {len(items):3d} clips, {len(items) - len(pending) if not args.limit else len(done)} "
                 f"done, {len(pending)} to run ({secs:.1f} s of video) -> {arm_dir}")
        plan.append((arm, pending))
    if args.dry_run:
        log.info("dry run: nothing written")
        return C.EXIT_OK

    failures, t0 = 0, time.time()
    total_sec = sum(float(r["local_duration_sec"]) for _, pend in plan for r, _, _ in pend) or 1.0
    done_sec = 0.0
    for arm, pending in plan:
        arm_dir = layout.arm_dir(arm)
        removed = H.prepare_arm_dir(arm_dir)
        if removed:
            log.warning(f"[{arm}] removed {removed} rows of a clip that did not finish last time")
        C.atomic_write_json(arm_dir / f"_arm_{time.strftime('%Y%m%d-%H%M%S')}.json", {
            "arm": arm, "device": args.device,
            "decode_max_height": "canvas height" if arm != "baseline" else BASELINE_MAX_HEIGHT,
            "overrides": ["video_io.ANALYSIS_MAX_HEIGHT per arm", "source_clip.track_clip wrapped (diag capture)",
                          "manifests.PROJECT = out-root during write_result", "landmarks/syncnet MODEL_PATH"]})
        jobs = []
        for row, clip_path, meta_path in pending:
            try:
                job, inputs = make_job(layout, arm, row, clip_path, meta_path, args)
            except Exception as exc:  # noqa: BLE001
                failures += 1
                log.error(f"[{arm}] cannot use {row['clip_file']}: {exc!r}")
                H.log_error(arm_dir, arm, row["clip_file"], exc)
                continue
            C.append_csv(arm_dir / "_inputs.csv", INPUT_FIELDS, [inputs])
            jobs.append((row, job))

        def handle(row, job, out=None, exc=None):
            nonlocal failures, done_sec
            if exc is not None:
                failures += 1
                log.error(f"[{arm}] FAILED {row['clip_file']}: {exc!r}")
                H.log_error(arm_dir, arm, row["clip_file"], exc)
                return
            H.write_outputs(layout, arm_dir, row, job, out)
            res = out["result"]
            done_sec += float(row["local_duration_sec"])
            rate = done_sec / max(time.time() - t0, 1e-6)
            sync = (res.get("sync") or {}).get("syncnet_score", "-")
            tr = res.get("track") or {}
            log.info(f"[{arm}] {res['status']:<10} sync={sync} good {tr.get('good_frames', '-')}/{tr.get('n_frames', '-')} "
                     f"words {len(res['words'])}/{res['n_words']} sents {len(res['sentences'])} {res.get('seconds')}s "
                     f"ETA {C.fmt_hms((total_sec - done_sec) / max(rate, 1e-9))}  {C.stem_of(row['clip_file'])}")

        if args.workers <= 1:
            for row, job in jobs:
                try:
                    out = H.run_job(job)
                except Exception as exc:  # noqa: BLE001 -- one clip must not stop the run
                    handle(row, job, exc=exc)
                    continue
                handle(row, job, out)
        else:
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
                futs = {pool.submit(H.run_job, job): (row, job) for row, job in jobs}
                while futs:
                    finished, _ = wait(futs, return_when=FIRST_COMPLETED)
                    for f in finished:
                        row, job = futs.pop(f)
                        try:
                            out = f.result()
                        except Exception as exc:  # noqa: BLE001
                            handle(row, job, exc=exc)
                            continue
                        handle(row, job, out)
    log.info(f"finished in {C.fmt_hms(time.time() - t0)}; {failures} failure(s)")
    return C.EXIT_PARTIAL if failures else C.EXIT_OK


if __name__ == "__main__":
    C.main_wrapper(main)
