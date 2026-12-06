"""Step 03: super-resolve the sampled low/mid-tier clips with each model.

    python 03_run_sr.py --out-root <out> --device cuda                       # all default models
    python 03_run_sr.py --models bicubic realesr_general_x4v3 basicvsrpp --device cpu --limit 1
    python 03_run_sr.py --models seedvr2 --seedvr2-repo C:\\sr\\seedvr2 --seedvr2-python C:\\sr\\seedvr2\\.venv\\Scripts\\python.exe
    python 03_run_sr.py --sanity-only                                         # PSNR gate only

For every (model, clip) it writes <out>/sr_clips/<model>/<stem>.mp4 -- the Phase-2-ready
x2 canvas with the original audio -- plus <stem>.json (timing, VRAM, ROI, the conservation
check) and, unless --no-native-roi, roi_native/<stem>.mp4 (the face region at the model's
native scale). Per-clip rows go to sr_clips/<model>/_runs.csv, failures to _errors.csv.

Order of checks, before any clip is touched:
  1. --device: CUDA asked for but absent -> error (no CPU fallback).
  2. preflight per model: weights present + sha256, packages / external install present,
     GPU-only model on CPU -> error. Any failure stops the step (exit 2) unless
     --skip-unavailable, in which case the model is recorded as unavailable.
  3. PSNR gate per model (sanity.py): must beat bicubic on a downscaled sharp face,
     else the model is recorded as failed and skipped (--ignore-sanity-fail to run anyway).
Resumable: finished clips (mp4 + json) are skipped; one clip's failure is logged and
the run goes on. The high tier is never super-resolved.
"""
import argparse
import platform
import shutil
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # scripts/phase2

from highres_enhance import common as C  # noqa: E402

RUN_FIELDS = ["time", "model", "tier", "reporter", "stem", "status", "n_frames", "duration_sec", "roi_w",
              "roi_h", "native_scale", "sr_seconds", "total_seconds", "sec_per_frame_sr", "sec_per_frame_total",
              "realtime_factor_total", "peak_vram_torch_mb", "peak_vram_smi_mb", "device", "error"]
ERROR_FIELDS = ["time", "model", "stem", "error"]


def parse_args():
    from highres_enhance.sr_models import DEFAULT_MODELS, MODELS
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_common_args(p)
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS, choices=sorted(MODELS))
    p.add_argument("--model-tiers", nargs="*", default=[], metavar="MODEL=TIER[,TIER]",
                   help="override which tiers a model is applied to, e.g. seedvr2=low,mid")
    p.add_argument("--tiers", nargs="+", default=["low", "mid"], choices=["low", "mid"])
    p.add_argument("--device", default="cuda", help="cuda, cuda:N or cpu (cpu only for tests)")
    p.add_argument("--weights-dir", type=Path, default=C.DEFAULT_WEIGHTS_DIR)
    p.add_argument("--phase2-scale", type=int, default=2, choices=[1, 2, 4],
                   help="scale of the canvas Phase 2 decodes (default 2, see sr_pipeline.py)")
    p.add_argument("--crf", type=int, default=12)
    p.add_argument("--preset", default="fast")
    p.add_argument("--no-native-roi", action="store_true", help="do not save the native-scale face region")
    p.add_argument("--tile", type=int, default=0, help="tile size for Real-ESRGAN models (0 = off)")
    p.add_argument("--no-half", action="store_true", help="fp32 for Real-ESRGAN models on CUDA")
    p.add_argument("--bvsr-window", type=int, default=40)
    p.add_argument("--bvsr-context", type=int, default=8)
    p.add_argument("--seedvr2-repo", type=Path, help="or env HRE_SEEDVR2_REPO")
    p.add_argument("--seedvr2-python", type=Path, help="or env HRE_SEEDVR2_PYTHON")
    p.add_argument("--seedvr2-model", default="seedvr2_ema_3b_fp8_e4m3fn.safetensors")
    p.add_argument("--seedvr2-scale", type=int, default=2, choices=[2, 4])
    p.add_argument("--seedvr2-batch", type=int, default=21, help="frames per batch, 4n+1")
    p.add_argument("--seedvr2-extra", default="",
                   help='extra SeedVR2 CLI flags; use the = form: --seedvr2-extra="--blocks_to_swap 16 --vae_decode_tiled"')
    p.add_argument("--flashvsr-repo", type=Path, help="or env HRE_FLASHVSR_REPO")
    p.add_argument("--flashvsr-python", type=Path, help="or env HRE_FLASHVSR_PYTHON")
    p.add_argument("--external-timeout", type=int, default=4 * 3600, help="seconds per clip for SeedVR2/FlashVSR")
    p.add_argument("--skip-unavailable", action="store_true",
                   help="record unavailable models and continue with the rest instead of stopping")
    p.add_argument("--ignore-sanity-fail", action="store_true",
                   help="run a model even if it does not beat bicubic in the PSNR gate (recorded)")
    p.add_argument("--sanity-only", action="store_true", help="run the PSNR gate and stop")
    p.add_argument("--limit", type=int, help="at most N clips per model (tests)")
    p.add_argument("--no-full-hash", action="store_true", help="skip the sha256 check of weight files")
    p.add_argument("--keep-scratch", action="store_true", help="keep the temp folder (debugging)")
    return p.parse_args()


def make_cfg(args):
    from highres_enhance.sr_models import SRConfig
    return SRConfig(
        weights_dir=Path(args.weights_dir).expanduser(), tile=args.tile, half=not args.no_half,
        bvsr_window=args.bvsr_window, bvsr_context=args.bvsr_context,
        seedvr2_repo=args.seedvr2_repo, seedvr2_python=args.seedvr2_python, seedvr2_model=args.seedvr2_model,
        seedvr2_scale=args.seedvr2_scale, seedvr2_batch=args.seedvr2_batch, seedvr2_extra=args.seedvr2_extra.split(),
        flashvsr_repo=args.flashvsr_repo, flashvsr_python=args.flashvsr_python,
        external_timeout=args.external_timeout, full_hash=not args.no_full_hash)


def model_tiers(args):
    from highres_enhance.sr_models import DEFAULT_MODEL_TIERS
    tiers = {m: tuple(DEFAULT_MODEL_TIERS.get(m, ("low", "mid"))) for m in args.models}
    for spec in args.model_tiers:
        if "=" not in spec:
            raise ValueError(f"--model-tiers expects MODEL=TIER[,TIER], got {spec!r}")
        m, t = spec.split("=", 1)
        bad = [x for x in t.split(",") if x not in ("low", "mid")]
        if m not in tiers or bad:
            raise ValueError(f"--model-tiers {spec!r}: unknown model or tier (SR applies to low/mid only)")
        tiers[m] = tuple(t.split(","))
    return {m: tuple(t for t in ts if t in args.tiers) for m, ts in tiers.items()}


def env_info(device):
    import torch
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "torch": torch.__version__,
            "device": device}
    if device.startswith("cuda"):
        idx = int(device.split(":")[1]) if ":" in device else 0
        props = torch.cuda.get_device_properties(idx)
        info.update(gpu=props.name, vram_total_mb=round(props.total_memory / 2**20))
    return info


def get_roi(layout, row, log):
    from highres_enhance import roi as R
    from highres_enhance import video as V
    stem = C.stem_of(row["clip_file"])
    path = layout.roi_dir / f"{C.short_id(stem)}.json"
    if path.exists():
        return C.read_json(path)
    clip = layout.out_root / row["local_clip"]
    roi = R.detect_roi(clip, V.probe(clip))
    if roi.get("warning"):
        log.warning(f"ROI {stem}: {roi['warning']}")
    C.atomic_write_json(path, roi)
    return roi


def sanity_sequence(layout, samples, log):
    """13 frames of the sharpest face available (largest high-tier face), else synthetic."""
    import cv2
    from highres_enhance import roi as R
    from highres_enhance import sanity as S
    from highres_enhance import video as V
    high = sorted([r for r in samples if r["tier"] == "high"], key=lambda r: -float(r["face_height_px"]))
    for r in high:
        clip = layout.out_root / r["local_clip"]
        info = V.probe(clip)
        frames = []
        for k, f in enumerate(V.iter_frames(clip, info.width, info.height)):
            frames.append(f)
            if len(frames) == 13:
                break
        faces = [f for f in R.detect_faces(frames[len(frames) // 2]) if R.is_on_set(f, info.height)]
        if len(frames) < 13 or not faces:
            continue
        x, y, w, h = faces[0][1:]
        side = int(min(1.6 * max(w, h), info.width, info.height))
        cx, cy = x + w / 2, y + h / 2
        x0 = int(max(0, min(info.width - side, cx - side / 2)))
        y0 = int(max(0, min(info.height - side, cy - side / 2)))
        seq = [cv2.resize(f[y0:y0 + side, x0:x0 + side], (384, 384), interpolation=cv2.INTER_AREA) for f in frames]
        return seq, f"{C.stem_of(r['clip_file'])} (face {r['face_height_px']} px, 13 frames, crop {side}px -> 384px)"
    log.warning("no high-tier face available for the PSNR gate: using a synthetic pattern")
    return S.synthetic_sequence(13, 384), "synthetic pattern (no high-tier sample with a detectable face)"


def run_sanity(backend, model_dir, seq, seq_desc, scratch, args, log):
    import cv2
    from highres_enhance import sanity as S
    cached = model_dir / f"_sanity_v{S.GATE_VERSION}.json"
    if cached.exists():
        res = C.read_json(cached)
        log.info(f"[{backend.name}] PSNR gate (cached {cached.name}): model {res['psnr_model']} dB vs "
                 f"bicubic {res['psnr_bicubic']} dB -> {'PASS' if res['passed'] else 'FAIL'}")
        return res
    wd = scratch / f"sanity_{backend.name}"
    C.ensure_dir(wd)
    t0 = time.perf_counter()
    res = S.run_sanity(backend, seq, wd)
    res["seconds"] = round(time.perf_counter() - t0, 2)
    res["sequence"] = seq_desc
    preview = res.pop("_preview")
    C.atomic_write_json(cached, res)
    with C.atomic_output(model_dir / f"_sanity_v{S.GATE_VERSION}.png") as tmp:
        cv2.imwrite(str(tmp), cv2.cvtColor(preview, cv2.COLOR_RGB2BGR))
    log.info(f"[{backend.name}] PSNR gate (BI x{res['scale']}): model {res['psnr_model']} dB vs bicubic "
             f"{res['psnr_bicubic']} dB ({res['delta_db']:+.2f}) -> {'PASS' if res['passed'] else 'FAIL'}; "
             f"area-downscale info: {res['area_delta_db']:+.2f} dB; {res['seconds']}s")
    return res


def main() -> int:
    args = parse_args()
    layout, log = C.resolve_common(args, "03_sr")
    from highres_enhance.sr_models import ModelUnavailable, make_backend
    C.find_tool("ffmpeg")
    C.find_tool("ffprobe")
    try:
        C.require_device(args.device)
    except C.DeviceError as exc:
        log.error(str(exc))
        return C.EXIT_FATAL
    cfg = make_cfg(args)
    tiers = model_tiers(args)
    samples = C.read_csv(layout.samples_csv)
    if not samples and not args.dry_run:
        raise FileNotFoundError(f"{layout.samples_csv} not found: run 02_sample_clips.py first")

    # ---- preflight
    backends, status = {}, {}
    for m in args.models:
        try:
            b = make_backend(m, cfg)
            b.check_available()
            b.check_device(args.device)
            backends[m] = b
            status[m] = {"status": "available", **b.describe(), "tiers": list(tiers[m])}
            log.info(f"preflight {m:<22} OK   (x{b.native_scale}, {b.kind}, tiers {','.join(tiers[m]) or '-'})")
        except (ModelUnavailable, C.DeviceError, ValueError) as exc:
            status[m] = {"status": "unavailable", "reason": str(exc)}
            log.error(f"preflight {m:<22} UNAVAILABLE: {exc}")
    unavailable = [m for m, s in status.items() if s["status"] == "unavailable"]
    if unavailable and not args.skip_unavailable:
        log.error(f"{len(unavailable)} model(s) unavailable: {unavailable}. Fix them (see WINDOWS_SETUP.md) or "
                  f"rerun with --skip-unavailable to go on without them (they will be reported as not run).")
        return C.EXIT_FATAL

    jobs = [(m, r) for m in backends for r in samples if r["tier"] in tiers[m]]
    by_model = {}
    for m, r in jobs:
        by_model.setdefault(m, []).append(r)
    if args.limit:
        by_model = {m: rs[:args.limit] for m, rs in by_model.items()}
    for m in backends:
        rs = by_model.get(m, [])
        secs = sum(float(r["local_duration_sec"]) for r in rs)
        log.info(f"plan {m:<22} {len(rs):3d} clips, {secs:7.1f} s of video")
    if args.dry_run:
        log.info(f"dry run: would write to {layout.sr_root}; nothing written")
        return C.EXIT_OK

    C.ensure_dir(layout.sr_root)
    scratch = C.make_scratch("sr_scratch_")
    run_env = env_info(args.device)
    log.info(f"environment: {run_env}; scratch {scratch}")
    seq = seq_desc = None
    failures = 0
    try:
        for m, backend in backends.items():
            model_dir = C.ensure_dir(layout.sr_model(m))
            try:
                backend.load(args.device)
            except Exception as exc:  # noqa: BLE001
                status[m].update(status="load_failed", reason=repr(exc))
                log.error(f"[{m}] could not load: {exc!r}")
                failures += 1
                continue
            if backend.kind != "control":
                if seq is None:
                    seq, seq_desc = sanity_sequence(layout, samples, log)
                try:
                    san = run_sanity(backend, model_dir, seq, seq_desc, scratch, args, log)
                except Exception as exc:  # noqa: BLE001
                    status[m].update(status="sanity_error", reason=repr(exc))
                    log.error(f"[{m}] PSNR gate crashed: {exc!r}\n{traceback.format_exc()}")
                    failures += 1
                    backend.unload()
                    continue
                status[m]["sanity"] = san
                if not san["passed"]:
                    if args.ignore_sanity_fail:
                        log.warning(f"[{m}] failed the PSNR gate; running anyway (--ignore-sanity-fail)")
                        status[m]["sanity_overridden"] = True
                    else:
                        status[m].update(status="sanity_failed")
                        log.error(f"[{m}] does not beat bicubic -> not counted as working, skipped "
                                  f"(--ignore-sanity-fail to run it anyway)")
                        failures += 1
                        backend.unload()
                        continue
            if args.sanity_only:
                status[m]["status"] = "sanity_only"
                backend.unload()
                continue
            rows = by_model.get(m, [])
            total_sec = sum(float(r["local_duration_sec"]) for r in rows) or 1.0
            done_sec, t_model, n_ok, n_fail, n_skip = 0.0, time.time(), 0, 0, 0
            for i, r in enumerate(rows, 1):
                stem = C.stem_of(r["clip_file"])
                out_mp4, meta_path = model_dir / f"{stem}.mp4", model_dir / f"{stem}.json"
                if meta_path.exists() and out_mp4.exists():
                    n_skip += 1
                    total_sec -= float(r["local_duration_sec"])
                    log.info(f"[{m}] [{i}/{len(rows)}] skip (done) {stem}")
                    continue
                t0 = time.time()
                try:
                    src = layout.out_root / r["local_clip"]
                    if out_mp4.exists():  # crash between rename and json: verify, never overwrite
                        from highres_enhance.video import check_conservation
                        check = check_conservation(src, out_mp4, args.phase2_scale)
                        meta = {"recovered": True, "conservation": check}
                    else:
                        roi = get_roi(layout, r, log) if backend.kind != "control" else None
                        wd = scratch / m / C.short_id(stem)
                        C.ensure_dir(wd)
                        from highres_enhance.sr_pipeline import process_clip
                        meta = process_clip(src, out_mp4, backend, roi, args.device, wd,
                                            phase2_scale=args.phase2_scale,
                                            native_out=None if args.no_native_roi
                                            else model_dir / "roi_native" / f"{C.short_id(stem)}.mp4",
                                            crf=args.crf, preset=args.preset)
                        assert C.is_within(wd, scratch)
                        shutil.rmtree(wd, ignore_errors=True)  # inside this process's scratch folder
                    meta.update(model=m, stem=stem, tier=r["tier"], reporter=r["reporter"], source_clip=r["clip_file"],
                                local_clip=r["local_clip"], backend=backend.describe(), env=run_env,
                                finished_at=time.strftime("%Y-%m-%d %H:%M:%S"))
                    C.atomic_write_json(meta_path, meta)
                    n_ok += 1
                    roi_wh = meta.get("roi", [0, 0, "", ""])
                    C.append_csv(model_dir / "_runs.csv", RUN_FIELDS, [{
                        "time": meta["finished_at"], "model": m, "tier": r["tier"], "reporter": r["reporter"],
                        "stem": stem, "status": "ok", "n_frames": meta.get("n_frames", ""),
                        "duration_sec": meta.get("duration_sec", ""), "roi_w": roi_wh[2], "roi_h": roi_wh[3],
                        "native_scale": backend.native_scale, "device": args.device,
                        **{k: meta.get(k, "") for k in ("sr_seconds", "total_seconds", "sec_per_frame_sr",
                                                        "sec_per_frame_total", "realtime_factor_total",
                                                        "peak_vram_torch_mb", "peak_vram_smi_mb")}}])
                    done_sec += float(r["local_duration_sec"])
                    rate = done_sec / max(time.time() - t_model, 1e-6)
                    log.info(f"[{m}] [{i}/{len(rows)}] ok {stem}: {meta.get('n_frames')} frames, "
                             f"{meta.get('sec_per_frame_total', '-')} s/frame, VRAM {meta.get('peak_vram_torch_mb')} MB, "
                             f"{time.time() - t0:.1f}s; ETA {C.fmt_hms((total_sec - done_sec) / max(rate, 1e-9))}")
                except Exception as exc:  # noqa: BLE001 -- one clip must not stop the run
                    n_fail += 1
                    failures += 1
                    log.error(f"[{m}] [{i}/{len(rows)}] FAILED {stem}: {exc!r}")
                    C.append_csv(model_dir / "_errors.csv", ERROR_FIELDS, [{
                        "time": time.strftime("%Y-%m-%d %H:%M:%S"), "model": m, "stem": stem,
                        "error": traceback.format_exc()[-3000:]}])
                    C.append_csv(model_dir / "_runs.csv", RUN_FIELDS, [{
                        "time": time.strftime("%Y-%m-%d %H:%M:%S"), "model": m, "tier": r["tier"],
                        "reporter": r["reporter"], "stem": stem, "status": "failed", "device": args.device,
                        "error": repr(exc)[:500]}])
            status[m].update(status=status[m].get("status") if status[m].get("status") != "available" else "ran",
                             clips_ok=n_ok, clips_failed=n_fail, clips_skipped_done=n_skip)
            log.info(f"[{m}] done: {n_ok} ok, {n_fail} failed, {n_skip} already done")
            backend.unload()
    finally:
        C.atomic_write_json(layout.sr_root / f"_status_{time.strftime('%Y%m%d-%H%M%S')}.json",
                            {"env": run_env, "args": {k: str(v) for k, v in vars(args).items()}, "models": status})
        if not args.keep_scratch:
            C.remove_scratch(scratch)
    return C.EXIT_PARTIAL if failures else C.EXIT_OK


if __name__ == "__main__":
    C.main_wrapper(main)
