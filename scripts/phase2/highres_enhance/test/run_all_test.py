"""Run the whole SR pilot: integrity snapshot -> 01 -> 02 -> 03 -> 04 -> 05.

    python run_all_test.py --dry-run                                   # plan only, writes nothing
    python run_all_test.py --device cuda                               # the real run (Windows, GPU)
    python run_all_test.py --out-root ~/sr_pilot/t --device cpu --per-tier 1 --max-seconds 3 \\
        --models bicubic realesr_general_x4v3                          # CPU smoke test

Run it with the SR environment's Python. Steps 01/02/03/05 run with --sr-python (default:
this interpreter), step 04 with --phase2-python (default: the repo's .venv). Every step is
resumable, so rerunning after a failure continues where it stopped. Exit codes of the
steps: 0 ok, 3 finished with per-item failures (logged; the run continues), 2 fatal
(the run stops unless --keep-going). The step logs go to <out-root>/_logs/.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # scripts/phase2

from highres_enhance import common as C  # noqa: E402

HERE = Path(__file__).resolve().parent
STEPS = {
    0: ("integrity snapshot", "integrity_check.py", "sr"),
    1: ("01 face-height histogram", "01_face_height_histogram.py", "sr"),
    2: ("02 sample clips", "02_sample_clips.py", "sr"),
    3: ("03 super-resolution", "03_run_sr.py", "sr"),
    4: ("04 Phase 2 baseline vs SR", "04_run_phase2_compare.py", "phase2"),
    5: ("05 compare + report", "05_compare_report.py", "sr"),
}


def default_phase2_python() -> Path:
    venv = C.REPO / ".venv"
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def parse_args():
    from highres_enhance.sr_models import DEFAULT_MODELS, MODELS
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_common_args(p)
    p.add_argument("--steps", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5], choices=sorted(STEPS),
                   help="0 = integrity snapshot (taken once), 1-5 = the steps")
    p.add_argument("--per-tier", type=int, default=25)
    p.add_argument("--t-low", type=float)
    p.add_argument("--t-high", type=float)
    p.add_argument("--max-seconds", type=float, help="trim sample copies to N seconds (smoke tests)")
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS, choices=sorted(MODELS))
    p.add_argument("--device", default="cuda")
    p.add_argument("--weights-dir", type=Path, default=C.DEFAULT_WEIGHTS_DIR)
    p.add_argument("--sr-python", type=Path, default=Path(sys.executable))
    p.add_argument("--phase2-python", type=Path, default=default_phase2_python())
    p.add_argument("--skip-unavailable", action="store_true", help="passed to 03")
    p.add_argument("--ignore-sanity-fail", action="store_true", help="passed to 03")
    p.add_argument("--seedvr2-repo", type=Path)
    p.add_argument("--seedvr2-python", type=Path)
    p.add_argument("--flashvsr-repo", type=Path)
    p.add_argument("--flashvsr-python", type=Path)
    p.add_argument("--seedvr2-model", help="passed to 03 (default there: seedvr2_ema_3b_fp8_e4m3fn.safetensors)")
    p.add_argument("--seedvr2-batch", type=int, help="passed to 03 (4n+1; lower it on out-of-memory)")
    p.add_argument("--seedvr2-extra", default="",
                   help='extra SeedVR2 CLI flags; use the = form: --seedvr2-extra="--blocks_to_swap 16"')
    p.add_argument("--sr-extra", default="",
                   help='any other 03 arguments; use the = form: --sr-extra="--tile 512 --no-half"')
    p.add_argument("--phase2-workers", type=int, default=1)
    p.add_argument("--integrity-quick", action="store_true", help="size + mtime only (slow mounts)")
    p.add_argument("--force-report", action="store_true", help="regenerate 05's outputs if they exist")
    p.add_argument("--keep-going", action="store_true", help="continue after a fatal step")
    return p.parse_args()


def step_command(step: int, args) -> list:
    _, script, env = STEPS[step]
    py = args.sr_python if env == "sr" else args.phase2_python
    cmd = [py, HERE / script]
    if step == 0:
        cmd.append("snapshot")
    cmd += ["--data-dir", args.data_dir, "--out-root", args.out_root, "--log-level", args.log_level]
    if args.dry_run:
        cmd.append("--dry-run")
    if step == 0 and args.integrity_quick:
        cmd.append("--quick")
    if step == 1:
        cmd += ["--t-low", args.t_low] if args.t_low is not None else []
        cmd += ["--t-high", args.t_high] if args.t_high is not None else []
    if step == 2:
        cmd += ["--per-tier", args.per_tier]
        cmd += ["--max-seconds", args.max_seconds] if args.max_seconds else []
        cmd += ["--t-low", args.t_low] if args.t_low is not None else []
        cmd += ["--t-high", args.t_high] if args.t_high is not None else []
    if step == 3:
        cmd += ["--models", *args.models, "--device", args.device, "--weights-dir", args.weights_dir]
        for flag in ("skip_unavailable", "ignore_sanity_fail"):
            if getattr(args, flag):
                cmd.append("--" + flag.replace("_", "-"))
        for name in ("seedvr2_repo", "seedvr2_python", "flashvsr_repo", "flashvsr_python", "seedvr2_model",
                     "seedvr2_batch"):
            if getattr(args, name):
                cmd += ["--" + name.replace("_", "-"), getattr(args, name)]
        if args.seedvr2_extra:
            cmd.append(f"--seedvr2-extra={args.seedvr2_extra}")  # one token: its value starts with "--"
        cmd += args.sr_extra.split()
    if step == 4:
        cmd += ["--device", args.device, "--weights-dir", args.weights_dir, "--workers", args.phase2_workers]
    if step == 5:
        cmd += ["--integrity-quick"] if args.integrity_quick else []
        cmd += ["--force"] if args.force_report else []
    return [os.fspath(c) if isinstance(c, Path) else str(c) for c in cmd]


def run_step(cmd, log_file):
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
    for raw in iter(proc.stdout.readline, b""):
        line = raw.decode("utf-8", "replace")
        sys.stdout.write(line)
        sys.stdout.flush()
        if log_file is not None:
            log_file.write(line)
            log_file.flush()
    return proc.wait()


def main() -> int:
    args = parse_args()
    C.console_utf8()
    args.data_dir = Path(args.data_dir).expanduser()
    if args.out_root is None:
        args.out_root = args.data_dir / C.OUT_SUBDIR_IN_DATA
    args.out_root = Path(args.out_root).expanduser()
    C.configure_guard(args.out_root, args.data_dir)
    problems = []
    for name, py in (("--sr-python", args.sr_python), ("--phase2-python", args.phase2_python)):
        if not Path(py).exists():
            problems.append(f"{name} {py} does not exist")
    print(f"SR pilot run  out-root={C.guard().out_root}  data-dir={args.data_dir}  device={args.device}")
    print(f"  sr-python={args.sr_python}\n  phase2-python={args.phase2_python}\n  models={' '.join(args.models)}")
    if problems:
        print("FATAL: " + "; ".join(problems) + " (see WINDOWS_SETUP.md)", file=sys.stderr)
        return C.EXIT_FATAL
    log_file = None
    if not args.dry_run:
        C.ensure_dir(C.guard().out_root / "_logs")
        log_path = C.guard().check(C.guard().out_root / "_logs" / f"run_all_{time.strftime('%Y%m%d-%H%M%S')}.log")
        log_file = open(log_path, "a", encoding="utf-8")
    results, worst = [], C.EXIT_OK
    try:
        for step in sorted(args.steps):
            title = STEPS[step][0]
            cmd = step_command(step, args)
            banner = f"\n=== step {step}: {title} ===\n$ {' '.join(cmd)}\n"
            sys.stdout.write(banner)
            if log_file:
                log_file.write(banner)
            t0 = time.time()
            code = run_step(cmd, log_file)
            dt = time.time() - t0
            results.append((step, title, code, dt))
            if code == C.EXIT_OK:
                continue
            worst = max(worst, code if code in (C.EXIT_PARTIAL, C.EXIT_FATAL) else C.EXIT_FATAL)
            if code == C.EXIT_PARTIAL:
                print(f"--- step {step} finished with per-item failures (see its log); continuing")
            elif args.dry_run:
                print(f"--- step {step} would fail (exit {code}); continuing the dry run to show the rest")
            elif not args.keep_going:
                print(f"--- step {step} failed (exit {code}); stopping. Fix the problem and rerun: finished work "
                      f"is kept and skipped.")
                break
    finally:
        summary = "\n=== summary ===\n" + "\n".join(
            f"step {s}: {t:<28} exit {c}  {C.fmt_hms(d)}" for s, t, c, d in results) + "\n"
        sys.stdout.write(summary)
        if log_file:
            log_file.write(summary)
            log_file.close()
    return worst


if __name__ == "__main__":
    C.main_wrapper(main)
