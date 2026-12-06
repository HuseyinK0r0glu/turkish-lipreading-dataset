"""Check that this machine can run the SR pilot. Writes nothing except a temp folder.

    python check_env.py                                   # defaults: --device cuda, default models
    python check_env.py --device cpu --models bicubic realesr_general_x4v3 basicvsrpp
    python check_env.py --seedvr2-repo C:\\sr\\seedvr2 --seedvr2-python C:\\sr\\seedvr2\\.venv\\Scripts\\python.exe

Run it with the SR environment's Python. Checks: Python, ffmpeg/ffprobe (and an actual
encode -> probe round trip with the pilot's own encoder: frame count, timestamps, audio
copy), torch + CUDA + VRAM, nvidia-smi, packages, YuNet, every model's weights (sha256),
that BasicVSR++/Real-ESRGAN load, SeedVR2's CLI flags / FlashVSR's CUDA extension, the
Phase 2 environment (imports + its weights), the data folder schema and the out-root.
Exit 0 when nothing FAILs; WARN lines are worth reading.
"""
import argparse
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # scripts/phase2

from highres_enhance import common as C  # noqa: E402

RESULTS = []


def add(name, status, detail=""):
    RESULTS.append((name, status, detail))
    print(f"[{status:<4}] {name:<34} {detail}", flush=True)


def parse_args():
    from highres_enhance.sr_models import DEFAULT_MODELS, MODELS
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=C.DEFAULT_DATA_DIR)
    p.add_argument("--out-root", type=Path, default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS, choices=sorted(MODELS))
    p.add_argument("--weights-dir", type=Path, default=C.DEFAULT_WEIGHTS_DIR)
    p.add_argument("--phase2-python", type=Path,
                   default=C.REPO / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))
    p.add_argument("--seedvr2-repo", type=Path)
    p.add_argument("--seedvr2-python", type=Path)
    p.add_argument("--flashvsr-repo", type=Path)
    p.add_argument("--flashvsr-python", type=Path)
    p.add_argument("--no-full-hash", action="store_true", help="skip sha256 of weight files")
    p.add_argument("--dry-run", action="store_true", help="accepted for symmetry; this tool only reads anyway")
    return p.parse_args()


def check_ffmpeg(scratch):
    import numpy as np
    from highres_enhance import video as V
    for tool in ("ffmpeg", "ffprobe"):
        try:
            path = C.find_tool(tool)
            ver = C.run_cmd([path, "-version"], timeout=30).stdout.splitlines()[0]
            add(tool, "OK", f"{path} | {ver[:70]}")
        except Exception as exc:  # noqa: BLE001
            add(tool, "FAIL", str(exc))
            return
    enc = C.run_cmd([C.find_tool("ffmpeg"), "-hide_banner", "-encoders"], timeout=30).stdout
    for codec in ("libx264", "ffv1"):
        add(f"ffmpeg encoder {codec}", "OK" if codec in enc else "FAIL",
            "" if codec in enc else "this ffmpeg build lacks it; install a full build (Gyan.FFmpeg)")
    src = scratch / "src.mp4"
    try:
        C.run_cmd([C.find_tool("ffmpeg"), "-v", "error", "-nostdin", "-y", "-f", "lavfi", "-i",
                   "testsrc2=size=160x120:rate=30:duration=1", "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
                   "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", src], timeout=120)
        info = V.probe(src)
        out = scratch / "out.mp4"
        with C.atomic_output(out) as tmp:
            with V.VideoEncoder(tmp, 320, 240, info.fps_str, audio_src=src, video_start=info.v_start) as e:
                for f in V.iter_frames(src, info.width, info.height):
                    e.write(np.repeat(np.repeat(f, 2, 0), 2, 1))
            V.check_conservation(src, tmp, 2)
        add("ffmpeg round trip (pilot encoder)", "OK", f"{info.n_frames} frames, audio packets identical, x2 size")
    except Exception as exc:  # noqa: BLE001
        add("ffmpeg round trip (pilot encoder)", "FAIL", repr(exc)[:300])


def check_torch(device):
    try:
        import torch
    except ImportError as exc:
        add("torch", "FAIL", f"{exc} -- run with the SR environment's python (WINDOWS_SETUP.md)")
        return
    add("torch", "OK", f"{torch.__version__} (CUDA build {torch.version.cuda})")
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info(0)
        add("CUDA", "OK", f"{torch.cuda.get_device_name(0)}, {total / 2**30:.1f} GB total, "
                          f"{free / 2**30:.1f} GB free, {torch.cuda.device_count()} device(s)")
        if total < 15 * 2**30:
            add("VRAM", "WARN", "less than 16 GB: lower --seedvr2-batch, add --seedvr2-extra \"--blocks_to_swap 16\"")
    else:
        add("CUDA", "FAIL" if device.startswith("cuda") else "WARN",
            f"torch.cuda.is_available() is False (torch built for CUDA {torch.version.cuda}); "
            + ("install the cu121 wheels (WINDOWS_SETUP.md)" if device.startswith("cuda") else "CPU test mode"))
    smi = shutil.which("nvidia-smi")
    if smi:
        out = subprocess.run([smi, "--query-gpu=name,driver_version,memory.total,memory.used", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30)
        add("nvidia-smi", "OK" if out.returncode == 0 else "WARN", out.stdout.strip()[:120] or out.stderr.strip()[:120])
    else:
        add("nvidia-smi", "WARN" if not device.startswith("cuda") else "FAIL",
            "not on PATH (no NVIDIA driver?) -- peak VRAM of SeedVR2/FlashVSR subprocesses needs it")


def check_packages():
    for mod in ("numpy", "cv2", "torchvision", "spandrel", "matplotlib"):
        try:
            m = __import__(mod)
            add(f"import {mod}", "OK", getattr(m, "__version__", ""))
        except Exception as exc:  # noqa: BLE001
            add(f"import {mod}", "FAIL", str(exc))
    try:
        import cv2
        add("cv2.FaceDetectorYN", "OK" if hasattr(cv2, "FaceDetectorYN") else "FAIL", "")
    except Exception:  # noqa: BLE001
        pass
    add("YuNet model", "OK" if C.YUNET_MODEL.exists() else "FAIL", str(C.YUNET_MODEL))


def check_models(args):
    from highres_enhance.sr_models import SRConfig, make_backend
    cfg = SRConfig(weights_dir=Path(args.weights_dir).expanduser(), seedvr2_repo=args.seedvr2_repo,
                   seedvr2_python=args.seedvr2_python, flashvsr_repo=args.flashvsr_repo,
                   flashvsr_python=args.flashvsr_python, full_hash=not args.no_full_hash)
    for m in args.models:
        try:
            b = make_backend(m, cfg)
            b.check_available()
            b.check_device(args.device)
            if b.kind in ("frame", "video"):
                b.load("cpu")
                b.unload()
            add(f"model {m}", "OK", f"x{b.native_scale} {b.kind}" + (" (weights load)" if b.kind in ("frame", "video") else ""))
        except Exception as exc:  # noqa: BLE001
            add(f"model {m}", "FAIL", str(exc)[:400])


def check_phase2_env(args):
    py = Path(args.phase2_python)
    if not py.exists():
        add("phase2 python", "FAIL", f"{py} not found -- run `uv sync --frozen` in the repo (WINDOWS_SETUP.md)")
        return
    code = ("import sys; sys.path[:0]=[r'%s', r'%s']\n"
            "import torch, mediapipe, source_clip, manifests, run_phase2, video_io\n"
            "print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'mediapipe', mediapipe.__version__)"
            % (C.PHASE2_DIR, C.SCRIPTS_DIR))
    res = subprocess.run([os.fspath(py), "-c", code], capture_output=True, text=True, encoding="utf-8",
                         errors="replace", timeout=600, env=dict(os.environ, PYTHONUTF8="1"))
    if res.returncode != 0:
        add("phase2 env imports", "FAIL", (res.stderr or res.stdout).strip()[-400:])
        return
    line = res.stdout.strip().splitlines()[-1]
    cuda_ok = "cuda True" in line
    add("phase2 env imports", "OK" if cuda_ok or not args.device.startswith("cuda") else "FAIL",
        line + ("" if cuda_ok or not args.device.startswith("cuda") else " -- Phase 2 would run SyncNet on CPU"))
    from highres_enhance.weights import phase2_weight
    for name in ("face_landmarker.task", "syncnet_v2.model"):
        p = phase2_weight(Path(args.weights_dir).expanduser(), name)
        add(f"phase2 weight {name}", "OK" if p else "FAIL",
            str(p) if p else "missing in <repo>/models and <weights-dir>/phase2 -> download_weights.py --include phase2")


def check_data(args):
    import csv
    d = Path(args.data_dir).expanduser()
    f = d / "reporter_clips.csv"
    if not f.exists():
        add("data reporter_clips.csv", "FAIL", f"{f} not found (check --data-dir)")
        return
    with open(f, newline="", encoding="utf-8") as fh:
        header = next(csv.reader(fh))
    try:
        C.check_columns(header, f)
        add("data reporter_clips.csv", "OK", f"columns match ({f.stat().st_size / 2**20:.1f} MB)")
    except ValueError as exc:
        add("data reporter_clips.csv", "FAIL", str(exc)[:300])
    p2 = d / "phase2" / "face_track_report.csv"
    add("data phase2/face_track_report.csv", "OK" if p2.exists() else "WARN",
        "" if p2.exists() else "missing: step 01 falls back to the README's 260 px anchor")
    out = Path(args.out_root).expanduser() if args.out_root else d / C.OUT_SUBDIR_IN_DATA
    try:
        r = C.validate_out_root(out, d)
        probe = r
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        writable = os.access(probe, os.W_OK)
        free_gb = shutil.disk_usage(probe).free / 2**30
        add("out-root", "OK" if writable else "FAIL",
            f"{r} ({'writable' if writable else 'NOT writable'} via {probe}; {free_gb:.0f} GB free)")
        if free_gb < 50:
            add("disk space", "WARN", f"{free_gb:.0f} GB free; the full pilot can use ~20-60 GB (4K canvases)")
    except C.UnsafeWriteError as exc:
        add("out-root", "FAIL", str(exc))


def long_paths_enabled():
    if os.name != "nt":
        return None
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\FileSystem") as k:
            return bool(winreg.QueryValueEx(k, "LongPathsEnabled")[0])
    except OSError:
        return False


def check_path_lengths(args):
    """Longest path the pilot will create vs Windows' 260-character MAX_PATH."""
    import csv
    d = Path(args.data_dir).expanduser()
    f = d / "reporter_clips.csv"
    if not f.exists():
        return
    with open(f, newline="", encoding="utf-8") as fh:
        stems = [C.stem_of(r["clip_file"]) for r in csv.DictReader(fh)]
    longest_stem = max(stems, key=len)
    out = Path(C.norm(Path(args.out_root).expanduser() if args.out_root else d / C.OUT_SUBDIR_IN_DATA))
    sid = C.short_id(longest_stem)
    candidates = [out / "sr_clips" / "realesr_general_x4v3" / f"{longest_stem}.json",
                  out / "samples" / "transcripts" / f"{longest_stem}.json",
                  out / "phase2_sr" / "realesr_general_x4v3" / "lip_crops" / "sabahattin_onkibar" / f"{sid}.tmp.npz",
                  Path(os.environ.get("TEMP", "/tmp")) / "sr_scratch_xxxxxxxx" / "realesr_general_x4v3" / sid
                  / "seedvr2_out" / "seedvr2_in" / "seedvr2_in_00000.png"]
    longest = max(len(str(c)) for c in candidates)
    enabled = long_paths_enabled()
    detail = f"longest path the pilot creates: {longest} chars (stem {len(longest_stem)})"
    if enabled is None:
        add("path length", "OK", detail + "; no 260-char limit on this OS")
    elif enabled:
        add("path length", "OK", detail + "; Windows LongPathsEnabled=1")
    elif longest >= 260:
        add("path length", "FAIL", detail + " >= 260 and Windows long paths are OFF. Fix (admin PowerShell): "
            "New-ItemProperty -Path HKLM:\\SYSTEM\\CurrentControlSet\\Control\\FileSystem -Name LongPathsEnabled "
            "-Value 1 -PropertyType DWORD -Force ; then open a new terminal (or use a shorter --out-root)")
    else:
        add("path length", "OK" if longest < 245 else "WARN",
            detail + "; Windows long paths are off (fine while < 260)")


def main() -> int:
    args = parse_args()
    C.console_utf8()
    add("python", "OK" if sys.version_info[:2] in ((3, 11), (3, 12)) else "WARN",
        f"{sys.version.split()[0]} on {platform.platform()}")
    scratch = C.configure_scratch_guard()
    try:
        check_ffmpeg(scratch)
        check_torch(args.device)
        check_packages()
        check_models(args)
        check_phase2_env(args)
        check_data(args)
        check_path_lengths(args)
    finally:
        C.remove_scratch(scratch)
    fails = [r for r in RESULTS if r[1] == "FAIL"]
    warns = [r for r in RESULTS if r[1] == "WARN"]
    print(f"\n{len(RESULTS)} checks: {len(fails)} FAIL, {len(warns)} WARN")
    for name, _, detail in fails:
        print(f"  FAIL {name}: {detail}")
    return 1 if fails else 0


if __name__ == "__main__":
    C.main_wrapper(main)
