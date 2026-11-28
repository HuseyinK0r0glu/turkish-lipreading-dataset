"""Shared helpers for the SR pilot: paths, the write guard, atomic I/O, logging,
external tools, integrity snapshots.

Stdlib only, so both environments (the repo's uv env that runs Phase 2 and the
separate SR env) can import it.

Safety model
------------
Every write made by this pilot goes through `guard().check(path)`. The guard allows
a path only when it lies under the configured `--out-root` or under a scratch
folder this process created with `make_scratch()`. `validate_out_root` refuses an
out-root that is the data folder, contains it, sits elsewhere in the repo, or is
inside the data folder anywhere other than `data/phase2_sr_test`. Finished outputs
are never overwritten unless a caller passes `overwrite=True` explicitly; files are
written to a temporary sibling and renamed into place, so a crash never leaves a
half-written output under its final name.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence

HERE = Path(__file__).resolve().parent              # scripts/phase2/highres_enhance
PHASE2_DIR = HERE.parent                            # scripts/phase2
SCRIPTS_DIR = PHASE2_DIR.parent                     # scripts
REPO = SCRIPTS_DIR.parent
DEFAULT_DATA_DIR = REPO / "data"
OUT_SUBDIR_IN_DATA = "phase2_sr_test"               # the only folder allowed inside data/
DEFAULT_WEIGHTS_DIR = Path.home() / "sr_pilot" / "weights"
YUNET_MODEL = REPO / "models" / "face_detection_yunet_2023mar.onnx"

# reporter_clips.csv columns, as documented in CLAUDE.md / README.md
REQUIRED_COLUMNS = ["reporter", "source_url", "source_video", "clip_file", "start_sec",
                    "end_sec", "duration_sec", "face_height_px", "transcript_text",
                    "transcript_json"]

EXIT_OK = 0
EXIT_FATAL = 2      # configuration / safety / environment problem: nothing reliable was done
EXIT_PARTIAL = 3    # finished, but some items failed (logged); a rerun retries them

TIERS = ("low", "mid", "high")


class UnsafeWriteError(RuntimeError):
    """A write was attempted outside the out-root / scratch folders."""


class OutputExistsError(FileExistsError):
    """A finished output already exists and overwrite was not requested."""


class ToolMissingError(RuntimeError):
    pass


class DeviceError(RuntimeError):
    pass


# --------------------------------------------------------------------------- paths

def norm(p) -> str:
    """Absolute, symlink-resolved, case-normalised path string (Windows-safe)."""
    return os.path.normcase(os.path.abspath(os.path.realpath(os.fspath(p))))


def is_within(child, parent) -> bool:
    c, p = norm(child), norm(parent)
    try:
        return os.path.commonpath([c, p]) == p
    except ValueError:  # different drives on Windows
        return False


def posix_rel(path, start) -> str:
    """Path relative to `start`, posix-style (manifests are read on both OSes)."""
    return Path(os.path.relpath(os.fspath(path), os.fspath(start))).as_posix()


def validate_out_root(out_root: Path, data_dir: Path, repo: Path = REPO) -> Path:
    """Return the resolved out-root or raise UnsafeWriteError."""
    r = Path(norm(out_root))
    d = Path(norm(data_dir))
    if norm(r) == norm(d) or is_within(d, r):
        raise UnsafeWriteError(f"--out-root {out_root} is the data folder or contains it ({data_dir})")
    if norm(r) in {norm(Path.home()), norm(r.anchor)}:
        raise UnsafeWriteError(f"--out-root {out_root} is too broad (home folder or drive root)")
    if is_within(r, d):
        rel = Path(os.path.relpath(r, d))
        if rel.parts[0] != OUT_SUBDIR_IN_DATA:
            raise UnsafeWriteError(
                f"--out-root {out_root} is inside the data folder; only "
                f"{d / OUT_SUBDIR_IN_DATA} (or a folder under it) is allowed there")
    elif is_within(r, repo) or is_within(repo, r):
        raise UnsafeWriteError(
            f"--out-root {out_root} is inside (or contains) the repository {repo}; use "
            f"{d / OUT_SUBDIR_IN_DATA} or a folder outside the repo")
    return r


class WriteGuard:
    def __init__(self, out_root: Path, data_dir: Path):
        self.out_root = validate_out_root(out_root, data_dir)
        self.data_dir = Path(norm(data_dir))
        self.roots: List[Path] = [self.out_root]

    def add_root(self, path: Path) -> None:
        self.roots.append(Path(norm(path)))

    def allowed(self, path) -> bool:
        return any(is_within(path, r) for r in self.roots)

    def check(self, path) -> Path:
        p = Path(path)
        if not self.allowed(p):
            raise UnsafeWriteError(
                f"refusing to write {p}: not under --out-root {self.out_root} or a scratch folder")
        return p


_GUARD: Optional[WriteGuard] = None
_SCRATCH: List[Path] = []


def configure_guard(out_root: Path, data_dir: Path) -> WriteGuard:
    global _GUARD
    _GUARD = WriteGuard(out_root, data_dir)
    for s in _SCRATCH:
        _GUARD.add_root(s)
    return _GUARD


def configure_scratch_guard(prefix: str = "sr_check_") -> Path:
    """Guard for tools that write nothing but temp files: its only root is a new scratch folder."""
    global _GUARD
    g = WriteGuard.__new__(WriteGuard)
    scratch = make_scratch(prefix)
    g.out_root, g.data_dir, g.roots = Path(norm(scratch)), None, [Path(norm(scratch))]
    _GUARD = g
    return scratch


def guard() -> WriteGuard:
    if _GUARD is None:
        raise UnsafeWriteError("write guard not configured; call configure_guard() first")
    return _GUARD


def make_scratch(prefix: str = "sr_scratch_") -> Path:
    """A fresh temp folder (tempfile, so %TEMP% on Windows) this process may write and delete."""
    path = Path(tempfile.mkdtemp(prefix=prefix))
    _SCRATCH.append(Path(norm(path)))
    if _GUARD is not None:
        _GUARD.add_root(path)
    return path


def remove_scratch(path: Path) -> None:
    """Delete a scratch folder -- only one this process created with make_scratch()."""
    if Path(norm(path)) not in _SCRATCH:
        raise UnsafeWriteError(f"refusing to delete {path}: not a scratch folder created here")
    shutil.rmtree(path, ignore_errors=True)


# --------------------------------------------------------------------------- atomic I/O

def ensure_dir(path: Path) -> Path:
    guard().check(path)
    Path(path).mkdir(parents=True, exist_ok=True)
    return Path(path)


def _tmp_sibling(final: Path) -> Path:
    # Short on purpose: a temp name longer than the final one could cross Windows' 260-char limit.
    return final.with_name(f".~{uuid.uuid4().hex[:10]}.tmp{final.suffix}")


def _remove_own_tmp(tmp: Path) -> None:
    """Remove a temp file this module created (name pattern checked), nothing else."""
    if tmp.name.startswith(".~") and ".tmp" in tmp.name and guard().allowed(tmp):
        with contextlib.suppress(FileNotFoundError):
            tmp.unlink()


@contextlib.contextmanager
def atomic_output(path, overwrite: bool = False) -> Iterator[Path]:
    """Yield a temp path next to `path`; on success it is renamed onto `path`.

    The temp name keeps the final suffix so tools that infer the format from the
    extension (ffmpeg, numpy) still work.
    """
    final = guard().check(Path(path))
    if final.exists() and not overwrite:
        raise OutputExistsError(f"{final} already exists (not overwriting)")
    ensure_dir(final.parent)
    tmp = _tmp_sibling(final)
    try:
        yield tmp
        if not tmp.exists():
            raise RuntimeError(f"nothing was written to {tmp}")
        if final.exists() and not overwrite:
            raise OutputExistsError(f"{final} appeared while writing (not overwriting)")
        os.replace(tmp, final)
    finally:
        _remove_own_tmp(tmp)


def atomic_write_bytes(path, data: bytes, overwrite: bool = False) -> Path:
    with atomic_output(path, overwrite) as tmp:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    return Path(path)


def atomic_write_text(path, text: str, overwrite: bool = False) -> Path:
    return atomic_write_bytes(path, text.encode("utf-8"), overwrite)


def atomic_write_json(path, obj, overwrite: bool = False) -> Path:
    return atomic_write_text(path, json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n",
                             overwrite)


def read_json(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_csv(path) -> List[dict]:
    p = Path(path)
    if not p.exists():
        return []
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, fieldnames: Sequence[str], rows: Iterable[dict], overwrite: bool = False) -> Path:
    with atomic_output(path, overwrite) as tmp:
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    return Path(path)


def append_csv(path, fieldnames: Sequence[str], rows: Iterable[dict]) -> Path:
    """Append rows (header on first write), flushed to disk -- for logs and run tables."""
    p = guard().check(Path(path))
    ensure_dir(p.parent)
    new = not p.exists()
    with open(p, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    return p


def sha256_file(path, chunk: int = 4 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def with_retries(fn: Callable, what: str, attempts: int = 5, delay: float = 2.0,
                 logger: Optional[logging.Logger] = None, exceptions=(OSError,)):
    """Call fn(); retry on I/O errors with exponential backoff (slow / flaky mounts)."""
    for i in range(1, attempts + 1):
        try:
            return fn()
        except exceptions as exc:  # noqa: PERF203
            if i == attempts:
                raise
            wait = delay * 2 ** (i - 1)
            if logger:
                logger.warning(f"{what}: {exc!r}; retry {i}/{attempts - 1} in {wait:.0f}s")
            time.sleep(wait)


def copy_file_atomic(src: Path, dst: Path, logger=None) -> str:
    """Copy src -> dst (READ src, write a temp sibling of dst, rename). Returns sha256.

    Retries on I/O errors; the source is opened read-only and never touched otherwise.
    The copy is verified by re-hashing the written file.
    """
    def once():
        h = hashlib.sha256()
        with atomic_output(dst) as tmp:
            with open(src, "rb") as fi, open(tmp, "wb") as fo:
                for block in iter(lambda: fi.read(4 << 20), b""):
                    h.update(block)
                    fo.write(block)
                fo.flush()
                os.fsync(fo.fileno())
            if sha256_file(tmp) != h.hexdigest():
                raise OSError(f"copy of {src} does not match its source hash")
        return h.hexdigest()
    return with_retries(once, f"copy {src}", logger=logger)


# --------------------------------------------------------------------------- logging

def console_utf8() -> None:
    """Make print/log output survive Turkish characters on a cp1252/cp857 Windows console."""
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            stream.reconfigure(encoding="utf-8", errors="replace")


def setup_logging(name: str, out_root: Optional[Path], dry_run: bool,
                  level: str = "INFO") -> logging.Logger:
    console_utf8()
    log = logging.getLogger(f"hre.{name}")
    log.setLevel(level)
    log.handlers.clear()
    log.propagate = False
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s [%(name)s] %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.addHandler(sh)
    if out_root is not None and not dry_run:
        log_dir = ensure_dir(Path(out_root) / "_logs")
        fh = logging.FileHandler(log_dir / f"{name}_{time.strftime('%Y%m%d-%H%M%S')}.log",
                                 encoding="utf-8")
        fh.setFormatter(fmt)
        log.addHandler(fh)
    return log


# --------------------------------------------------------------------------- external tools

def find_tool(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise ToolMissingError(
            f"'{name}' was not found on PATH. Install FFmpeg (Windows: `winget install Gyan.FFmpeg`, "
            f"then open a new terminal; Linux: `apt install ffmpeg`) and check `{name} -version`.")
    return path


def run_cmd(args: Sequence, timeout: Optional[float] = None, check: bool = True,
            cwd: Optional[Path] = None, env: Optional[dict] = None) -> subprocess.CompletedProcess:
    """Run a command (list form, never a shell) and capture UTF-8 output."""
    args = [os.fspath(a) for a in args]
    res = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace",
                         timeout=timeout, cwd=cwd, env=env)
    if check and res.returncode != 0:
        tail = (res.stderr or res.stdout or "").strip()[-2000:]
        raise RuntimeError(f"command failed ({res.returncode}): {' '.join(args[:6])} ...\n{tail}")
    return res


def parse_fraction(s: str) -> Fraction:
    if "/" in s:
        n, d = s.split("/", 1)
        return Fraction(int(n), int(d)) if int(d) else Fraction(0)
    return Fraction(s).limit_denominator(1001)


# --------------------------------------------------------------------------- devices / VRAM

def require_device(device: str):
    """Validate --device. CUDA requested but missing is an error, never a silent CPU fallback."""
    import torch  # imported lazily: only the SR / Phase 2 steps need it
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise DeviceError(
                f"--device {device} was requested but torch.cuda.is_available() is False "
                f"(torch {torch.__version__}, built for CUDA {torch.version.cuda}). Install the "
                f"cu121 build (see WINDOWS_SETUP.md) or pass --device cpu for a CPU test run.")
        idx = int(device.split(":")[1]) if ":" in device else 0
        if idx >= torch.cuda.device_count():
            raise DeviceError(f"--device {device}: only {torch.cuda.device_count()} CUDA device(s)")
    elif device != "cpu":
        raise DeviceError(f"--device must be 'cuda', 'cuda:N' or 'cpu', got {device!r}")
    return torch.device(device)


class VramMonitor:
    """Peak GPU memory over a block: torch's allocator peak plus nvidia-smi polling.

    nvidia-smi sees memory of child processes too (SeedVR2 / FlashVSR run as
    subprocesses) but also of anything else on the GPU; both numbers are recorded.
    """

    def __init__(self, device: str, poll_sec: float = 0.5):
        self.device = device
        self.poll_sec = poll_sec
        self.torch_peak_mb: Optional[float] = None
        self.smi_peak_mb: Optional[float] = None
        self._stop = threading.Event()
        self._thread = None
        self._smi = shutil.which("nvidia-smi") if device.startswith("cuda") else None
        self._idx = int(device.split(":")[1]) if ":" in device else 0

    def _poll(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run([self._smi, "--query-gpu=memory.used", "--format=csv,noheader,nounits",
                                      f"--id={self._idx}"], capture_output=True, text=True, timeout=10)
                val = float(out.stdout.strip().splitlines()[0])
                self.smi_peak_mb = max(self.smi_peak_mb or 0.0, val)
            except Exception:  # noqa: BLE001 -- monitoring must never break a run
                pass
            self._stop.wait(self.poll_sec)

    def __enter__(self):
        if self.device.startswith("cuda"):
            import torch
            torch.cuda.synchronize(self._idx)
            torch.cuda.reset_peak_memory_stats(self._idx)
            if self._smi:
                self._thread = threading.Thread(target=self._poll, daemon=True)
                self._thread.start()
        return self

    def __exit__(self, *exc):
        if self.device.startswith("cuda"):
            import torch
            torch.cuda.synchronize(self._idx)
            self.torch_peak_mb = round(torch.cuda.max_memory_allocated(self._idx) / 2**20, 1)
            self._stop.set()
            if self._thread:
                self._thread.join(timeout=15)
        return False


# --------------------------------------------------------------------------- layout

@dataclass(frozen=True)
class Layout:
    out_root: Path

    @property
    def histogram(self) -> Path: return self.out_root / "histogram"
    @property
    def tiers_json(self) -> Path: return self.histogram / "tiers.json"
    @property
    def samples(self) -> Path: return self.out_root / "samples"
    @property
    def samples_csv(self) -> Path: return self.samples / "samples.csv"
    @property
    def sample_clips(self) -> Path: return self.samples / "clips"
    @property
    def sample_transcripts(self) -> Path: return self.samples / "transcripts"
    @property
    def sr_root(self) -> Path: return self.out_root / "sr_clips"
    @property
    def roi_dir(self) -> Path: return self.sr_root / "_roi"
    @property
    def phase2_baseline(self) -> Path: return self.out_root / "phase2_baseline"
    @property
    def comparison(self) -> Path: return self.out_root / "comparison"
    @property
    def report(self) -> Path: return self.out_root / "report"
    @property
    def logs(self) -> Path: return self.out_root / "_logs"

    def sr_model(self, model: str) -> Path: return self.sr_root / model
    def phase2_sr(self, model: str) -> Path: return self.out_root / "phase2_sr" / model

    def arm_dir(self, arm: str) -> Path:
        return self.phase2_baseline if arm == "baseline" else self.phase2_sr(arm)


def assign_tier(face_h: Optional[float], t_low: float, t_high: float) -> Optional[str]:
    if face_h is None:
        return None
    if face_h < t_low:
        return "low"
    if face_h < t_high:
        return "mid"
    return "high"


def parse_float(s) -> Optional[float]:
    try:
        v = float(str(s).strip())
    except (TypeError, ValueError):
        return None
    return v if v == v else None  # NaN -> None


def data_path(data_dir: Path, manifest_rel: str) -> Path:
    """A manifest path ("data/<x>/...", posix) resolved against --data-dir."""
    parts = Path(manifest_rel.replace("\\", "/")).parts
    if parts and parts[0] == "data":
        parts = parts[1:]
    return Path(data_dir).joinpath(*parts)


def stem_of(clip_file: str) -> str:
    return Path(clip_file.replace("\\", "/")).stem


def short_id(stem: str) -> str:
    """Short, stable file name for the pilot's internal files (crops, diag, ROI, temp dirs).

    Clip stems run to 153 characters; under data/phase2_sr_test/phase2_sr/<model>/... that
    would pass Windows' 260-character path limit. The SR clips themselves keep the full
    name (<stem>.mp4); everything else uses this: 40 readable characters + a hash.
    """
    return f"{stem[:40].rstrip('_.- ')}_{hashlib.sha1(stem.encode('utf-8')).hexdigest()[:10]}"


def check_columns(header: Sequence[str], path: Path) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in header]
    extra = [c for c in header if c not in REQUIRED_COLUMNS]
    if missing or extra:
        raise ValueError(
            f"{path}: columns do not match the documented reporter_clips.csv schema. "
            f"missing={missing} unexpected={extra}. Stopping -- check the README before continuing.")


def read_samples(layout: Layout) -> List[dict]:
    rows = read_csv(layout.samples_csv)
    if not rows:
        raise FileNotFoundError(f"{layout.samples_csv} not found or empty: run 02_sample_clips.py first")
    return rows


# --------------------------------------------------------------------------- integrity

def integrity_targets(data_dir: Path, extra: Iterable[str] = ()) -> List[str]:
    """Files whose size/mtime/sha256 must not change: the manifests + any extra rel paths."""
    rels = ["reporter_clips.csv"]
    p2 = Path(data_dir) / "phase2"
    if p2.is_dir():
        rels += sorted(f"phase2/{f.name}" for f in p2.iterdir() if f.is_file() and f.suffix == ".csv")
    for e in extra:
        if e not in rels:
            rels.append(e)
    return rels


def integrity_snapshot(data_dir: Path, rels: Sequence[str], full_hash: bool = True,
                       logger: Optional[logging.Logger] = None,
                       hash_max_mb: Optional[float] = None) -> dict:
    """size + mtime (+ sha256 when full_hash; files over hash_max_mb get size + mtime only)."""
    data_dir = Path(data_dir)
    files = {}
    for rel in rels:
        p = data_dir / rel
        if not p.exists():
            files[rel] = {"exists": False}
            continue
        st = with_retries(lambda: p.stat(), f"stat {rel}", logger=logger)
        entry = {"exists": True, "size": st.st_size, "mtime_ns": st.st_mtime_ns}
        if full_hash and (hash_max_mb is None or st.st_size <= hash_max_mb * 2**20):
            t0 = time.time()
            entry["sha256"] = with_retries(lambda: sha256_file(p), f"hash {rel}", logger=logger)
            if logger:
                logger.info(f"integrity: hashed {rel} ({st.st_size / 2**20:.1f} MB, {time.time() - t0:.1f}s)")
        files[rel] = entry
    top = {}
    with contextlib.suppress(OSError):
        for e in sorted(data_dir.iterdir(), key=lambda x: x.name):
            if e.name == OUT_SUBDIR_IN_DATA:
                continue
            st = e.stat()
            top[e.name] = {"is_dir": e.is_dir(), "size": None if e.is_dir() else st.st_size,
                           "mtime_ns": st.st_mtime_ns}
    return {"data_dir": str(data_dir), "taken_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "full_hash": full_hash, "hash_max_mb": hash_max_mb, "files": files, "top_level": top}


def integrity_compare(start: dict, end: dict) -> dict:
    """Differences between two snapshots. `ok` is True when nothing changed."""
    changed, missing = [], []
    for rel, a in start["files"].items():
        b = end["files"].get(rel)
        if b is None:
            continue  # not re-checked
        if a.get("exists") and not b.get("exists"):
            missing.append(rel)
            continue
        for key in ("size", "mtime_ns", "sha256"):
            if key in a and key in b and a[key] != b[key]:
                changed.append({"file": rel, "field": key, "start": a[key], "end": b[key]})
    top_removed = sorted(set(start.get("top_level", {})) - set(end.get("top_level", {})))
    top_changed = sorted(n for n, a in start.get("top_level", {}).items()
                         if n in end.get("top_level", {}) and not a["is_dir"]
                         and (a["size"], a["mtime_ns"]) != (end["top_level"][n]["size"],
                                                            end["top_level"][n]["mtime_ns"]))
    top_added = sorted(set(end.get("top_level", {})) - set(start.get("top_level", {})))
    ok = not (changed or missing or top_removed or top_changed)
    return {"ok": ok, "checked_files": len(start["files"]), "changed": changed, "missing": missing,
            "top_level_removed": top_removed, "top_level_files_changed": top_changed,
            "top_level_added": top_added}


# --------------------------------------------------------------------------- CLI glue

def add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                   help="project data folder, READ ONLY (default: <repo>/data)")
    p.add_argument("--out-root", type=Path, default=None,
                   help=f"where every output goes (default: <data-dir>/{OUT_SUBDIR_IN_DATA}); "
                        "must be that folder or a folder outside the repo")
    p.add_argument("--dry-run", action="store_true", help="show the plan, write nothing")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING"])


def resolve_common(args, name: str) -> tuple:
    """-> (layout, logger). Validates the out-root and configures the write guard."""
    args.data_dir = Path(args.data_dir).expanduser()
    if args.out_root is None:
        args.out_root = args.data_dir / OUT_SUBDIR_IN_DATA
    args.out_root = Path(args.out_root).expanduser()
    configure_guard(args.out_root, args.data_dir)  # raises UnsafeWriteError on a bad out-root
    layout = Layout(guard().out_root)
    if not args.dry_run:
        try:
            ensure_dir(layout.out_root)
        except OSError as exc:
            raise UnsafeWriteError(
                f"cannot create --out-root {layout.out_root}: {exc}. If data/ is a read-only "
                f"mount (the Linux test machine), pass e.g. --out-root ~/sr_pilot/phase2_sr_test") from exc
    log = setup_logging(name, layout.out_root, args.dry_run, getattr(args, "log_level", "INFO"))
    return layout, log


def main_wrapper(fn: Callable[[], int]) -> None:
    """Run a script's main(); map known fatal errors to a clear message and exit code 2."""
    console_utf8()
    try:
        code = fn()
    except (UnsafeWriteError, ToolMissingError, DeviceError) as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        code = EXIT_FATAL
    except (FileNotFoundError, ValueError, OutputExistsError) as exc:
        import traceback
        traceback.print_exc()
        print(f"FATAL: {exc}", file=sys.stderr)
        code = EXIT_FATAL
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        code = 130
    sys.exit(code or 0)


def fmt_hms(sec: float) -> str:
    sec = max(0, int(sec))
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def bootstrap_paths() -> None:
    """Put scripts/phase2 (parent of this package) and scripts/ on sys.path."""
    for p in (str(PHASE2_DIR), str(SCRIPTS_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)


_VIDEO_ID = re.compile(r"(?:v=|youtu\.be/|shorts/|embed/|live/)([A-Za-z0-9_-]{11})")


def extract_video_id(url: str) -> str:
    m = _VIDEO_ID.search(url or "")
    return m.group(1) if m else ""
