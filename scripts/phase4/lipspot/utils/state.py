"""Run-state registry (plan §3.4).

`done.json` in each run directory is the source of truth: per stage, the inputs hash
it ran on, when, its metrics and artifact paths. `pipeline_state.json` at the artifact
root is only an index regenerated from them, so losing or corrupting it is harmless.

The runner is the single writer, guarded by `pipeline.lock` (created with O_EXCL).
The lock records pid/host/time for display only: there is no liveness probe, because
os.kill(pid, 0) TERMINATES the process on Windows. A lock left by a crash is removed
with --break-lock. Since the runner owns the lock, a stage still marked `running` when
the runner starts was interrupted and simply runs again (resuming from its checkpoint).
"""
import datetime as dt
import os
import shutil
import socket
from pathlib import Path

from .atomic import read_json, write_json

DONE = "done.json"


def now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def read_done(run_dir) -> dict:
    return read_json(Path(run_dir) / DONE, {}) or {}


def _write_done(run_dir, data):
    write_json(Path(run_dir) / DONE, data)


def stage_entry(run_dir, stage):
    return read_done(run_dir).get("stages", {}).get(stage)


def stage_done(run_dir, stage, inputs_hash) -> bool:
    e = stage_entry(run_dir, stage)
    return bool(e and e.get("status") == "done" and e.get("inputs_hash") == inputs_hash)


def mark(run_dir, stage, status, inputs_hash, key=None, **extra):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    d = read_done(run_dir)
    if key is not None:
        d["key"] = key
    st = d.setdefault("stages", {})
    entry = {"status": status, "inputs_hash": inputs_hash, "updated": now()}
    if status == "running":
        entry["started"] = now()
    else:
        prev = st.get(stage, {})
        if "started" in prev:
            entry["started"] = prev["started"]
    entry.update(extra)
    st[stage] = entry
    _write_done(run_dir, d)
    return entry


def mark_running(run_dir, stage, inputs_hash, key=None):
    return mark(run_dir, stage, "running", inputs_hash, key)


def mark_done(run_dir, stage, inputs_hash, key=None, metrics=None, artifacts=None, **extra):
    return mark(run_dir, stage, "done", inputs_hash, key, metrics=metrics or {},
                artifacts=[Path(a).as_posix() for a in (artifacts or [])], **extra)


def run_dirs(root) -> list:
    root = Path(root)
    if not root.exists():
        return []
    return sorted(p.parent for p in root.rglob(DONE)
                  if "_superseded" not in p.relative_to(root).parts)


def regenerate_index(root) -> dict:
    """pipeline_state.json from every done.json under `root`."""
    root = Path(root)
    runs = {}
    for rd in run_dirs(root):
        d = read_done(rd)
        rel = rd.relative_to(root).as_posix()
        runs[rel] = {"key": d.get("key", {}),
                     "stages": {s: e.get("status") for s, e in d.get("stages", {}).items()}}
    index = {"generated": now(), "runs": runs}
    write_json(root / "pipeline_state.json", index)
    return index


def interrupted(root) -> list:
    """(run_dir, stage) still marked running: interrupted, to be resumed."""
    out = []
    for rd in run_dirs(root):
        for s, e in read_done(rd).get("stages", {}).items():
            if e.get("status") == "running":
                out.append((rd, s))
    return out


def supersede(run_dir, root) -> Path:
    """--force: move a run directory to _superseded/<timestamp>/ (never deleted)."""
    run_dir, root = Path(run_dir), Path(root)
    if not run_dir.exists():
        return None
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    dest = root / "_superseded" / stamp / run_dir.relative_to(root)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(run_dir), str(dest))
    return dest


class LockHeld(RuntimeError):
    pass


class PipelineLock:
    def __init__(self, root):
        self.path = Path(root) / "pipeline.lock"
        self.held = False

    def acquire(self, break_lock=False):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if break_lock and self.path.exists():
            print(f"--break-lock: removing {self.path.as_posix()} "
                  f"({self.path.read_text(encoding='utf-8', errors='replace').strip()})",
                  flush=True)
            self.path.unlink()
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            info = self.path.read_text(encoding="utf-8", errors="replace").strip()
            raise LockHeld(
                f"{self.path.as_posix()} exists ({info}). Another run_pipeline.py may be "
                f"running. If it is not (a crash or reboot left the lock), re-run with "
                f"--break-lock.") from None
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(f"pid={os.getpid()} host={socket.gethostname()} started={now()}\n")
        self.held = True
        return self

    def release(self):
        if self.held:
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass
            self.held = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()
