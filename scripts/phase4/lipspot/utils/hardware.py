"""Device, cores, disk and provenance (git sha, torch/CUDA versions) for meta.json."""
import os
import shutil
import subprocess
from pathlib import Path

from .. import paths


def pick_device(pref: str = "auto"):
    import torch
    if pref in ("auto", "", None):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if pref.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("device 'cuda' requested but torch.cuda.is_available() is False "
                         "(CPU-only torch wheel? see CLAUDE.md: torch must come from the "
                         "pytorch-cu121 index)")
    return torch.device(pref)


def cpu_count() -> int:
    return os.cpu_count() or 1


def default_workers() -> int:
    """Leave two cores to the main process and the OS; at most 12 workers."""
    return max(0, min(12, cpu_count() - 2))


def ram_gb() -> float:
    """Total physical memory, without psutil (not a dependency)."""
    try:
        if os.name == "nt":
            import ctypes

            class MemStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            st = MemStatus()
            st.dwLength = ctypes.sizeof(MemStatus)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
            return st.ullTotalPhys / 1e9
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (AttributeError, ValueError, OSError):
        return float("nan")


def free_disk_gb(path) -> float:
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    return shutil.disk_usage(p).free / 1e9


def git_sha() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=paths.REPO, capture_output=True,
                             text=True, timeout=10)
        sha = out.stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               cwd=paths.REPO, capture_output=True, text=True, timeout=10)
        return sha + ("-dirty" if dirty.stdout.strip() else "") if sha else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def env_info() -> dict:
    import platform

    import numpy as np
    import torch
    info = {"python": platform.python_version(), "platform": platform.platform(),
            "torch": torch.__version__, "numpy": np.__version__,
            "cuda_available": torch.cuda.is_available(), "cpu_count": cpu_count()}
    if torch.cuda.is_available():
        info.update(cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                    gpu=torch.cuda.get_device_name(0),
                    gpu_mem_gb=round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))
    return info
