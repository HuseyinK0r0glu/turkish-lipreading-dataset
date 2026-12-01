"""Where Phase 4 reads and writes. Resolved on every call, so tests can move them.

  ROOT       repo root (LIPSPOT_ROOT overrides; the smoke fixture points it at a temp dir)
  DATA       ROOT/data           Phase 2/3 outputs, read only
  ARTIFACTS  ROOT/artifacts/phase4  (LIPSPOT_ARTIFACTS overrides)

Manifest paths (npz_path, source_clip) are posix and repo-relative; `resolve` turns
them into local paths on Windows or Linux.
"""
import os
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
PHASE4 = PACKAGE.parent                      # scripts/phase4
CONFIGS = PHASE4 / "configs"
REPO = PHASE4.parents[1]


def root() -> Path:
    env = os.environ.get("LIPSPOT_ROOT")
    return Path(env).resolve() if env else REPO


def data() -> Path:
    return root() / "data"


def phase2() -> Path:
    return data() / "phase2"


def phase3() -> Path:
    return data() / "phase3"


def spotting_gt() -> Path:
    return phase3() / "spotting_gt"


def artifacts() -> Path:
    env = os.environ.get("LIPSPOT_ARTIFACTS")
    return Path(env).resolve() if env else root() / "artifacts" / "phase4"


def cache() -> Path:
    return artifacts() / "cache"


def avhubert_dir() -> Path:
    return root() / "models" / "avhubert"


def resolve(rel_posix: str) -> Path:
    """Repo-relative posix path from a manifest -> local path."""
    return root().joinpath(*str(rel_posix).split("/"))


def show(path) -> str:
    """Path for messages: relative to ROOT when inside it."""
    try:
        return Path(path).resolve().relative_to(root()).as_posix()
    except ValueError:
        return Path(path).as_posix()
