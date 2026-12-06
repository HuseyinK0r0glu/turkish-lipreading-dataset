"""Shared test setup: import paths and ONE synthetic fixture per test process.

    uv run python -m unittest discover -s scripts/phase4/tests

The fixture (tools/make_smoke_fixture.py) is built once into a temp dir and reused
read-only; a test that writes artifacts gets its own LIPSPOT_ARTIFACTS dir.
"""
import atexit
import os
import shutil
import sys
import tempfile
from pathlib import Path

PHASE4 = Path(__file__).resolve().parents[1]
REPO = PHASE4.parents[1]
for p in (PHASE4, PHASE4 / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

_FIXTURE = None


def fixture_root() -> Path:
    """Build (once) and point LIPSPOT_ROOT at the synthetic fixture."""
    global _FIXTURE
    if _FIXTURE is None:
        import make_smoke_fixture
        d = Path(tempfile.mkdtemp(prefix="lipspot_fx_"))
        atexit.register(shutil.rmtree, d, True)
        make_smoke_fixture.build(d)
        _FIXTURE = d
    os.environ["LIPSPOT_ROOT"] = str(_FIXTURE)
    return _FIXTURE


def temp_artifacts() -> Path:
    d = Path(tempfile.mkdtemp(prefix="lipspot_art_"))
    atexit.register(shutil.rmtree, d, True)
    os.environ["LIPSPOT_ARTIFACTS"] = str(d)
    return d
