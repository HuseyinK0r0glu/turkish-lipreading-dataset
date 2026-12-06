"""Atomic writes: tmp -> flush -> fsync -> os.replace, retried (plan §3.2).

On Windows, Defender / OneDrive / an open Explorer preview can hold a file for a
moment; os.replace then raises PermissionError. Five retries with backoff cover it.
A crash leaves either the old file or the new one, never half of one.
"""
import hashlib
import io
import json
import os
import time
from pathlib import Path

RETRIES = 5


def _replace(tmp: Path, path: Path):
    for attempt in range(RETRIES):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == RETRIES - 1:
                raise
            time.sleep(0.2 * 2 ** attempt)


def write_bytes(path, data: bytes):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    _replace(tmp, path)


def write_text(path, text: str):
    write_bytes(path, text.encode("utf-8"))


def write_json(path, obj):
    write_text(path, json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=False,
                                default=_json_default) + "\n")


def _json_default(o):
    try:
        import numpy as np
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:
        pass
    if isinstance(o, Path):
        return o.as_posix()
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def read_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return default


def write_csv(df, path):
    """Atomic UTF-8 CSV (pandas), like scripts/phase3/common.write_csv."""
    buf = io.StringIO()
    df.to_csv(buf, index=False, lineterminator="\n")
    write_text(path, buf.getvalue())


def save_npy(path, arr):
    import numpy as np
    buf = io.BytesIO()
    np.save(buf, arr)
    write_bytes(path, buf.getvalue())


def torch_save(obj, path):
    """torch.save through a buffer, so the file on disk is replaced atomically."""
    import torch
    buf = io.BytesIO()
    torch.save(obj, buf)
    write_bytes(path, buf.getvalue())


def sha256_file(path, block=1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class ShaCache:
    """sha256 of big manifests, remembered by (size, mtime) so re-runs do not re-hash."""

    def __init__(self, path):
        self.path = Path(path)
        self.data = read_json(self.path, {}) or {}

    def get(self, file) -> str:
        file = Path(file)
        st = file.stat()
        key = file.resolve().as_posix()
        stamp = [st.st_size, st.st_mtime_ns]
        hit = self.data.get(key)
        if hit and hit["stamp"] == stamp:
            return hit["sha256"]
        digest = sha256_file(file)
        self.data[key] = {"stamp": stamp, "sha256": digest}
        try:
            write_json(self.path, self.data)
        except OSError:
            pass
        return digest
