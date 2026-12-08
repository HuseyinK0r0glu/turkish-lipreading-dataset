"""Checkpoints and their rotation (plan §3.2).

last.pt is written at the end of every epoch and every `snapshot_every_min` minutes:
new bytes -> last.pt.tmp (fsync) -> old last.pt becomes last.prev.pt -> tmp becomes
last.pt, each an os.replace retried on Windows file locks. A crash at any point leaves
a complete last.pt or last.prev.pt; `load_latest` tries them in that order and skips a
file that does not load. best_val_top1.pt holds model + EMA only. AV-HuBERT saves only
its trainable tensors (LoRA, head, unfrozen norms) plus the base checkpoint's sha256.
"""
import io
import os
from pathlib import Path

import torch

from ..utils.atomic import _replace, sha256_file

LAST, PREV, BEST = "last.pt", "last.prev.pt", "best_val_top1.pt"


class ResumeRefused(SystemExit):
    pass


def model_state(model) -> dict:
    """Full state, or only the trainable part for models that say so."""
    if getattr(model, "save_trainable_only", False):
        keep = {n for n, p in model.named_parameters() if p.requires_grad}
        sd = model.state_dict()
        return {k: v for k, v in sd.items() if k in keep or k in model.extra_saved_keys()}
    return model.state_dict()


def load_model_state(model, sd: dict):
    if getattr(model, "save_trainable_only", False):
        missing = model.load_state_dict(sd, strict=False)
        bad = [k for k in missing.unexpected_keys]
        if bad:
            raise RuntimeError(f"unexpected keys in checkpoint: {bad[:5]}")
        return
    model.load_state_dict(sd, strict=True)


def _write(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    torch.save(obj, buf)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(buf.getbuffer())
        f.flush()
        os.fsync(f.fileno())
    return tmp


def save_last(ckpt_dir, obj):
    ckpt_dir = Path(ckpt_dir)
    tmp = _write(ckpt_dir / LAST, obj)
    if (ckpt_dir / LAST).exists():
        _replace(ckpt_dir / LAST, ckpt_dir / PREV)
    _replace(tmp, ckpt_dir / LAST)


def save_atomic(path, obj):
    path = Path(path)
    _replace(_write(path, obj), path)


def save_step(ckpt_dir, obj, step: int, keep: int):
    ckpt_dir = Path(ckpt_dir)
    save_atomic(ckpt_dir / f"step_{step}.pt", obj)
    olds = sorted(ckpt_dir.glob("step_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    for p in olds[:-keep] if keep > 0 else []:
        p.unlink()


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def load_latest(ckpt_dir, log=print):
    """-> (checkpoint dict, path) from last.pt, else last.prev.pt, else (None, None)."""
    for name in (LAST, PREV):
        p = Path(ckpt_dir) / name
        if not p.exists():
            continue
        try:
            return load(p), p
        except Exception as e:   # noqa: BLE001 - corrupt / truncated: try the next one
            log(f"  {p.name} unreadable ({type(e).__name__}: {e}); trying the previous one")
    return None, None


def check_compatible(ckpt: dict, expect: dict, force: bool, log=print):
    """Refuse to resume when config / manifest / class list changed (unless --force)."""
    diffs = [f"{k}: checkpoint {ckpt.get(k)!s:.16} != now {v!s:.16}"
             for k, v in expect.items() if ckpt.get(k) != v]
    if not diffs:
        return
    msg = "resume refused, the run's inputs changed:\n    " + "\n    ".join(diffs)
    if force:
        log("  --force: " + msg)
        return
    raise ResumeRefused(msg + "\n  re-run with --force to archive this run and start over")


def file_sha(path) -> str:
    return sha256_file(path)
