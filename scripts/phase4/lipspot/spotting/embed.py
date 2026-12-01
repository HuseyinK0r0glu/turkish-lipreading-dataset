"""Model inference: word clips (centred windows) and sentence windows (plan §3.3, §5.1).

Everything a later stage needs is computed once here and persisted, so scoring,
thresholds, NMS, decoding and the GT choice re-run with ZERO model calls:
  word level      L2-normalised embeddings + raw logits per clip (train/val/test)
  sentence level  the same per sliding window (cache/windows_W<W>_S<stride>_<split>.csv)
Arrays are fp16 .npy (+ an index CSV); `meta` records the manifest sha256 and the
producing checkpoint's sha256, and a file is recomputed when that sha changes.
"""
import contextlib
from pathlib import Path

import numpy as np
import torch

from ..datasets.gpu_augment import prep_audio
from ..datasets.sampler import BatchList
from ..datasets.sentences import SentenceClips, first
from ..datasets.windows import WordWindows, make_loader


def autocast(device, precision):
    if device.type == "cuda" and precision in ("bf16", "fp16"):
        dt = torch.bfloat16 if precision == "bf16" else torch.float16
        return torch.autocast("cuda", dtype=dt)
    return contextlib.nullcontext()


def modality_tensors(batch, norm, device, modality, train=False, gen=None):
    """(video, audio, meta) from a loader batch -> device tensors for `modality`."""
    if len(batch) == 3:
        video, audio, meta = batch
    else:
        (video, meta), audio = batch, None
    v = a = None
    if "v" in modality and video.numel():
        video = video.to(device, non_blocking=True)
        v = norm.train(video, gen) if train else norm.eval(video)
    if "a" in modality and audio is not None:
        a = prep_audio(audio.to(device, non_blocking=True))
    return v, a, meta


@torch.no_grad()
def infer_words(model, table, W, norm, device, *, batch=256, workers=0, fbank=None,
                modality="v", rows=None, precision="bf16", prefetch=4,
                keep_logits=True) -> dict:
    """Centred windows (no jitter, no augmentation) -> logits, embeddings, meta.
    keep_logits=False drops the (N, K) logits (train split: only embeddings are kept)."""
    model.eval()
    rows = np.arange(len(table)) if rows is None else np.asarray(rows)
    ds = WordWindows(table, W, fbank=fbank if "a" in modality else None,
                     with_video="v" in modality)
    batches = BatchList([rows[i:i + batch].tolist() for i in range(0, len(rows), batch)])
    dl = make_loader(ds, batch_sampler=batches, workers=workers, prefetch=prefetch,
                     pin=device.type == "cuda")
    logits, emb, meta = [], [], []
    for b in dl:
        v, a, m = modality_tensors(b, norm, device, modality)
        mask = _mask(len(m), v is not None, a is not None, device)
        with autocast(device, precision):
            out = model(v, a, mask)
        logits.append(out.logits.float().cpu() if keep_logits else out.logits[:, :0].float().cpu())
        emb.append(out.embedding.float().cpu())
        meta.append(m)
    if not meta:
        return {"logits": np.zeros((0, 0), np.float32), "embedding": np.zeros((0, 0), np.float32),
                "label": np.zeros(0, np.int64), "row": rows, "ctx_valid": np.zeros(0),
                "cropped": np.zeros(0), "core_len": np.zeros(0)}
    meta = torch.cat(meta).numpy()
    return {"logits": torch.cat(logits).numpy(), "embedding": torch.cat(emb).numpy(),
            "label": meta[:, 0].astype(np.int64), "ctx_valid": meta[:, 1],
            "cropped": meta[:, 2], "core_len": meta[:, 3].astype(np.int64),
            "row": meta[:, 4].astype(np.int64)}


def _mask(B, v, a, device):
    m = torch.zeros(B, 2, dtype=torch.bool, device=device)
    m[:, 0], m[:, 1] = v, a
    return m


def window_starts(n: int, W: int, stride: int) -> np.ndarray:
    """Centres 0, s, 2s, ..., n-1 (last forced) of a sentence of n frames."""
    c = list(range(0, n, stride))
    if c[-1] != n - 1:
        c.append(n - 1)
    return np.array(c, np.int64)


def pad_edges(x, half: int):
    """Edge-replicate a (n, ...) tensor by `half` frames on both sides (plan §5.1.1)."""
    first_, last = x[:1].expand(half, *x.shape[1:]), x[-1:].expand(half, *x.shape[1:])
    return torch.cat([first_, x, last])


@torch.no_grad()
def infer_sentences(model, table, centres_by_row, W, norm, device, *, batch=256, workers=0,
                    fbank=None, modality="v", precision="bf16", sink=None, prefetch=4):
    """Slide W-frame windows over every sentence; `sink(logits, emb)` receives
    consecutive chunks in the order of the windows table (sentence, then centre)."""
    model.eval()
    ds = SentenceClips(table, fbank=fbank if "a" in modality else None,
                       with_video="v" in modality)
    dl = make_loader(ds, batch_size=1, workers=workers, prefetch=prefetch, collate_fn=first)
    half = W // 2
    buf_v, buf_a, n_buf = [], [], 0

    def flush():
        nonlocal buf_v, buf_a, n_buf
        if not n_buf:
            return
        v = torch.cat(buf_v).to(device) if buf_v else None
        a = torch.cat(buf_a).to(device) if buf_a else None
        v = norm.eval(v) if v is not None else None
        a = prep_audio(a) if a is not None else None
        with autocast(device, precision):
            out = model(v, a, _mask(n_buf, v is not None, a is not None, device))
        sink(out.logits.float().cpu().numpy(), out.embedding.float().cpu().numpy())
        buf_v, buf_a, n_buf = [], [], 0

    for i, video, audio in dl:
        centres = centres_by_row[i]
        idx = torch.as_tensor(centres)[:, None] + torch.arange(W)[None]   # padded coords
        if "v" in modality:
            pv = pad_edges(video, half)
            buf_v.append(pv[idx])
        if "a" in modality:
            pa = pad_edges(audio, half)
            buf_a.append(pa[idx])
        n_buf += len(centres)
        if n_buf >= batch:
            flush()
    flush()


def save_fp16(path, arr):
    from ..utils.atomic import save_npy
    save_npy(Path(path), np.asarray(arr, np.float16))
