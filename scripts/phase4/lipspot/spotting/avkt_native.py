"""Native AVKT spotting path (plan §5.1.8): no sliding window.

The whole sentence (+ its fbank rows) goes through AVKT once. Sentence score for class k
= sigmoid(z_k) of the fused logits; localisation = the attention map A[k, t] (mean over
heads, and over the branches present for AV), smoothed with a moving average, then the
contiguous run of frames around the argmax where A >= 0.5 x peak. One detection per
(sentence, class); the same metrics as the sliding-window path. v1 uses the
word-trained model (sinusoidal positions extrapolate to sentence lengths); the sentence-
level fine-tuning stage A2 is optional (plan §7.4 step 9) and not built.
With head = "cls_token" the map is class-agnostic (the paper's design), so every class
gets the same interval in a sentence.
Persisted: native_<split>[_<mod>].npz = logits (n_sent, K) fp16, start / end
(n_sent, n_evaluable) frames: re-scoring needs no model call.
"""
import numpy as np
import torch

from ..datasets.gpu_augment import prep_audio
from ..datasets.sentences import SentenceClips, first
from ..datasets.windows import make_loader
from .decode import Detections
from .embed import autocast


def region(a: np.ndarray, frac: float = 0.5, smooth: int = 3):
    """[start, end) of the run around the argmax where a >= frac * peak."""
    if smooth > 1 and len(a) >= smooth:
        a = np.convolve(a, np.ones(smooth) / smooth, mode="same")
    t = int(np.argmax(a))
    th = frac * a[t]
    s = t
    while s > 0 and a[s - 1] >= th:
        s -= 1
    e = t + 1
    while e < len(a) and a[e] >= th:
        e += 1
    return s, e


@torch.no_grad()
def infer_native(model, table, cols, norm, device, *, fbank=None, modality="av",
                 precision="bf16", workers=0, frac=0.5, smooth=3):
    model.eval()
    ds = SentenceClips(table, fbank=fbank if "a" in modality else None,
                       with_video="v" in modality)
    dl = make_loader(ds, batch_size=1, workers=workers, collate_fn=first)
    n = len(table)
    cols = np.asarray(cols)
    logits = None
    start = np.zeros((n, len(cols)), np.int32)
    end = np.zeros((n, len(cols)), np.int32)
    for i, video, audio in dl:
        v = norm.eval(video[None].to(device)) if "v" in modality else None
        a = prep_audio(audio[None].to(device)) if "a" in modality else None
        with autocast(device, precision):
            out = model(v, a, None, need_attn=True)
        z = out.logits.float().cpu().numpy()[0]
        if logits is None:
            logits = np.zeros((n, len(z)), np.float32)
        logits[i] = z
        maps = [out.extras[k].float()[0] for k in ("attn_v", "attn_a")
                if out.extras.get(k) is not None]
        A = torch.stack(maps).mean(0).cpu().numpy()[cols]          # (n_cols, T)
        for j in range(len(cols)):
            start[i, j], end[i, j] = region(A[j], frac, smooth)
    if logits is None:
        logits = np.zeros((0, 0), np.float32)
    return {"logits": logits, "start": start, "end": end}


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def native_detections(pools, scores_cols, start, end) -> Detections:
    """One detection per (class column k, pool sentence)."""
    parts = []
    for k, p in enumerate(pools):
        rows = np.r_[p.pos, p.neg].astype(np.int64)
        if not len(rows):
            continue
        s, e = start[rows, k].astype(np.float64), end[rows, k].astype(np.float64)
        parts.append(Detections(rows, np.full(len(rows), k), scores_cols[rows, k].astype(np.float64),
                                (s + e) / 2, s, e))
    return Detections.concat(parts)
