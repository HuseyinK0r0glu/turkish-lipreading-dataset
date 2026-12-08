"""Window x class score matrices (plan §5.1.4), restricted to the evaluable classes.

  cosine   embedding . prototype (default; prototypes from train)
  softmax  softmax over all K classes of the head's logits, then the class column
  logit    the raw logit
CE-trained heads and cosine prototypes can disagree, so the default per model is picked
on val only, and all three are reported.
"""
import numpy as np

SCORE_TYPES = ("cosine", "softmax", "logit")


def scores(score_type: str, cols, emb=None, logits=None, protos=None, chunk=65536):
    cols = np.asarray(cols)
    n = len(emb) if emb is not None else len(logits)
    out = np.empty((n, len(cols)), np.float32)
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        if score_type == "cosine":
            e = emb[a:b].astype(np.float32)
            e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)
            out[a:b] = e @ protos[cols].T
        elif score_type == "softmax":
            z = logits[a:b].astype(np.float32)
            z = z - z.max(1, keepdims=True)
            p = np.exp(z)
            p /= p.sum(1, keepdims=True)
            out[a:b] = p[:, cols]
        elif score_type == "logit":
            out[a:b] = logits[a:b, cols].astype(np.float32)
        else:
            raise ValueError(f"unknown score type {score_type}")
    return out


def random_scores(n: int, k: int, seed: int) -> np.ndarray:
    """Null baseline: uniform random window scores."""
    return np.random.default_rng(seed).random((n, k), dtype=np.float32)
