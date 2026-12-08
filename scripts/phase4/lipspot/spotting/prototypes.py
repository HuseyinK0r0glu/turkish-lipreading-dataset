"""Class prototypes (plan §5.1.3): per class, the mean of the L2-normalised TRAIN
embeddings (every in-vocab train clip, centred window, no augmentation), re-normalised.
Val/test never enter a prototype."""
import numpy as np


def prototypes(emb: np.ndarray, labels: np.ndarray, n_classes: int):
    emb = emb.astype(np.float32)
    emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    P = np.zeros((n_classes, emb.shape[1]), np.float32)
    np.add.at(P, labels, emb)
    counts = np.bincount(labels, minlength=n_classes)
    P /= np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-12)
    return P, counts


def shuffled(P: np.ndarray, seed: int) -> np.ndarray:
    """Null baseline: prototypes assigned to the wrong classes (a derangement)."""
    rng = np.random.default_rng(seed)
    n = len(P)
    perm = rng.permutation(n)
    if n > 1:
        fixed = np.flatnonzero(perm == np.arange(n))
        for i in fixed:                      # swap fixed points away
            j = (i + 1) % n
            perm[i], perm[j] = perm[j], perm[i]
    return P[perm]
