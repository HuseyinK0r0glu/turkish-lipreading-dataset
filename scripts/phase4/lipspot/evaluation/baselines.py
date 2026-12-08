"""Null baselines through the identical spotting pipeline (plan §5.3).

  shuffled_prototypes  the model's own embeddings scored against prototypes of the WRONG
                       classes (a derangement): what the pipeline gives with no class
                       information but the same score statistics;
  random_scores        uniform random window scores: AP above prevalence here is the
                       length bias (positives are longer, a max over more windows wins).
Trained-model numbers are quoted against these, never alone.
"""
import numpy as np

from ..spotting import prototypes as P
from ..spotting import scoring

NULLS = ("shuffled_prototypes", "random_scores")


def null_scores(kind: str, cols, emb, protos, n_windows: int, seed: int):
    if kind == "shuffled_prototypes":
        return scoring.scores("cosine", cols, emb=emb, protos=P.shuffled(protos, seed))
    if kind == "random_scores":
        return scoring.random_scores(n_windows, len(cols), seed)
    raise ValueError(kind)


def average(metric_dicts):
    """Mean of numeric leaves over repeats (nested dicts)."""
    if not metric_dicts:
        return {}
    first = metric_dicts[0]
    out = {}
    for k, v in first.items():
        if isinstance(v, dict):
            out[k] = average([m[k] for m in metric_dicts])
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            vals = [m[k] for m in metric_dicts if isinstance(m.get(k), (int, float))]
            out[k] = float(np.nanmean(vals)) if vals else float("nan")
        else:
            out[k] = v
    return out
