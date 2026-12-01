"""Stage A word classification metrics (plan §4.1).

Top-1, Top-5 (micro), macro per-class Top-1, per-speaker Top-1, per core-length bin
Top-1 (<8, 8-15, >15 frames) on the centred windows of word_val / word_test (EMA
weights); confusions.csv (top-100 off-diagonal pairs) and per_class.csv.
Surface vs lemma (ablation 3) in three views, computed in the report stage from the two
runs' persisted logits: native; shared-clip subset (clips in vocabulary under both
labelings); lemma space (surface predictions mapped through surface_to_lemma.csv, each
surface class to its most frequent lemma).
"""
import numpy as np
import pandas as pd

from .. import contract as K


def topk_hits(logits, labels, k):
    k = min(k, logits.shape[1])
    top = np.argpartition(-logits, k - 1, axis=1)[:, :k]
    return (top == labels[:, None]).any(1)


def word_metrics(logits, labels, speakers, core_len, class_names, speaker_names=None):
    labels = np.asarray(labels)
    pred = logits.argmax(1)
    hit1 = pred == labels
    hit5 = topk_hits(logits, labels, 5)
    per_class = pd.DataFrame({"label": labels, "hit": hit1}).groupby("label").hit.agg(["mean", "size"])
    out = {"n": int(len(labels)), "top1": float(hit1.mean()) if len(labels) else float("nan"),
           "top5": float(hit5.mean()) if len(labels) else float("nan"),
           "macro_top1": float(per_class["mean"].mean()) if len(per_class) else float("nan"),
           "chance_top1": 1.0 / len(class_names)}
    spk = pd.Series(hit1).groupby(np.asarray(speakers)).agg(["mean", "size"])
    out["per_speaker_top1"] = {
        (speaker_names[int(s)] if speaker_names is not None else str(s)): [float(r["mean"]), int(r["size"])]
        for s, r in spk.iterrows()}
    bins = np.array([K.length_bin(int(c)) for c in core_len])
    out["per_length_top1"] = {b: [float(hit1[bins == b].mean()), int((bins == b).sum())]
                              for _, _, b in K.LENGTH_BINS if (bins == b).any()}
    pc = pd.DataFrame({"class": [class_names[i] for i in per_class.index],
                       "n": per_class["size"].to_numpy(), "top1": per_class["mean"].to_numpy()})
    conf = pd.DataFrame({"true": labels, "pred": pred})
    conf = conf[conf.true != conf.pred].value_counts().head(100).reset_index(name="n")
    conf["true"] = [class_names[i] for i in conf["true"]]
    conf["pred"] = [class_names[i] for i in conf["pred"]]
    return out, pc.sort_values("top1"), conf


def surface_to_lemma_map(s2l: pd.DataFrame) -> dict:
    """surface class -> its most frequent lemma class."""
    s2l = s2l.copy()
    s2l["n"] = s2l["n"].astype(int)
    best = s2l.sort_values(["surface", "n"], ascending=[True, False]).drop_duplicates("surface")
    return dict(zip(best["surface"], best["lemma"]))


def label_views(surf, lem, surf_names, lem_names, s2l_map) -> dict:
    """Ablation 3 views. surf / lem: dicts with clip_id, logits, label of one split."""
    out = {"native": {"surface_top1": float((surf["logits"].argmax(1) == surf["label"]).mean()),
                      "lemma_top1": float((lem["logits"].argmax(1) == lem["label"]).mean())}}
    si = {c: i for i, c in enumerate(surf["clip_id"])}
    li = {c: i for i, c in enumerate(lem["clip_id"])}
    shared = [c for c in surf["clip_id"] if c in li]
    if shared:
        a = np.array([si[c] for c in shared])
        b = np.array([li[c] for c in shared])
        out["shared"] = {"n": len(shared),
                         "surface_top1": float((surf["logits"][a].argmax(1) == surf["label"][a]).mean()),
                         "lemma_top1": float((lem["logits"][b].argmax(1) == lem["label"][b]).mean())}
        lem_index = {c: i for i, c in enumerate(lem_names)}
        mapped = np.array([lem_index.get(s2l_map.get(surf_names[p], ""), -1)
                           for p in surf["logits"][a].argmax(1)])
        out["lemma_space"] = {"n": len(shared),
                              "surface_model_top1": float((mapped == lem["label"][b]).mean()),
                              "lemma_model_top1": out["shared"]["lemma_top1"]}
    return out
