"""Turning an ArmRun into a resolved config, and the arm-specific inputs of §6.

* data scaling / sync: only the eligible TRAIN rows change (datasets.sampler masks,
  applied in trainers.trainer.train_rows); val/test fixed. The sync ablation can only
  TIGHTEN Phase 2's gates (words under 2.5 were dropped there).
* context: data.window changes the training windows AND the spotting windows.
* label: the surface labeling.
* modality: data.modalities + eval.inference_modalities.
cache/sync_quantiles.json records each speaker's thresholds and the rows kept per q.
"""
import numpy as np

from .. import paths
from ..datasets.sampler import sync_thresholds
from ..utils import config
from ..utils.atomic import write_json


def resolve(arm, budget: str, cli=None) -> dict:
    ov = dict(arm.overrides)
    ov["train.seed"] = arm.seed
    cfg = config.resolve(arm.model, arm.labeling, budget, ablation=True, overrides=ov, cli=cli)
    cfg["run"].update(ablation_name="ref" if arm.is_ref else arm.ablation,
                      arm="s%d" % arm.seed if arm.is_ref else arm.arm)
    return cfg


def write_sync_quantiles(table, qs=(0.25, 0.5, 0.75)) -> dict:
    out = {"speakers": table.speakers, "n_train_rows": int(len(table)), "q": {}}
    for q in qs:
        th = sync_thresholds(table.speaker, table.word_sync_conf, q)
        lim = np.array([th[int(s)] for s in table.speaker])
        kept = np.nan_to_num(table.word_sync_conf, nan=-np.inf) >= lim
        out["q"][str(q)] = {"thresholds": {table.speakers[k]: v for k, v in th.items()},
                            "rows_kept": int(kept.sum()),
                            "share_kept": round(float(kept.mean()), 4)}
    write_json(paths.cache() / "sync_quantiles.json", out)
    return out
