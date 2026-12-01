"""The Stage C ablation matrix (plan §6), expanded from configs/ablations/*.toml.

Every arm is compute-matched (the budget's `ablation_samples`). An arm marked
`ref = true` is the SHARED reference run (resnet_mstcn, lemma, W=29, 100 %, base sync,
ablation budget), trained once and reused by every ablation, plus two extra seeds
([ablation] ref_seeds) for the seed range and paired bootstrap. Expected counts:
ref + 2 seeds 3, data scaling 3, context 3, label 1, sync 3, modality 3 + 3 = 19 runs.

Run directories: ablations/<ablation>/<arm>/<model>/<labeling>/, the reference
ablations/ref/s<seed>/<model>/<labeling>/.
"""
from dataclasses import dataclass, field
from pathlib import Path

from .. import paths
from ..utils.config import load_toml

ABLATIONS = ("data_scaling", "context", "label", "sync", "modality")
REF_MODEL, REF_LABEL = "resnet_mstcn", "lemma"


@dataclass
class ArmRun:
    ablation: str
    arm: str
    model: str
    labeling: str
    overrides: dict = field(default_factory=dict)
    seed: int = 2026
    is_ref: bool = False
    uses: list = field(default_factory=list)       # (ablation, arm) pairs this run serves

    @property
    def rel(self) -> str:
        if self.is_ref:
            return f"ablations/ref/s{self.seed}/{self.model}/{self.labeling}"
        return f"ablations/{self.ablation}/{self.arm}/{self.model}/{self.labeling}"

    @property
    def key(self) -> dict:
        return {"ablation": "ref" if self.is_ref else self.ablation,
                "arm": f"s{self.seed}" if self.is_ref else self.arm, "model": self.model,
                "labeling": self.labeling, "seed": self.seed}


def load(name: str, config_dir=None) -> dict:
    p = Path(config_dir or paths.CONFIGS) / "ablations" / f"{name}.toml"
    if not p.exists():
        raise SystemExit(f"unknown ablation '{name}' ({p.as_posix()} missing)")
    return load_toml(p)


def expand(names, ref_seeds=(2026, 2027, 2028), config_dir=None) -> list:
    """-> unique ArmRuns (the reference runs first)."""
    names = list(ABLATIONS) if names in (None, "all", ["all"]) else list(names)
    refs = {s: ArmRun("ref", f"s{s}", REF_MODEL, REF_LABEL, {"train.seed": s}, s, True)
            for s in ref_seeds}
    out = []
    for name in names:
        spec = load(name, config_dir)
        for arm, ov in spec["arms"].items():
            ov = dict(ov)
            if ov.pop("ref", False):
                refs[ref_seeds[0]].uses.append((name, arm))
                continue
            labeling = ov.pop("labeling", None)
            for model in spec.get("models", [REF_MODEL]):
                for lab in ([labeling] if labeling else spec.get("labelings", [REF_LABEL])):
                    out.append(ArmRun(name, arm, model, lab, ov, ref_seeds[0], False,
                                      [(name, arm)]))
    used = refs[ref_seeds[0]].uses
    for s in ref_seeds[1:]:                  # the extra seeds serve the same arms
        refs[s].uses = list(used)
    return (list(refs.values()) if used else []) + out


def arm_value(ablation: str, arm: str, overrides: dict):
    """The x value of an arm for tables / plots."""
    if ablation == "data_scaling":
        return overrides.get("data.train_fraction", 1.0)
    if ablation == "context":
        return overrides.get("data.window", 29)
    if ablation == "sync":
        return overrides.get("data.sync_quantile", 0.0)
    return arm
