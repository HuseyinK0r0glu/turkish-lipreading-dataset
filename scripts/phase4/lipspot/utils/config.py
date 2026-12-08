"""TOML configs (stdlib tomllib; no PyYAML), merged in a fixed order (plan §2, D10).

  configs/base.toml                 every default
  configs/models/<model>.toml       architecture + optimiser of one model
  configs/budget_<name>.toml        [all] for every model, [models.<model>] per model,
                                    [samples] / [ablation_samples] training budgets
  ablation arm overrides            dotted keys from configs/ablations/<name>.toml
  CLI overrides                     dotted keys

`config_hash` covers everything except the [runtime] table (workers, logging cadence,
eval batch size): those may change between a crash and its resume without making the
checkpoint "a different run".
"""
import copy
import json
import tomllib
from pathlib import Path

from .. import paths
from .atomic import sha256_text

MODELS = ("conv3d_bigru", "resnet_mstcn", "swinlip", "avkt", "avhubert_lora")
AV_MODELS = ("avkt", "avhubert_lora")
UNHASHED = ("runtime",)


def load_toml(path) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def set_dotted(cfg: dict, key: str, value):
    node = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = value


def get_dotted(cfg: dict, key: str, default=None):
    node = cfg
    for p in key.split("."):
        if not isinstance(node, dict) or p not in node:
            return default
        node = node[p]
    return node


def dotted_to_nested(flat: dict) -> dict:
    out = {}
    for k, v in (flat or {}).items():
        set_dotted(out, k, v)
    return out


def budget(name: str, config_dir=None) -> dict:
    d = Path(config_dir or paths.CONFIGS)
    p = d / f"budget_{name}.toml"
    if not p.exists():
        raise SystemExit(f"unknown budget '{name}': {p} does not exist")
    return load_toml(p)


def resolve(model: str, labeling: str, budget_name: str, *, ablation: bool = False,
            overrides: dict = None, cli: dict = None, config_dir=None) -> dict:
    """The full config of one run."""
    if model not in MODELS:
        raise SystemExit(f"unknown model '{model}' (one of {', '.join(MODELS)})")
    d = Path(config_dir or paths.CONFIGS)
    cfg = load_toml(d / "base.toml")
    cfg = deep_merge(cfg, load_toml(d / "models" / f"{model}.toml"))
    b = budget(budget_name, d)
    cfg = deep_merge(cfg, b.get("all", {}))
    cfg = deep_merge(cfg, b.get("models", {}).get(model, {}))
    samples = b.get("ablation_samples" if ablation else "samples", {})
    if model in samples:
        cfg["train"]["samples"] = int(samples[model])
    elif "default" in samples:
        cfg["train"]["samples"] = int(samples["default"])
    cfg = deep_merge(cfg, dotted_to_nested(overrides))
    cfg = deep_merge(cfg, dotted_to_nested(cli))
    cfg.setdefault("run", {})
    cfg["run"].update(model=model, labeling=labeling, budget=budget_name,
                      ablation=bool(ablation))
    cfg["model"]["name"] = model
    return cfg


def hashed_part(cfg: dict) -> dict:
    return {k: v for k, v in cfg.items() if k not in UNHASHED}


def config_hash(cfg: dict) -> str:
    return sha256_text(json.dumps(hashed_part(cfg), sort_keys=True, ensure_ascii=False))[:16]


def diff(a: dict, b: dict, prefix="") -> list:
    """Dotted keys whose values differ (for the resume refusal message)."""
    out = []
    for k in sorted(set(a) | set(b)):
        key = f"{prefix}{k}"
        va, vb = a.get(k, "<missing>"), b.get(k, "<missing>")
        if isinstance(va, dict) and isinstance(vb, dict):
            out += diff(va, vb, key + ".")
        elif va != vb:
            out.append(f"{key}: {va!r} -> {vb!r}")
    return out
