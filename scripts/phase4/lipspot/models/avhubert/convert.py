"""Official AV-HuBERT checkpoint -> plain tensor state_dict + config (plan §4.2).

fairseq does not build on Python 3.12 / torch 2.5, and the checkpoint pickles fairseq
and omegaconf objects (its config) next to the tensors. `load_stub` reads it with a
restricted Unpickler: torch / numpy / collections / argparse and a short list of safe
builtins resolve normally; ANY other class (fairseq, omegaconf, enums ...) becomes an
inert stub that only stores its state -- nothing from the pickle is imported or run.
`plain` then turns the stubbed config tree back into dicts.

Mapping: keys under `encoder.w2v_model.` (fine-tuned seq2seq checkpoints) or at the top
level (pretrained checkpoints) map 1:1 onto lipspot.models.avhubert.encoder; the
weight-normed positional convolution (weight_g, weight_v; dim=2) is folded into one
weight; pretraining-only tensors are dropped. The result must load with strict=True.
"""
import collections
import io
import pickle
import types

import torch

PRETRAIN_ONLY = ("mask_emb", "label_embs_concat", "final_proj.weight", "final_proj.bias")
PREFIXES = ("encoder.w2v_model.", "w2v_model.", "model.")
SAFE_BUILTINS = {"set", "frozenset", "dict", "list", "tuple", "slice", "bytearray",
                 "complex", "float", "int", "str", "bool", "bytes", "range", "object"}
SAFE_MODULES = ("torch", "numpy", "collections", "_codecs", "argparse", "copyreg")


class Stub:
    """Inert stand-in for a class that is not importable here (or not trusted)."""

    def __init__(self, *args, **kwargs):
        self._args = args
        self.__dict__.update(kwargs)

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
        elif isinstance(state, tuple) and len(state) == 2 and isinstance(state[1], dict):
            if isinstance(state[0], dict):
                self.__dict__.update(state[0])
            self.__dict__.update(state[1])
        else:
            self._state = state

    def __call__(self, *a, **k):        # stubbed callables (e.g. enum lookups) return a stub
        return Stub(*a, **k)


_STUBS = {}


def _stub_class(module, name):
    key = (module, name)
    if key not in _STUBS:
        _STUBS[key] = type(name, (Stub,), {"__module__": f"stub.{module}"})
    return _STUBS[key]


class StubUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module in ("builtins", "__builtin__"):
            if name in SAFE_BUILTINS:
                return super().find_class(module, name)
            return _stub_class(module, name)
        if module.split(".")[0] in SAFE_MODULES:
            try:
                return super().find_class(module, name)
            except (ImportError, AttributeError):
                pass
        return _stub_class(module, name)


stub_pickle = types.SimpleNamespace(
    Unpickler=StubUnpickler,
    load=lambda f, **kw: StubUnpickler(f, **kw).load(),
    loads=lambda b, **kw: StubUnpickler(io.BytesIO(b), **kw).load(),
    __name__="lipspot_stub_pickle")


def load_stub(path):
    return torch.load(path, map_location="cpu", pickle_module=stub_pickle, weights_only=False)


def plain(obj, depth=0):
    """Stubbed omegaconf / dataclass / Namespace trees -> plain Python values."""
    if depth > 60:
        return None
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if isinstance(obj, (list, tuple)):
        return [plain(x, depth + 1) for x in obj]
    if isinstance(obj, dict):
        return {str(k): plain(v, depth + 1) for k, v in obj.items()}
    if hasattr(obj, "__dict__") and not isinstance(obj, torch.Tensor):
        d = obj.__dict__
        if "_content" in d:                    # omegaconf DictConfig / ListConfig
            return plain(d["_content"], depth + 1)
        if "_val" in d:                        # omegaconf ValueNode
            return plain(d["_val"], depth + 1)
        if "_value_" in d:                     # Enum
            return plain(d["_value_"], depth + 1)
        if "_args" in d and d["_args"] and len(d) <= 2:
            return plain(d["_args"][0], depth + 1)
        return {k: plain(v, depth + 1) for k, v in d.items() if not k.startswith("_")}
    return None


def model_cfg(ckpt: dict) -> dict:
    """The fairseq model / task config of a checkpoint, as plain dicts."""
    out = {"model": {}, "task": {}}
    if "cfg" in ckpt and ckpt["cfg"] is not None:
        cfg = plain(ckpt["cfg"]) or {}
        out["model"] = cfg.get("model") or {}
        out["task"] = cfg.get("task") or {}
        w2v = out["model"].get("w2v_args")
        if isinstance(w2v, dict) and w2v.get("model"):      # fine-tuned: base cfg inside
            out["model"] = dict(w2v["model"], **{k: v for k, v in out["model"].items()
                                                 if k == "_name"})
            out["task"] = w2v.get("task") or out["task"]
    elif "args" in ckpt and ckpt["args"] is not None:
        out["model"] = plain(ckpt["args"]) or {}
        out["task"] = out["model"]
    return out


def state_of(ckpt: dict) -> collections.OrderedDict:
    sd = ckpt.get("model", ckpt)
    out = collections.OrderedDict()
    prefix = ""
    for p in PREFIXES:
        if any(k.startswith(p) for k in sd):
            prefix = p
            break
    for k, v in sd.items():
        if not isinstance(v, torch.Tensor):
            continue
        if prefix and not k.startswith(prefix):
            continue                           # decoder / CTC head of a fine-tuned model
        out[k[len(prefix):]] = v
    return out


def fold_weight_norm(g: torch.Tensor, v: torch.Tensor, dim: int = 2) -> torch.Tensor:
    dims = [d for d in range(v.ndim) if d != dim]
    return v * (g / v.norm(p=2, dim=dims, keepdim=True))


def convert_state(sd: dict) -> tuple:
    """fairseq names -> lipspot names. -> (state_dict, dropped keys)."""
    out, dropped = collections.OrderedDict(), []
    for k, v in sd.items():
        if k in PRETRAIN_ONLY or k.startswith("final_proj"):
            dropped.append(k)
            continue
        if k.endswith("pos_conv.0.weight_g") or k.endswith("pos_conv.0.weight_v"):
            continue
        out[k] = v
    g = sd.get("encoder.pos_conv.0.weight_g")
    v = sd.get("encoder.pos_conv.0.weight_v")
    if g is not None and v is not None:
        out["encoder.pos_conv.0.weight"] = fold_weight_norm(g, v, 2)
    return out, dropped


def arch_from(cfg: dict, sd: dict) -> dict:
    m = cfg.get("model", {})
    layers = 1 + max(int(k.split(".")[2]) for k in sd if k.startswith("encoder.layers."))
    dim = sd["post_extract_proj.weight"].shape[0]
    ffn = sd["encoder.layers.0.fc1.weight"].shape[0]
    heads = m.get("encoder_attention_heads") or {1024: 16, 768: 12}.get(dim)
    pos = sd["encoder.pos_conv.0.weight"].shape[-1]
    groups = dim // sd["encoder.pos_conv.0.weight"].shape[1]
    relu = "prelu" if "feature_extractor_video.resnet.frontend3D.2.weight" in sd else "relu"
    trunk = "feature_extractor_video.resnet.trunk."
    widths, blocks = [], []
    for i in range(1, 9):
        idx = {int(k[len(trunk):].split(".")[1]) for k in sd
               if k.startswith(f"{trunk}layer{i}.")}
        if not idx:
            break
        widths.append(int(sd[f"{trunk}layer{i}.0.conv1.weight"].shape[0]))
        blocks.append(len(idx))
    return {"layers": layers, "dim": dim, "ffn": ffn, "heads": int(heads), "pos_conv": pos,
            "pos_conv_groups": groups, "audio_dim": sd["feature_extractor_audio.proj.weight"].shape[1],
            "stem_channels": sd["feature_extractor_video.resnet.frontend3D.0.weight"].shape[0],
            "widths": widths, "blocks": blocks, "relu": relu,
            "modality_fuse": m.get("modality_fuse", "concat"),
            "layer_norm_first": m.get("layer_norm_first", True)}
