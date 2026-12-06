"""models.build(name, cfg, n_classes) -> LipModel (plan §4.1).

BUILD_CALLS counts constructions in this process: re-scoring from persisted embeddings
(eval stage, `--gt verified`) must make zero model calls, and the tests check it.
"""
import importlib

REGISTRY = {
    "conv3d_bigru": ("conv3d_bigru", "Conv3dBiGRU"),
    "resnet_mstcn": ("resnet_mstcn", "ResNetMSTCN"),
    "swinlip": ("swinlip", "SwinLip"),
    "avkt": ("avkt", "AVKT"),
    "avhubert_lora": ("avhubert.lora", "AVHubertLoRA"),
}
BUILD_CALLS = 0


def build(name: str, cfg: dict, n_classes: int):
    global BUILD_CALLS
    if name not in REGISTRY:
        raise SystemExit(f"unknown model '{name}'")
    module, cls = REGISTRY[name]
    BUILD_CALLS += 1
    mod = importlib.import_module(f"{__name__}.{module}")
    return getattr(mod, cls)(cfg, n_classes)


def count_parameters(model) -> dict:
    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(train)}
