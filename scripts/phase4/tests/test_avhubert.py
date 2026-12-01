"""Plan §7.2 test 3 / gate G4 plumbing: the stub unpickler, weight-norm folding, the
fairseq -> lipspot key mapping under strict load, golden-output parity, and the native
AVKT localisation rule. (The real checkpoint and fairseq are not available here: G4 runs
on the Windows box / Colab.)"""
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import support  # noqa: F401
from lipspot.models.avhubert import convert as CV
from lipspot.models.avhubert.encoder import AVHubertEncoder
from lipspot.spotting.avkt_native import region

TINY = dict(layers=2, dim=32, ffn=64, heads=4, pos_conv=8, pos_conv_groups=4, audio_dim=104,
            stem_channels=8, widths=[8, 16, 24, 32], blocks=[1, 1, 1, 1])


def fake_fairseq_checkpoint(enc: AVHubertEncoder, path: Path, prefix=""):
    """A checkpoint shaped like fairseq's: weight-normed pos_conv, pretraining tensors,
    and a config made of classes from modules that do not exist here."""
    conv = enc.encoder.pos_conv[0]
    wn = nn.utils.weight_norm(nn.Conv1d(conv.in_channels, conv.out_channels,
                                        conv.kernel_size[0], padding=conv.padding[0],
                                        groups=conv.groups), name="weight", dim=2)
    sd = {prefix + k: v.clone() for k, v in enc.state_dict().items()
          if not k.startswith("encoder.pos_conv")}
    sd[prefix + "encoder.pos_conv.0.weight_g"] = wn.weight_g.detach().clone()
    sd[prefix + "encoder.pos_conv.0.weight_v"] = wn.weight_v.detach().clone()
    sd[prefix + "encoder.pos_conv.0.bias"] = conv.bias.detach().clone()
    sd[prefix + "mask_emb"] = torch.randn(enc.dim)
    sd[prefix + "final_proj.weight"] = torch.randn(4, enc.dim)
    sd[prefix + "label_embs_concat"] = torch.randn(10, 4)
    folded = (wn.weight_v * (wn.weight_g / wn.weight_v.norm(dim=(0, 1), keepdim=True))).detach()

    for name in ("omegaconf", "omegaconf.dictconfig", "omegaconf.nodes", "fairseq",
                 "fairseq.dataclass", "fairseq.dataclass.configs"):
        sys.modules[name] = types.ModuleType(name)

    class DictConfig:
        def __init__(self, content):
            self._content = content
            self._metadata = {"ref_type": "Any"}

    class AnyNode:
        def __init__(self, v):
            self._val = v

    class FairseqConfig:
        pass

    DictConfig.__module__, AnyNode.__module__ = "omegaconf.dictconfig", "omegaconf.nodes"
    FairseqConfig.__module__ = "fairseq.dataclass.configs"
    for c in (DictConfig, AnyNode, FairseqConfig):
        c.__qualname__ = c.__name__
    sys.modules["omegaconf.dictconfig"].DictConfig = DictConfig
    sys.modules["omegaconf.nodes"].AnyNode = AnyNode
    sys.modules["fairseq.dataclass.configs"].FairseqConfig = FairseqConfig
    marker = FairseqConfig()
    cfg = DictConfig({"model": DictConfig({"encoder_attention_heads": AnyNode(TINY["heads"]),
                                           "modality_fuse": AnyNode("concat"),
                                           "layer_norm_first": AnyNode(True)}),
                      "task": DictConfig({"image_mean": AnyNode(0.421),
                                          "image_std": AnyNode(0.165)}),
                      "extra": marker})
    try:
        torch.save({"model": sd, "cfg": cfg, "optimizer_history": []}, path)
    finally:
        for name in ("omegaconf", "omegaconf.dictconfig", "omegaconf.nodes", "fairseq",
                     "fairseq.dataclass", "fairseq.dataclass.configs"):
            sys.modules.pop(name, None)             # the loader must cope without them
    return folded


class Conversion(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.d, True)
        torch.manual_seed(0)

    def roundtrip(self, prefix):
        src = AVHubertEncoder(TINY).eval()
        folded = fake_fairseq_checkpoint(src, self.d / "ck.pt", prefix)
        with torch.no_grad():
            src.encoder.pos_conv[0].weight.copy_(folded)
        ck = CV.load_stub(self.d / "ck.pt")
        cfg = CV.model_cfg(ck)
        self.assertEqual(cfg["task"]["image_mean"], 0.421)
        sd, dropped = CV.convert_state(CV.state_of(ck))
        self.assertEqual(sorted(dropped), ["final_proj.weight", "label_embs_concat", "mask_emb"])
        arch = CV.arch_from(cfg, sd)
        self.assertEqual((arch["layers"], arch["dim"], arch["heads"]), (2, 32, 4))
        dst = AVHubertEncoder(arch).eval()
        dst.load_state_dict(sd, strict=True)
        v = torch.randn(1, 1, 7, 88, 88)
        a = torch.randn(1, 104, 7)
        with torch.no_grad():
            for vv, aa in ((v, a), (v, None), (None, a)):
                torch.testing.assert_close(dst.extract(vv, aa), src.extract(vv, aa))

    def test_pretrained_layout(self):
        self.roundtrip("")

    def test_finetuned_layout(self):
        self.roundtrip("encoder.w2v_model.")

    def test_stub_never_imports_unknown_modules(self):
        self.assertFalse(any(m.startswith(("fairseq", "omegaconf")) for m in sys.modules))
        cls = CV.StubUnpickler.find_class(CV.StubUnpickler(__import__("io").BytesIO(b"")),
                                          "builtins", "eval")
        self.assertTrue(issubclass(cls, CV.Stub))          # dangerous builtins are stubbed
        self.assertTrue(issubclass(CV.StubUnpickler.find_class(
            CV.StubUnpickler(__import__("io").BytesIO(b"")), "os", "system"), CV.Stub))

    def test_weight_norm_fold(self):
        wn = nn.utils.weight_norm(nn.Conv1d(8, 8, 4, groups=2), name="weight", dim=2)
        x = torch.randn(2, 8, 10)
        plain = nn.Conv1d(8, 8, 4, groups=2)
        with torch.no_grad():
            plain.weight.copy_(CV.fold_weight_norm(wn.weight_g, wn.weight_v, 2))
            plain.bias.copy_(wn.bias)
        torch.testing.assert_close(plain(x), wn(x))

    def test_convert_tool_and_parity(self):
        import convert_avhubert
        src = AVHubertEncoder(TINY).eval()
        folded = fake_fairseq_checkpoint(src, self.d / "ck.pt")
        with torch.no_grad():
            src.encoder.pos_conv[0].weight.copy_(folded)
        art = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, art, True)
        import os
        old = os.environ.get("LIPSPOT_ARTIFACTS")
        os.environ["LIPSPOT_ARTIFACTS"] = str(art)
        try:
            meta = convert_avhubert.convert(self.d / "ck.pt", self.d / "out", "tiny",
                                            lambda *_: None)
            self.assertEqual(meta["image_std"], 0.165)
            rng = np.random.default_rng(0)
            video = rng.standard_normal((1, 1, 5, 88, 88)).astype(np.float32)
            audio = rng.standard_normal((1, 104, 5)).astype(np.float32)
            with torch.no_grad():
                outs = {m: src.extract(torch.from_numpy(video) if "v" in m else None,
                                       torch.from_numpy(audio) if "a" in m else None).numpy()
                        for m in ("av", "v", "a")}
            np.savez(self.d / "golden.npz", video=video, audio=audio, **outs)
            res = convert_avhubert.parity(self.d / "out" / "tiny.pt", self.d / "golden.npz",
                                          1e-3, lambda *_: None)
            self.assertTrue(res["passed"], res)
            outs["av"] = outs["av"] + 0.01                     # a mapping error must fail
            np.savez(self.d / "bad.npz", video=video, audio=audio, **outs)
            bad = convert_avhubert.parity(self.d / "out" / "tiny.pt", self.d / "bad.npz",
                                          1e-3, lambda *_: None)
            self.assertFalse(bad["passed"])
        finally:
            if old is None:
                os.environ.pop("LIPSPOT_ARTIFACTS", None)
            else:
                os.environ["LIPSPOT_ARTIFACTS"] = old

    def test_lora_model_loads_converted_weights(self):
        import convert_avhubert
        from lipspot import models
        from lipspot.utils import config
        src = AVHubertEncoder(TINY).eval()
        fake_fairseq_checkpoint(src, self.d / "ck.pt")
        convert_avhubert.convert(self.d / "ck.pt", self.d / "out", "tiny", lambda *_: None)
        cfg = config.resolve("avhubert_lora", "lemma", "smoke",
                             cli={"model.checkpoint": str(self.d / "out" / "tiny.pt"),
                                  "model.allow_random_init": False})
        m = models.build("avhubert_lora", cfg, 5)
        self.assertEqual(len(m.base_sha256), 64)
        self.assertEqual(m.arch["dim"], 32)


class NativeRegion(unittest.TestCase):
    def test_region_around_argmax(self):
        a = np.array([0, .1, .2, .6, 1.0, .7, .2, .55, .1])
        self.assertEqual(region(a, 0.5, smooth=1), (3, 6))
        self.assertEqual(region(np.array([1.0]), 0.5, 1), (0, 1))


if __name__ == "__main__":
    unittest.main()
