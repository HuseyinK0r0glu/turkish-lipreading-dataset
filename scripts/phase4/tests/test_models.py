"""Plan §7.2 test 3 (models): shapes, dtypes, L2-normalised embeddings, CPU backward for
every model; LoRA gradients only on adapters; masked branch loss for AV models."""
import unittest

import torch

import support  # noqa: F401
from lipspot import models
from lipspot.utils import config

K = 7


def batch(B=2, W=19, audio=False):
    v = torch.randn(B, W, 88, 88)
    a = torch.randn(B, W, 104) if audio else None
    return v, a


class Models(unittest.TestCase):
    def check(self, name, audio=False, W=19):
        cfg = config.resolve(name, "lemma", "smoke")
        m = models.build(name, cfg, K)
        v, a = batch(W=W, audio=audio)
        mask = torch.tensor([[True, audio]] * 2)
        out = m(v, a, mask)
        self.assertEqual(tuple(out.logits.shape), (2, K))
        self.assertEqual(out.embedding.dtype, torch.float32)
        torch.testing.assert_close(out.embedding.norm(dim=1), torch.ones(2), rtol=1e-4, atol=1e-4)
        loss, _ = m.loss(out, torch.tensor([1, 3]), mask, 0.1, 0.5)
        loss.backward()
        grads = [p.grad for p in m.parameters() if p.requires_grad]
        self.assertTrue(any(g is not None and g.abs().sum() > 0 for g in grads))
        return m

    def test_conv3d_bigru(self):
        self.check("conv3d_bigru")
        self.check("conv3d_bigru", W=49)

    def test_resnet_mstcn(self):
        self.check("resnet_mstcn")

    def test_swinlip(self):
        self.check("swinlip")

    def test_avkt_both_heads(self):
        for head in ("class_queries", "cls_token"):
            cfg = config.resolve("avkt", "lemma", "smoke", cli={"model.head": head})
            m = models.build("avkt", cfg, K)
            v, a = batch(audio=True)
            out = m(v, a, torch.tensor([[True, True]] * 2), need_attn=True)
            self.assertEqual(tuple(out.logits.shape), (2, K))
            self.assertEqual(out.embedding.shape[1], 2 * cfg["model"]["d_model"])
            self.assertEqual(tuple(out.extras["attn_v"].shape), (2, K, 19))
            if head == "cls_token":                      # class-agnostic map
                self.assertTrue(torch.equal(out.extras["attn_v"][:, 0], out.extras["attn_v"][:, 3]))
            ov = m(v, None, torch.tensor([[True, False]] * 2))       # V-only inference
            self.assertEqual(ov.embedding.shape[1], cfg["model"]["d_model"])
            loss, _ = m.loss(out, torch.tensor([1, 2]), None, 0.1, 0.5)
            loss.backward()
            self.check("avkt", audio=True)

    def test_avkt_masked_branch_loss(self):
        cfg = config.resolve("avkt", "lemma", "smoke")
        m = models.build("avkt", cfg, K)
        v, a = batch(audio=True)
        y = torch.tensor([1, 2])
        out = m(v, None, torch.tensor([[True, False]] * 2))   # audio dropped this batch
        self.assertTrue(torch.allclose(out.logits, out.extras["logits_v"]))   # gate -> video
        loss, parts = m.loss(out, y, None, 0.0, 0.5)
        self.assertIn("logits_v", parts)
        self.assertNotIn("logits_a", parts)                    # no loss on the dropped branch
        loss.backward()
        self.assertTrue(all(p.grad is None or p.grad.abs().sum() == 0
                            for p in m.abranch.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                            for p in m.vbranch.parameters()))
        out = m(None, a, torch.tensor([[False, True]] * 2))   # video dropped
        loss, parts = m.loss(out, y, None, 0.0, 0.5)
        self.assertEqual(set(parts), {"fused", "logits_a"})

    def test_avhubert_lora_grads_only_on_adapters(self):
        cfg = config.resolve("avhubert_lora", "lemma", "smoke",
                             cli={"model.unfreeze_frontend_last_stage": False,
                                  "model.unfreeze_layer_norms": False})
        m = models.build("avhubert_lora", cfg, K)
        trainable = {n for n, p in m.named_parameters() if p.requires_grad}
        self.assertTrue(trainable)
        self.assertTrue(all("lora_" in n or n.startswith("fc.") for n in trainable), trainable)
        self.assertEqual(m.n_lora, 5 * cfg["model"]["layers"])
        m.train()
        res = m.encoder.feature_extractor_video.resnet
        self.assertFalse(res.frontend3D[1].training)          # frozen BN stays in eval
        v, a = batch(audio=True)
        out = m(v, a, torch.tensor([[True, True]] * 2))
        out.logits.sum().backward()
        for n, p in m.named_parameters():
            if not p.requires_grad:
                self.assertIsNone(p.grad, n)
        lora_b = [p for n, p in m.named_parameters() if n.endswith("lora_B")]
        self.assertTrue(any(p.grad.abs().sum() > 0 for p in lora_b))
        from lipspot.trainers.checkpoint import model_state
        saved = model_state(m)
        self.assertEqual(set(saved), trainable)                # trainable tensors only
        for mod in ("av", "v", "a"):
            o = m(v if "v" in mod else None, a if "a" in mod else None)
            self.assertEqual(tuple(o.logits.shape), (2, K))

    def test_avhubert_random_base_is_reproducible(self):
        """Checkpoints hold only trainable tensors: a random (smoke) base must be rebuilt
        identically at evaluation, whatever the global RNG did in between."""
        cfg = config.resolve("avhubert_lora", "lemma", "smoke")
        torch.manual_seed(1)
        a = models.build("avhubert_lora", cfg, K)
        torch.manual_seed(2)
        b = models.build("avhubert_lora", cfg, K)
        for (n, p), (_, q) in zip(a.encoder.named_parameters(), b.encoder.named_parameters()):
            if not p.requires_grad:
                self.assertTrue(torch.equal(p, q), n)

    def test_full_size_architectures(self):
        """The real (non-smoke) configs build and give the plan's embedding sizes."""
        expect = {"conv3d_bigru": 512, "resnet_mstcn": 768, "swinlip": 768}
        for name, dim in expect.items():
            cfg = config.resolve(name, "lemma", "full")
            m = models.build(name, cfg, 496).eval()
            with torch.no_grad():
                out = m(torch.randn(1, 3, 88, 88))
            self.assertEqual(out.embedding.shape, (1, dim), name)
            self.assertEqual(out.logits.shape, (1, 496), name)

    def test_swin_window_attention_matches_explicit_softmax(self):
        from lipspot.models.swinlip import SwinBlock, window_partition
        blk = SwinBlock(8, 2, 11, 5, 22, 0.0).eval()
        att = blk.attn
        x = torch.randn(3 * 4, 121, 8)                     # 3 images x 4 windows
        N, h = 121, 2
        qkv = att.qkv(x).view(12, N, 3, h, 4).permute(2, 0, 3, 1, 4)
        a = (qkv[0] * att.scale) @ qkv[1].transpose(-2, -1)
        bias = att.rel_bias[att.rel_index.reshape(-1)].view(N, N, -1).permute(2, 0, 1)
        a = (a + bias[None]).view(3, 4, h, N, N) + blk.mask[None, :, None]
        ref = att.proj((a.view(12, h, N, N).softmax(-1) @ qkv[2]).transpose(1, 2).reshape(12, N, 8))
        torch.testing.assert_close(att(x, blk.mask), ref, rtol=1e-4, atol=1e-5)
        self.assertEqual(int((blk.mask != 0).any(-1).any(-1).sum()), 3)   # 3 of 4 windows masked

    def test_resnet18_grids(self):
        from lipspot.models.frontends import VisualResNet, to_frames
        v = VisualResNet(64, [64, 128, 256, 512], [2, 2, 2, 2])
        x = to_frames(v.stem(torch.randn(1, 2, 88, 88)))
        sizes = [x.shape[-1]]
        for i in range(4):
            x = getattr(v.trunk, f"layer{i + 1}")(x)
            sizes.append(x.shape[-1])
        self.assertEqual(sizes, [22, 22, 11, 6, 3])

    def test_swin_token_grids(self):
        from lipspot.models.swinlip import PatchMerging, SwinBlock
        cfg = config.resolve("swinlip", "lemma", "full")
        m = models.build("swinlip", cfg, 10)
        res = [b.res for b in m.stages if isinstance(b, SwinBlock)]
        wins = [b.ws for b in m.stages if isinstance(b, SwinBlock)]
        shifts = [b.shift for b in m.stages if isinstance(b, SwinBlock)]
        self.assertEqual(res, [22, 22, 11, 11, 6, 6, 6, 6])
        self.assertEqual(wins, [11, 11, 11, 11, 6, 6, 6, 6])
        self.assertEqual(shifts, [0, 5, 0, 0, 0, 0, 0, 0])
        self.assertEqual(sum(isinstance(b, PatchMerging) for b in m.stages), 2)


if __name__ == "__main__":
    unittest.main()
