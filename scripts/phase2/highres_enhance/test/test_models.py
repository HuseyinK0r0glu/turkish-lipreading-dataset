"""Model backends: clear errors for missing/corrupt weights, no CPU fallback for GPU-only
models, the SeedVR2 external path against a FAKE inference_cli.py, FlashVSR padding math.

The fake SeedVR2 CLI mimics the real one's interface (flags, PNG naming) with a bicubic
resize, so the subprocess / frame-count / alignment / resize logic is tested on CPU.
The real SeedVR2 and FlashVSR are NOT exercised here (they need CUDA): see REPORT.
"""
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # scripts/phase2

from highres_enhance import common as C  # noqa: E402

try:
    import cv2
    import numpy as np
    import torch
    import spandrel  # noqa: F401  -- SR environment only (the repo env lacks it)
    import torchvision  # noqa: F401
    HAVE = True
except ImportError:
    HAVE = False

FAKE_CLI = textwrap.dedent('''
    import argparse, sys
    from pathlib import Path
    import cv2
    p = argparse.ArgumentParser()
    p.add_argument("input"); p.add_argument("--output"); p.add_argument("--output_format")
    p.add_argument("--resolution", type=int); p.add_argument("--batch_size"); p.add_argument("--uniform_batch_size", action="store_true")
    p.add_argument("--dit_model"); p.add_argument("--model_dir"); p.add_argument("--cuda_device"); p.add_argument("--seed")
    p.add_argument("--drop", action="store_true"); p.add_argument("--shift", action="store_true"); p.add_argument("--odd", action="store_true")
    a = p.parse_args()
    cap = cv2.VideoCapture(a.input); frames = []
    while True:
        ok, f = cap.read()
        if not ok: break
        frames.append(f)
    if not frames: sys.exit("could not read " + a.input)
    if a.shift: frames = frames[2:] + frames[-2:]
    if a.drop: frames = frames[:-1]
    stem = Path(a.input).stem
    out = Path(a.output) / stem; out.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]; s = a.resolution / min(h, w)
    size = (round(w * s) + (2 if a.odd else 0), round(h * s))
    for i, f in enumerate(frames):
        cv2.imwrite(str(out / f"{stem}_{i:05d}.png"), cv2.resize(f, size, interpolation=cv2.INTER_CUBIC))
''')


@unittest.skipUnless(HAVE, "needs the SR environment")
class ModelErrorTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="hre_models_"))
        (self.tmp / "data").mkdir()
        C.configure_guard(self.tmp / "out", self.tmp / "data")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def cfg(self, **kw):
        from highres_enhance.sr_models import SRConfig
        return SRConfig(weights_dir=self.tmp / "weights", **kw)

    def test_missing_weights_message(self):
        from highres_enhance.sr_models import ModelUnavailable, make_backend
        for m in ("realesrgan_x4plus", "realesr_general_x4v3", "basicvsrpp"):
            with self.assertRaisesRegex(ModelUnavailable, "download_weights"):
                make_backend(m, self.cfg()).check_available()

    def test_corrupt_weights(self):
        from highres_enhance.sr_models import ModelUnavailable, make_backend
        p = self.tmp / "weights" / "realesrgan" / "realesr-general-x4v3.pth"
        p.parent.mkdir(parents=True)
        p.write_bytes(b"<html>rate limited</html>")
        with self.assertRaisesRegex(ModelUnavailable, "too small"):
            make_backend("realesr_general_x4v3", self.cfg()).check_available()
        p.write_bytes(np.random.default_rng(0).integers(0, 255, 5_000_000, dtype=np.uint8).tobytes())
        with self.assertRaisesRegex(ModelUnavailable, "sha256 mismatch"):
            make_backend("realesr_general_x4v3", self.cfg()).check_available()
        b = make_backend("realesr_general_x4v3", self.cfg(full_hash=False))
        b.check_available()  # size OK, hash skipped ...
        with self.assertRaisesRegex(ModelUnavailable, "cannot load"):
            b.load("cpu")      # ... but loading the garbage fails clearly

    def test_gpu_only_models_refuse_cpu(self):
        from highres_enhance.sr_models import make_backend
        for m in ("seedvr2", "flashvsr"):
            with self.assertRaisesRegex(C.DeviceError, "no CPU fallback"):
                make_backend(m, self.cfg()).check_device("cpu")

    @unittest.skipIf(HAVE and torch.cuda.is_available(), "this machine has CUDA")
    def test_cuda_requested_without_cuda(self):
        with self.assertRaisesRegex(C.DeviceError, "--device cpu"):
            C.require_device("cuda")

    def test_bad_seedvr2_batch(self):
        from highres_enhance.sr_models import make_backend
        with self.assertRaisesRegex(ValueError, "4n\\+1"):
            make_backend("seedvr2", self.cfg(seedvr2_batch=8))

    def test_flashvsr_padding_math(self):
        from highres_enhance import flashvsr_driver as D
        for n in (1, 13, 21, 22, 75, 182):
            F = D.padded_frame_count(n)
            self.assertEqual((F - 1) % 8, 0)
            self.assertGreaterEqual(F - 4, n)
            self.assertGreaterEqual(F, D.MIN_FRAMES)
            self.assertLess(F - 4 - n, 8 + max(0, D.MIN_FRAMES - 4 - n))
        self.assertEqual(D.pad_spatial(96, 130), (0, 30))

    def test_basicvsrpp_window_shrinks_on_oom(self):
        from highres_enhance.sr_models import make_backend
        b = make_backend("basicvsrpp", self.cfg(bvsr_window=16, bvsr_context=4))
        b.device = "cpu"
        ok_calls = []

        def fake_infer(clip):  # pretend the GPU fits at most 6 frames
            if len(clip) > 6:
                raise torch.cuda.OutOfMemoryError("simulated")
            ok_calls.append(len(clip))
            return [np.repeat(np.repeat(f, 4, 0), 4, 1) for f in clip]
        b._infer = fake_infer
        frames = [np.full((8, 8, 3), k, np.uint8) for k in range(23)]  # pixel value = frame index
        out = list(b.upscale_stream(iter(frames), len(frames), None))
        self.assertEqual([int(o[0, 0, 0]) for o in out], list(range(23)))  # every frame once, in order
        self.assertEqual(out[0].shape, (32, 32, 3))
        self.assertGreater(b.oom_retries, 0)
        self.assertLessEqual(max(ok_calls), 6)
        self.assertEqual(b.describe()["window_used"], b.window_used)

    def test_flashvsr_reports_missing_repo(self):
        from highres_enhance.sr_models import ModelUnavailable, make_backend
        with self.assertRaisesRegex(ModelUnavailable, "repository"):
            make_backend("flashvsr", self.cfg(flashvsr_repo=self.tmp / "nope", flashvsr_python=Path(sys.executable)))\
                .check_available()


@unittest.skipUnless(HAVE, "needs the SR environment")
class FakeSeedVR2Test(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="hre_seedvr2_"))
        (self.tmp / "data").mkdir()
        self.scratch = self.tmp / "out" / "wd"
        C.configure_guard(self.tmp / "out", self.tmp / "data")
        self.repo = self.tmp / "fake_seedvr2"
        self.repo.mkdir()
        (self.repo / "inference_cli.py").write_text(FAKE_CLI, encoding="utf-8")
        w = self.tmp / "weights" / "seedvr2"
        w.mkdir(parents=True)
        for name, size in (("seedvr2_ema_3b_fp8_e4m3fn.safetensors", 1_100_000_000),
                           ("ema_vae_fp16.safetensors", 200_000_000)):
            with open(w / name, "wb") as f:  # sparse placeholder: passes the size floor, no disk used
                f.truncate(size)
        rng = np.random.default_rng(0)
        base = cv2.resize(rng.integers(0, 255, (12, 16, 3), dtype=np.uint8), (64, 48), interpolation=cv2.INTER_CUBIC)
        self.frames = [np.roll(base, k * 3, axis=1) for k in range(14)]

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def backend(self, extra=()):
        from highres_enhance.sr_models import SRConfig, make_backend
        cfg = SRConfig(weights_dir=self.tmp / "weights", seedvr2_repo=self.repo, seedvr2_python=Path(sys.executable),
                       seedvr2_extra=list(extra), full_hash=False, seedvr2_scale=2)
        b = make_backend("seedvr2", cfg)
        b.check_available()
        b.device = "cuda:0"  # subprocess path only; the fake CLI never touches a GPU
        return b

    def run_b(self, b):
        C.ensure_dir(self.scratch)
        return list(b.upscale_stream(iter(self.frames), len(self.frames), self.scratch))

    def test_happy_path(self):
        out = self.run_b(self.backend())
        self.assertEqual(len(out), len(self.frames))
        self.assertEqual(out[0].shape, (96, 128, 3))

    def test_size_mismatch_is_resized(self):
        out = self.run_b(self.backend(["--odd"]))
        self.assertEqual(out[0].shape, (96, 128, 3))

    def test_wrong_frame_count(self):
        with self.assertRaisesRegex(RuntimeError, "wrote 13 frames for 14"):
            self.run_b(self.backend(["--drop"]))

    def test_temporal_shift_detected(self):
        from highres_enhance.sr_models import TemporalMisalignment
        with self.assertRaises(TemporalMisalignment):
            self.run_b(self.backend(["--shift"]))

    def test_missing_flags_in_help(self):
        from highres_enhance.sr_models import ModelUnavailable, SeedVR2Backend, SRConfig
        (self.repo / "inference_cli.py").write_text("import argparse; argparse.ArgumentParser().parse_args()\n",
                                                     encoding="utf-8")
        SeedVR2Backend._help_cache.clear()
        cfg = SRConfig(weights_dir=self.tmp / "weights", seedvr2_repo=self.repo, seedvr2_python=Path(sys.executable),
                       full_hash=False)
        with self.assertRaisesRegex(ModelUnavailable, "lacks flags"):
            SeedVR2Backend(cfg).check_available()
        SeedVR2Backend._help_cache.clear()

    def test_command_line(self):
        b = self.backend()
        cmd = [str(c) for c in b.build_command(Path(sys.executable), self.repo / "inference_cli.py",
                                               Path("in.mkv"), Path("outdir"), 48, 64)]
        for flag, val in (("--resolution", "96"), ("--output_format", "png"), ("--cuda_device", "0"),
                          ("--dit_model", "seedvr2_ema_3b_fp8_e4m3fn.safetensors")):
            self.assertEqual(cmd[cmd.index(flag) + 1], val)


@unittest.skipUnless(HAVE, "needs the SR environment")
class RealWeightsTest(unittest.TestCase):
    """Only if the weights were downloaded to the default folder."""

    def test_basicvsrpp_strict_load_and_beats_bicubic_on_bi(self):
        from highres_enhance import sanity as S
        from highres_enhance.sr_models import SRConfig, make_backend
        if not (C.DEFAULT_WEIGHTS_DIR / "basicvsrpp").exists():
            self.skipTest("BasicVSR++ weights not downloaded")
        tmp = Path(tempfile.mkdtemp(prefix="hre_bvsr_"))
        try:
            (tmp / "data").mkdir()
            C.configure_guard(tmp / "out", tmp / "data")
            b = make_backend("basicvsrpp", SRConfig(full_hash=False))
            b.check_available()
            b.load("cpu")
            rng = np.random.default_rng(3)
            base = cv2.GaussianBlur(rng.integers(0, 255, (300, 300, 3), dtype=np.uint8), (0, 0), 2.0)
            seq = [np.ascontiguousarray(base[k:k + 256, k:k + 256]) for k in range(6)]
            res = S.run_sanity(b, seq, tmp)
            self.assertTrue(res["passed"], res)
        finally:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
