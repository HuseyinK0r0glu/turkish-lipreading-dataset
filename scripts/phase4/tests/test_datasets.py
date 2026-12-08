"""Plan §7.2 tests 1-2 (data side): windows at clip edges / gaps / over-long words, fbank
alignment with negative offsets, the reproducible sample stream, subsets, GPU augment,
and the spawn DataLoader (Windows pickling) against the in-process one."""
import shutil
import unittest

import numpy as np
import torch

import support
from lipspot import contract as K, paths
from lipspot.datasets import fbank as FB, manifest as M
from lipspot.datasets.gpu_augment import GpuAugment, modality_mask
from lipspot.datasets.sampler import (BatchList, EpochStream, nested_fraction_mask,
                                      sync_quantile_mask)
from lipspot.datasets.windows import (WordWindows, collate, cropped_frac, make_loader,
                                      nearest_valid, window_index, word_center)
from lipspot.utils.seed import step_generator

AUG = {"pad": 4, "flip_p": 0.5, "brightness": 0.2, "contrast": 0.2, "time_masks": 2,
       "time_mask_max": 5}


class Windows(unittest.TestCase):
    def test_clip_edges(self):
        idx, valid = window_index(center=2, W=9, n=20)
        self.assertEqual(list(idx), [0, 0, 0, 0, 1, 2, 3, 4, 5, 6][1:])
        self.assertEqual(int(valid.sum()), 7)
        idx, valid = window_index(center=19, W=5, n=20)
        self.assertEqual(list(idx), [17, 18, 19, 19, 19])
        self.assertEqual(list(valid), [True, True, True, False, False])

    def test_good_gaps_use_nearest_valid(self):
        good = np.ones(12, bool)
        good[[4, 5, 6]] = False
        np.testing.assert_array_equal(nearest_valid(good), [0, 1, 2, 3, 3, 3, 7, 7, 8, 9, 10, 11])
        idx, valid = window_index(center=5, W=5, n=12, good=good)
        self.assertEqual(list(idx), [3, 3, 3, 7, 7])
        self.assertEqual(list(valid), [True, False, False, False, True])

    def test_overlong_word_is_cropped_symmetrically(self):
        c0, c1 = 10, 41                        # 31-frame core in a W=19 window
        c = int(word_center(c0, c1))
        self.assertEqual(c, 25)
        self.assertAlmostEqual(cropped_frac(c0, c1, c, 19), 1 - 19 / 31)
        self.assertEqual(cropped_frac(10, 20, int(word_center(10, 20)), 29), 0.0)


class OnFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        support.fixture_root()
        support.temp_artifacts()
        cls.ci = M.class_index("lemma")
        cls.train = M.load_words("train", cls.ci)

    def test_word_window_pixels(self):
        ds = WordWindows(self.train, 29)
        for row in range(0, len(self.train), 7):
            video, meta = ds[(row, 1)]
            self.assertEqual(tuple(video.shape), (29, 88, 88))
            self.assertEqual(video.dtype, torch.uint8)
            full = np.load(paths.resolve(self.train.npz_paths[self.train.npz_id[row]]))
            c = int(word_center(self.train.core0[row], self.train.core1[row])) + 1
            idx, valid = window_index(c, 29, len(full["good"]), full["good"])
            np.testing.assert_array_equal(video.numpy(), full["frames"][idx])
            self.assertAlmostEqual(float(meta[1]), valid.mean(), places=5)
            self.assertEqual(int(meta[0]), self.train.label[row])
        edge = np.flatnonzero(self.train.core0 < 14)
        self.assertGreater(len(edge), 0)
        self.assertLess(float(ds[int(edge[0])][1][1]), 1.0)   # off-clip frames counted

    def test_fbank_extract_and_alignment(self):
        if not shutil.which("ffmpeg"):
            self.skipTest("ffmpeg not on PATH")
        import extract_fbank
        out = extract_fbank.run(workers=0, limit=6, rep=lambda *_: None)
        self.assertEqual(out["with_audio"], 6)
        idx = M.read_csv(paths.cache() / "clip_index.csv")
        r = idx.iloc[0]
        fb = np.load(paths.cache() / r.fbank_file)
        self.assertEqual(fb.shape[1], K.FBANK_DIM)
        self.assertEqual(fb.dtype, np.float16)
        # the audio covers the video timeline shifted by the offset (fixture: +0.2 s tail)
        self.assertGreaterEqual(len(fb) + 8, int(r.T_frames))
        again = extract_fbank.run(workers=0, limit=6, rep=lambda *_: None)   # resumable
        self.assertEqual(again["with_audio"], 6)

    def test_take_rows_negative_offset(self):
        fb = np.arange(10 * K.FBANK_DIM, dtype=np.float16).reshape(10, K.FBANK_DIM)
        rows = FB.take_rows(fb, 0, 4, offset=-3)          # audio rows 3..6
        np.testing.assert_array_equal(rows[:, 0], fb[3:7, 0])
        rows = FB.take_rows(fb, 0, 4, offset=2)           # rows -2..1 -> edge-padded
        np.testing.assert_array_equal(rows[:, 0], fb[[0, 0, 0, 1], 0])
        rows = FB.take_rows(fb, 8, 12, offset=-1)         # rows 9..12 -> 9 repeated
        np.testing.assert_array_equal(rows[:, 0], fb[[9, 9, 9, 9], 0])

    def test_tone_lands_in_its_filter(self):
        t = np.arange(16000) / 16000
        lo = FB.fbank_from_wave((8000 * np.sin(2 * np.pi * 300 * t)).astype(np.int16))
        hi = FB.fbank_from_wave((8000 * np.sin(2 * np.pi * 5000 * t)).astype(np.int16))
        self.assertEqual(lo.shape, (25, K.FBANK_DIM))
        band = lambda f: int(np.argmax(f[:, :K.FBANK_FILTERS].astype(np.float32).mean(0)))  # noqa
        self.assertLess(band(lo), band(hi))
        np.testing.assert_array_equal(FB.stack(np.ones((5, 2))).shape, (2, 8))


class Sampler(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.labels = np.repeat(np.arange(5), [400, 100, 25, 9, 1])
        rng.shuffle(self.labels)

    def test_pure_function_of_seed_and_epoch(self):
        s = EpochStream(self.labels, 5, seed=7, steps_per_epoch=30, batch=16, jitter=2)
        a, b = s.epoch(3), s.epoch(3)
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])
        self.assertFalse(np.array_equal(s.epoch(4)[0], a[0]))
        s2 = EpochStream(self.labels, 5, seed=7, steps_per_epoch=30, batch=16, jitter=2)
        full = list(s2.batches(3))
        resumed = list(s2.batches(3, start_step=11))
        self.assertEqual(full[11:], resumed)
        self.assertTrue(np.all(np.abs(a[1]) <= 2))

    def test_class_sqrt(self):
        s = EpochStream(self.labels, 5, seed=1, steps_per_epoch=2000, batch=50)
        rows, _ = s.epoch(0)
        freq = np.bincount(self.labels[rows], minlength=5) / len(rows)
        expect = np.sqrt([400, 100, 25, 9, 1])
        expect /= expect.sum()
        np.testing.assert_allclose(freq, expect, atol=0.01)

    def test_subset_rows_only(self):
        rows = np.flatnonzero(self.labels < 3)
        s = EpochStream(self.labels, 5, seed=1, steps_per_epoch=50, batch=10, rows=rows)
        self.assertTrue(np.isin(s.epoch(0)[0], rows).all())

    def test_nested_fraction(self):
        rng = np.random.default_rng(1)
        spk = rng.integers(0, 4, 4000)
        lab = rng.integers(0, 10, 4000)
        masks = [nested_fraction_mask(spk, lab, p, seed=5) for p in (0.25, 0.5, 0.75, 1.0)]
        for a, b in zip(masks, masks[1:]):
            self.assertTrue(np.all(b[a]))              # nested
        for p, m in zip((0.25, 0.5, 0.75), masks):
            self.assertAlmostEqual(m.mean(), p, delta=0.02)
            for s in range(4):                        # stratified: per speaker share kept
                self.assertAlmostEqual(m[spk == s].mean(), p, delta=0.04)

    def test_sync_quantile_per_speaker(self):
        spk = np.repeat([0, 1], 1000)
        conf = np.r_[np.linspace(2.5, 4, 1000), np.linspace(6, 9, 1000)]
        m = sync_quantile_mask(spk, conf, 0.5)
        self.assertAlmostEqual(m[spk == 0].mean(), 0.5, delta=0.01)
        self.assertAlmostEqual(m[spk == 1].mean(), 0.5, delta=0.01)   # mix preserved
        self.assertTrue(sync_quantile_mask(spk, conf, 0.0).all())


class Augment(unittest.TestCase):
    def test_deterministic_per_step(self):
        aug = GpuAugment(AUG, 0.4, 0.2)
        x = torch.randint(0, 256, (6, 29, 88, 88), dtype=torch.uint8)
        a = aug.train(x, step_generator(1, 2, 3))
        b = aug.train(x, step_generator(1, 2, 3))
        c = aug.train(x, step_generator(1, 2, 4))
        self.assertTrue(torch.equal(a, b))
        self.assertFalse(torch.equal(a, c))
        self.assertEqual(a.shape, x.shape)
        e = aug.eval(x)
        self.assertTrue(torch.allclose(e, (x.float() / 255 - 0.4) / 0.2))

    def test_crop_is_a_shift(self):
        aug = GpuAugment(dict(AUG, flip_p=0, brightness=0, contrast=0, time_masks=0), 0, 1)
        x = torch.randint(0, 256, (3, 5, 88, 88), dtype=torch.uint8)
        y = aug.train(x, step_generator(0, 0, 0))
        d = aug.draws(3, 5, step_generator(0, 0, 0))
        for i in range(3):
            dy, dx = int(d["oy"][i]) - 4, int(d["ox"][i]) - 4
            ref = x[i].float() / 255
            core = ref[:, max(0, dy) + 4:84 + min(0, dy), max(0, dx) + 4:84 + min(0, dx)]
            got = y[i][:, max(0, -dy) + 4:84 - max(0, dy), max(0, -dx) + 4:84 - max(0, dx)]
            self.assertTrue(torch.allclose(core, got[:, :core.shape[1], :core.shape[2]]))

    def test_modality_mask_never_both(self):
        for step in range(300):
            m = modality_mask(4, "av", 0.25, 0.25, step_generator(0, 0, step), train=True)
            self.assertTrue(m.any(1).all())
        self.assertFalse(modality_mask(2, "v", .25, .25, step_generator(0, 0, 0), True)[:, 1].any())


class SpawnLoader(unittest.TestCase):
    """The smoke DataLoader runs with spawn workers to reproduce Windows pickling."""

    @classmethod
    def setUpClass(cls):
        support.fixture_root()
        support.temp_artifacts()

    def test_spawn_equals_inprocess(self):
        ci = M.class_index("lemma")
        table = M.load_words("train", ci)
        s = EpochStream(table.label, len(ci), seed=3, steps_per_epoch=4, batch=8, jitter=2)
        ds = WordWindows(table, 29)
        ref = [b for b in make_loader(ds, batch_sampler=BatchList(s.batches(0)), workers=0)]
        got = [b for b in make_loader(ds, batch_sampler=BatchList(s.batches(0)), workers=2)]
        self.assertEqual(len(ref), 4)
        for (v1, m1), (v2, m2) in zip(ref, got):
            self.assertTrue(torch.equal(v1, v2))
            self.assertTrue(torch.equal(m1, m2))

    def test_bench_loader_runs(self):
        import bench_loader
        out = bench_loader.run([0], batches=3, batch=8, rep=lambda *_: None)
        self.assertGreater(out["best"]["samples_per_s"], 0)
        self.assertTrue((paths.cache() / "loader_bench.json").exists())


if __name__ == "__main__":
    unittest.main()
