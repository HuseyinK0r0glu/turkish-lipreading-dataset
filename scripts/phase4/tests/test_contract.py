"""Plan §7.2 test 1 (contract): core-span math, hashed paths, manifests, G0 audit."""
import unittest

import numpy as np

import support
from lipspot import contract as K, paths
from lipspot.datasets import crops, manifest as M


class FrameMath(unittest.TestCase):
    def test_bankers_rounding_ties(self):
        # 0.02 s grid: 0.1 s = 2.5 frames -> 2 (even), 0.14 s = 3.5 -> 4
        self.assertEqual(K.frame_of(0.1), 2)
        self.assertEqual(K.frame_of(0.14), 4)
        self.assertEqual(K.frame_of(0.22), 6)    # 5.5 -> 6

    def test_core_span_clamps(self):
        c0, c1 = K.core_span([0.04, 1.0, 1.0], [0.3, 1.0, 9.0], [-3, 2, 0], [20, 60, 100])
        self.assertEqual(list(c0), [0, 27, 25])
        self.assertEqual(list(c1), [5, 28, 100])   # f1 = f0+1; last clamped to frame_end

    def test_hashed_path_is_short(self):
        long = "data/lip_crops/" + "x" * 300 + ".npz"
        rel = K.fbank_rel(long, "cuneyt_ozdemir")
        self.assertLess(len(rel), 60)
        self.assertEqual(rel, K.fbank_rel(long, "cuneyt_ozdemir"))
        # worst case under a deep Windows artifact root still fits MAX_PATH (260)
        self.assertLess(len("C:/Users/project2026/turkish-lipreading-dataset/artifacts/"
                            "phase4/cache/") + len(rel), 200)


class OnFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        support.fixture_root()
        support.temp_artifacts()

    def test_core_reproduces_frame_range(self):
        ci = M.class_index("lemma")
        n_checked = 0
        for split in K.SPLITS:
            t = M.load_words(split, ci)
            full = t.track_ok == 1
            self.assertTrue(full.all())          # Phase 3 keeps track_ok == 1 only
            deep = t.core0 >= K.PAD_FRAMES
            np.testing.assert_array_equal((t.core0 - t.frame_start)[deep], K.PAD_FRAMES)
            for i in range(len(t)):
                T = crops.npz_length(paths.resolve(t.npz_paths[t.npz_id[i]]))
                self.assertEqual(t.frame_end[i], min(T, t.core1[i] + K.PAD_FRAMES))
                self.assertEqual(t.frame_start[i], max(0, t.core0[i] - K.PAD_FRAMES))
                n_checked += 1
        self.assertGreater(n_checked, 100)

    def test_class_index_by_name(self):
        ci = M.class_index("surface")
        vocab_order = M.read_csv(paths.phase3() / "vocab_surface.csv")["class"].tolist()
        self.assertEqual(ci.names, sorted(vocab_order))
        self.assertNotEqual(ci.names, vocab_order)   # fixture vocab is ordered by train_n
        self.assertIn("istanbul'da", ci.index)
        self.assertIn("ılık", ci.index)
        cache = paths.cache() / "classes_surface.json"
        self.assertTrue(cache.exists())

    def test_tables_are_arrays(self):
        t = M.load_words("train", M.class_index("lemma"))
        for name in ("npz_id", "label", "core0", "core1", "speaker", "offset"):
            self.assertIsInstance(getattr(t, name), np.ndarray)
        s = M.load_sentences("test")
        self.assertTrue((s.n_frames > 0).all())

    def test_read_npz_prefix(self):
        t = M.load_words("train", M.class_index("lemma"))
        p = paths.resolve(t.npz_paths[0])
        full = np.load(p)
        fr, good, T = crops.read_npz(p, stop=17)
        self.assertEqual(T, full["frames"].shape[0])
        np.testing.assert_array_equal(fr, full["frames"][:17])
        np.testing.assert_array_equal(good, full["good"])
        self.assertEqual(crops.npz_length(p), T)

    def test_audit_passes_on_fixture(self):
        import audit_inputs
        out = audit_inputs.run(expect={"surface": 16, "lemma": 12}, sample=1000,
                               rep=lambda *_: None)
        self.assertTrue(out["passed"], out["fails"])
        self.assertEqual(out["core_invariant"], 1.0)
        self.assertEqual(out["core_invariant_exact"], 1.0)
        self.assertTrue((paths.cache() / "core_stats.json").exists())
        bad = audit_inputs.run(expect={"surface": 354, "lemma": 496}, rep=lambda *_: None,
                               write=False)
        self.assertFalse(bad["passed"])


if __name__ == "__main__":
    unittest.main()
