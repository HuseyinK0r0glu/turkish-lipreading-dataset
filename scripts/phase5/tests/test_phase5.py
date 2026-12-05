"""Phase 5 unit tests (stdlib unittest, CPU, no data needed).

    uv run python -m unittest discover -s scripts/phase5/tests -v

The end-to-end check is `run_phase5.py --smoke-test` (builds a fixture, ~20 min). With
P5_FIXTURE=<root of a built fixture> the TestFixture cases run against it here as well.
"""
import ast
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
P5 = HERE.parent
REPO = P5.parents[1]
sys.path.insert(0, str(P5))

import benchmark_eval as BE  # noqa: E402
import common as C  # noqa: E402
import join_items as J  # noqa: E402
import make_hf_release as R  # noqa: E402
import visemes as V  # noqa: E402


def _source_function(path: Path, name: str):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            ns = {}
            exec(compile(ast.Module([node], []), str(path), "exec"), ns)
            return ns[name]
    raise AssertionError(f"{name} not in {path}")


class TestCopiedHelpers(unittest.TestCase):
    """common.py copies tiny helpers instead of importing scripts/phase3/common.py (which
    edits sys.path and loads zeyrek); these must not drift from their source."""

    def test_vowels(self):
        tree = ast.parse((REPO / "scripts/phase3/common.py").read_text(encoding="utf-8"))
        val = None
        for node in tree.body:
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "VOWELS":
                val = ast.literal_eval(node.value.args[0])
        self.assertEqual(set(val), C.VOWELS)

    def test_functions(self):
        lower = _source_function(REPO / "scripts/lemmatize.py", "turkish_lower")
        strip = _source_function(REPO / "scripts/lemmatize.py", "_strip_punct")
        for w in ["İstanbul'da,", "IŞIK", "Ülke.", "\"Türkiye'nin\"", "çok", "...", ""]:
            self.assertEqual(lower(w), C.turkish_lower(w))
            self.assertEqual(strip(w), C.strip_punct(w))
        syl = _source_function(REPO / "scripts/phase3/common.py", "syllables")
        syl.__globals__["VOWELS"] = C.VOWELS
        for w in ["istanbul", "ülkede", "bir", "ağır", "türkiye'nin"]:
            self.assertEqual(syl(w), C.syllables(w))


class TestLabelFeatures(unittest.TestCase):
    def test_suffix(self):
        self.assertEqual(C.suffix_len("ülkede", "ülke"), 2)
        self.assertEqual(C.suffix_len("yaptı", "yapmak"), 2)
        self.assertEqual(C.suffix_len("istanbul'da", "istanbul"), 2)
        self.assertEqual(C.suffix_len("ülke", "ülke"), 0)
        self.assertIsNone(C.suffix_len("gitti", "gelmek"))

    def test_bins(self):
        self.assertEqual(C.bin_label(1, C.CHAR_BINS), "1-2")
        self.assertEqual(C.bin_label(12, C.CHAR_BINS), "9+")
        self.assertEqual(C.bin_label(None, C.SYL_BINS), "n/a")
        self.assertEqual(C.surface_class("İstanbul'da,"), "istanbul'da")


class TestVisemes(unittest.TestCase):
    def test_map(self):
        self.assertEqual(V.viseme_string("bir"), "BIT")
        self.assertEqual(V.viseme_string("pir"), V.viseme_string("mir"))   # p b m look alike
        self.assertEqual(V.viseme_string("İstanbul"), V.viseme_string("istanbul"))
        self.assertEqual(V.viseme_string("bir", "coarse"), "BAT")
        self.assertNotEqual(V.viseme_string("su", "fine"), V.viseme_string("tu", "fine"))

    def test_categories(self):
        lemma_of = {"ülke": "ülke", "ülkede": "ülke"}
        self.assertEqual(V.category("ülke", "ülkede", "surface", lemma_of), "morph")
        self.assertEqual(V.category("bir", "pir", "lemma"), "identical")
        self.assertEqual(V.category("bir", "bira", "lemma"), "ed1")
        self.assertEqual(V.category("bir", "çok", "lemma"), "other")

    def test_edit_distance(self):
        self.assertEqual(V.edit_distance("abc", "abc"), 0)
        self.assertEqual(V.edit_distance("abc", "abd"), 1)
        self.assertEqual(V.edit_distance("abc", "a"), 2)
        self.assertGreater(V.edit_distance("abcdef", "uvwxyz", cap=1), 1)

    def test_density(self):
        d = V.neighbourhood_density(["bir", "pir", "çok", "bira"])
        self.assertEqual(d["bir"], 2)
        self.assertEqual(d["çok"], 0)


class TestStats(unittest.TestCase):
    def test_cluster_bootstrap(self):
        rng = np.random.default_rng(0)
        clusters = np.repeat(np.arange(50), 20)
        effect = rng.normal(0, 0.3, 50)[clusters]
        v = (rng.random(1000) < np.clip(0.5 + effect, 0, 1)).astype(float)
        lo, hi = C.cluster_bootstrap_mean(v, clusters, B=500, seed=1)
        ilo, ihi = C.cluster_bootstrap_mean(v, np.arange(1000), B=500, seed=1)
        self.assertLess(lo, v.mean())
        self.assertGreater(hi, v.mean())
        self.assertGreater(hi - lo, ihi - ilo)      # correlated items -> wider CI

    def test_edges_and_cut(self):
        e = C.quantile_edges(np.arange(100), 5)
        self.assertEqual(len(e), 6)
        lab, names = C.cut([0, 50, 99, np.nan], e)
        self.assertEqual(lab[3], "n/a")
        self.assertIn(lab[0], names)
        f = C.fixed_edges(np.r_[np.zeros(500), np.full(500, 7.0), [23.0]], 5.0, min_n=200)
        self.assertTrue(np.isinf(f[-1]))
        self.assertLessEqual(len(f), 4)             # the 1-item tail is merged

    def test_logistic(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=(3000, 2))
        p = 1 / (1 + np.exp(-(0.3 - 1.0 * x[:, 0])))
        y = (rng.random(3000) < p).astype(float)
        res = C.logistic_cluster_robust(x, y, np.arange(3000) // 5, ["a", "b"])
        a = res[res.term == "a"].iloc[0]
        self.assertLess(a.ci_hi, 0)                  # recovers the negative effect
        b = res[res.term == "b"].iloc[0]
        self.assertLess(b.ci_lo, 0)
        self.assertGreater(b.ci_hi, 0)               # and the null one

    def test_rate_table(self):
        df = pd.DataFrame({"g": ["a"] * 300 + ["b"] * 10, "hit": [1] * 150 + [0] * 160,
                           "npz_path": np.arange(310) // 3})
        t = C.rate_table(df, "g", B=200)
        self.assertEqual(t.set_index("g").loc["b", "thin"], 1)
        self.assertAlmostEqual(t.set_index("g").loc["a", "hit"], 0.5)


class TestModelSide(unittest.TestCase):
    def test_ranks(self):
        rng = np.random.default_rng(0)
        logits = rng.normal(size=(500, 30)).astype(np.float32)
        labels = rng.integers(0, 30, 500)
        ms = J.model_side(logits, labels, chunk=77)
        self.assertTrue(np.array_equal(ms["pred"], logits.argmax(1)))
        self.assertTrue(np.array_equal(ms["rank_true"] == 1, logits.argmax(1) == labels))
        top5 = np.argsort(-logits, 1)[:, :5]
        self.assertTrue(np.array_equal(ms["hit5"].astype(bool), (top5 == labels[:, None]).any(1)))
        self.assertTrue((ms["logp_true"] <= 0).all())


class TestScorerMatchesPhase4(unittest.TestCase):
    """benchmark_eval.py is standalone; its primitives must equal lipspot's."""

    def setUp(self):
        from lipspot.evaluation import spotting_metrics as SM
        self.SM = SM

    def test_primitives(self):
        rng = np.random.default_rng(5)
        for _ in range(30):
            n = int(rng.integers(5, 60))
            y = (rng.random(n) < 0.3).astype(float)
            y[0] = 1
            s = np.round(rng.random(n), 1)          # ties on purpose
            w = rng.uniform(0.5, 3, n)
            self.assertAlmostEqual(BE.ap_ranked(y, s, w), self.SM.ap_ranked(y, s, w), 12)
            if y.min() != y.max():
                self.assertAlmostEqual(BE.auc(y, s, w), self.SM.auc(y, s, w), 12)
            tp = (rng.random(n) < 0.5).astype(float)
            self.assertAlmostEqual(BE.ap_detections(tp, s, w, int(tp.sum()) + 2),
                                   self.SM.ap_detections(tp, s, w, int(tp.sum()) + 2), 12)

    def test_match(self):
        rng = np.random.default_rng(7)
        gt = {0: [(10, 20), (40, 52)], 1: [(5, 9)], 2: []}
        ign = {2: [(30, 40)]}
        for _ in range(20):
            n = 25
            ds = rng.integers(0, 3, n)
            d0 = rng.integers(0, 60, n).astype(float)
            d1 = d0 + rng.integers(3, 15, n)
            sc = rng.random(n)
            for kw in ({"tau": 0.5}, {"tau": 0.25}, {"radius": 4}):
                a_tp, a_ign = BE.match(ds, d0, d1, sc, gt, ign, **kw)
                b_tp, b_ign, _ = self.SM.match(ds, d0, d1, sc, gt, ign, **kw)
                self.assertTrue(np.array_equal(a_tp, b_tp))
                self.assertTrue(np.array_equal(a_ign, b_ign))

    def test_perfect_and_words(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            (td / "spotting_gt" / "resolved").mkdir(parents=True)
            g = pd.DataFrame([("bir", "pos", "s1", 3, 9, 0, ""), ("bir", "pos", "s2", 0, 6, 0, ""),
                              ("bir", "neg", "s3", "", "", "", 2.0),
                              ("çok", "pos", "s3", 10, 20, 1, ""),
                              ("çok", "neg", "s1", "", "", "", 1.5)],
                             columns=["class", "kind", "clip_id", "start_frame", "end_frame",
                                      "verified", "neg_weight"])
            g.to_csv(td / "spotting_gt" / "resolved" / "auto_lemma.csv", index=False)
            pos = g[g.kind == "pos"]
            det = pd.DataFrame({"class": pos["class"], "clip_id": pos.clip_id,
                                "start_frame": pos.start_frame, "end_frame": pos.end_frame,
                                "score": 1.0})
            det.to_csv(td / "d.csv", index=False)
            r = BE.score_spotting(td, td / "d.csv", "lemma", "auto")
            self.assertEqual(r["localisation"]["0.5"]["map"], 1.0)
            self.assertEqual(r["sentence"]["macro_ap"], 1.0)
            w = pd.DataFrame({"clip_id": ["a", "b", "c"], "label_lemma": ["bir", "çok", ""],
                              "in_vocab_lemma": ["1", "1", "0"], "speaker_id": ["x", "x", "y"]})
            w.to_csv(td / "words_test.csv", index=False)
            pd.DataFrame({"clip_id": ["a", "b"], "pred_1": ["bir", "bir"],
                          "pred_2": ["çok", "çok"]}).to_csv(td / "p.csv", index=False)
            r = BE.score_words(td, td / "p.csv", "lemma")
            self.assertEqual(r["n"], 2)
            self.assertEqual(r["top1"], 0.5)
            self.assertEqual(r["top5"], 1.0)


class TestPseudonyms(unittest.TestCase):
    def test_stable_and_appended(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "map.csv"
            a = R.pseudonym_map(["kubra_par", "cem_ogretir", "ece_uner"], "spk", p, 1)
            b = R.pseudonym_map(["kubra_par", "cem_ogretir", "ece_uner", "new_one"], "spk", p, 1)
            for k in a:
                self.assertEqual(a[k], b[k])
            self.assertEqual(len(set(b.values())), 4)
            self.assertTrue(all(v.startswith("spk_") for v in b.values()))

    def test_ids_and_names(self):
        self.assertEqual(R.new_clip_id("x_Title_scene_0007_1.00-2.00_w0012", "spk_03_ab12"),
                         "spk_03_ab12_w12")
        self.assertEqual(R.new_clip_id("x_s003", "k"), "k_s3")
        with self.assertRaises(SystemExit):
            R.new_clip_id("no_suffix", "k")
        obj = {"speakers": {"test": ["yilmaz_ozdil"]}, "n": 3, "ch": ["Halk TV", "x"]}
        out = R.replace_names(obj, {"yilmaz_ozdil": "spk_01", "Halk TV": "ch_02"})
        self.assertEqual(out["speakers"]["test"], ["spk_01"])
        self.assertEqual(out["ch"], ["ch_02", "x"])
        self.assertEqual(R.source_key("data/lip_crops/a/b.npz", "spk_01"),
                         R.source_key("data/lip_crops/a/b.npz", "spk_01"))

    def test_normalise(self):
        fr = np.array([[[0, 255]]], np.uint8)
        x = R.normalise(fr, 0.5, 0.25)
        self.assertEqual(x.dtype, np.float16)
        np.testing.assert_allclose(x.astype(np.float32), [[[-2.0, 2.0]]], atol=1e-3)


@unittest.skipUnless(os.environ.get("P5_FIXTURE"), "set P5_FIXTURE to a built fixture root")
class TestFixture(unittest.TestCase):
    """Runs the analysis stages on a fixture built by tools/make_p5_fixture.py."""

    @classmethod
    def setUpClass(cls):
        root = Path(os.environ["P5_FIXTURE"])
        cls.tmp = tempfile.mkdtemp(prefix="p5_test_")
        os.environ["LIPSPOT_ROOT"] = str(root)
        os.environ["LIPSPOT_ARTIFACTS"] = str(root / "artifacts" / "phase4")
        os.environ["PHASE5_ARTIFACTS"] = cls.tmp
        import run_phase5
        import argparse
        args = argparse.Namespace(stages=list(run_phase5.DEFAULT), gt="auto", allow_stale=False,
                                  no_stat=True)
        cls.rc = run_phase5.pipeline(args, C.Report())

    def test_ran(self):
        self.assertEqual(self.rc, 0)
        p5 = Path(self.tmp)
        self.assertTrue((p5 / "analysis" / "pose" / "top1_by_pose.csv").exists())
        t = pd.read_csv(p5 / "analysis" / "length" / "top1_by_length.csv")
        self.assertTrue({"slice", "bin", "hit", "ci_lo", "ci_hi", "n"} <= set(t.columns))

    def test_items_match_phase4(self):
        p5 = Path(self.tmp)
        it = pd.read_csv(p5 / "items" / "resnet_mstcn_lemma" / "test_v.csv.gz")
        m = C.read_json(Path(os.environ["LIPSPOT_ARTIFACTS"]) / "resnet_mstcn" / "lemma" /
                        "metrics" / "word_test.json")
        self.assertAlmostEqual(it.hit.mean(), m["top1"], 9)
        self.assertAlmostEqual(it.hit5.mean(), m["top5"], 9)


if __name__ == "__main__":
    unittest.main()
