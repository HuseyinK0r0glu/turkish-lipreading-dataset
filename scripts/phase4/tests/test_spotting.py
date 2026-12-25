"""Plan §7.2 test 4 (spotting): reachability of edge frames, hand-computed IoU / AP with
variable-length GT and a shifted centre, planted scores -> AP = 1 and R@0.75 <= oracle,
null baselines on a LENGTH-BIASED fixture (the bias shows, it is not hidden), NMS on
centres, the GT overlay kinds, calibration, bootstrap, and zero model calls."""
import os
import shutil
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

import support  # noqa: F401
from lipspot import models
from lipspot.evaluation import bootstrap as BS
from lipspot.evaluation.spotting_metrics import (ClassPool, ap_detections, ap_ranked,
                                                 ap_ranked_batch, evaluate, iou, match,
                                                 oracle_recall)
from lipspot.spotting import calibrate as CAL, decode as D, engine as E, gt as G
from lipspot.spotting.embed import infer_sentences, pad_edges, window_starts
from lipspot.spotting.nms import nms_centres


@dataclass
class FakeTable:
    clip_id: np.ndarray
    n_frames: np.ndarray
    speaker: np.ndarray

    def row_of(self):
        return {c: i for i, c in enumerate(self.clip_id)}


def inputs(lengths, W=29, stride=4):
    n = len(lengths)
    table = FakeTable(np.array([f"s{i}" for i in range(n)], object), np.array(lengths),
                      np.zeros(n, np.int64))
    rows = []
    for i, L in enumerate(lengths):
        for c in window_starts(L, W, stride):
            rows.append((i, f"s{i}", c, L))
    win = pd.DataFrame(rows, columns=["sent", "clip_id", "centre", "n_frames"])
    from lipspot.spotting.windows import sentence_slices
    return E.SpotInputs("test", table, win, sentence_slices(win), win.centre.to_numpy(),
                        table.n_frames, table.row_of(), table.speaker)


class Primitives(unittest.TestCase):
    def test_every_frame_reachable(self):
        for n in (1, 2, 5, 25, 29, 30, 101, 200):
            c = window_starts(n, 29, 4)
            self.assertEqual(c[0], 0)
            self.assertEqual(c[-1], n - 1)
            d = np.abs(np.arange(n)[:, None] - c[None]).min(1)
            self.assertLessEqual(d.max(), 2)

    def test_edge_padding_feeds_the_first_word(self):
        seen = []

        class Rec(torch.nn.Module):
            def forward(self, v, a, m):
                seen.append(v.clone())
                return models.base.ModelOutput(torch.zeros(len(v), 3), torch.ones(len(v), 4))

        class Tab:
            npz_paths, npz_id = ["x"], np.array([0])
            frame_start, frame_end, offset = np.array([0]), np.array([10]), np.array([0])

        import lipspot.models.base  # noqa: F401
        video = torch.arange(10, dtype=torch.uint8)[:, None, None].expand(10, 88, 88)
        padded = pad_edges(video, 14)
        self.assertEqual(padded.shape[0], 38)
        self.assertTrue(torch.equal(padded[:15, 0, 0], torch.zeros(15, dtype=torch.uint8)))
        win0 = padded[0:29]                        # centre 0 in padded coordinates
        self.assertEqual(int(win0[14, 0, 0]), 0)   # frame 0 is the centre
        self.assertEqual(int(win0[28, 0, 0]), 9)   # last frame then edge-replicated

    def test_iou_and_ap_by_hand(self):
        self.assertAlmostEqual(iou(0, 10, 5, 15), 1 / 3)
        self.assertEqual(iou(0, 5, 5, 10), 0.0)
        self.assertAlmostEqual(ap_detections([1, 0, 1], [.9, .8, .7], [1, 1, 1], 2),
                               0.5 + 0.5 * 2 / 3)
        self.assertAlmostEqual(ap_detections([1, 0, 1], [.9, .8, .7], [1, 1, 1], 4),
                               0.25 + 0.25 * 2 / 3)          # 2 GT never found
        self.assertAlmostEqual(ap_detections([0, 1], [.9, .8], [3, 1], 1), 0.25)  # weighted FP

    def test_variable_length_gt_and_shifted_centre(self):
        gt = {0: [(10, 20), (40, 42)]}
        # detection shifted by 3 frames with d = 10: [13, 23) vs [10, 20): IoU 7/13
        tp, ign, m = match(np.array([0]), np.array([13.]), np.array([23.]), np.array([1.]),
                           gt, {}, tau=0.5)
        self.assertEqual(int(tp[0]), 1)
        tp, _, _ = match(np.array([0]), np.array([13.]), np.array([23.]), np.array([1.]),
                         gt, {}, tau=0.75)
        self.assertEqual(int(tp[0]), 0)
        # a 2-frame word decoded with d = 11 can never reach IoU 0.25
        pool = ClassPool("x", np.array([0]), np.array([], int), {0: [(40, 42)]}, width=11)
        self.assertEqual(oracle_recall(pool, 0.25)[0], 0.0)
        pool.width = 2
        self.assertEqual(oracle_recall(pool, 0.75)[0], 1.0)
        # IoU-free: centre 15 vs GT centre 15
        tp, _, _ = match(np.array([0]), np.array([13.]), np.array([17.]), np.array([1.]),
                         gt, {}, radius=4)
        self.assertEqual(int(tp[0]), 1)

    def test_ap_ranked_equals_sklearn(self):
        rng = np.random.default_rng(0)
        for _ in range(50):
            n = int(rng.integers(5, 60))
            y = rng.integers(0, 2, n)
            y[0] = 1
            s = np.round(rng.random(n), 1)            # ties
            w = rng.uniform(0.5, 3, n)
            self.assertAlmostEqual(ap_ranked(y, s), average_precision_score(y, s))
            self.assertAlmostEqual(ap_ranked(y, s, w),
                                   average_precision_score(y, s, sample_weight=w))
            o = np.argsort(-s, kind="mergesort")
            batch = ap_ranked_batch(y[o], s[o], np.stack([np.ones(n), w[o]]))
            self.assertAlmostEqual(batch[0], ap_ranked(y, s))
            self.assertAlmostEqual(batch[1], ap_ranked(y, s, w))

    def test_nms_on_centres(self):
        keep = nms_centres(np.array([10., 13, 30, 19]), np.array([.9, .95, .5, .4]), 4)
        self.assertEqual(list(keep), [1, 2, 3])          # 10 is within 4 of 13
        keep = nms_centres(np.array([10., 13, 30, 19]), np.array([.9, .95, .5, .4]), 8)
        self.assertEqual(list(keep), [1, 2])

    def test_peak_refinement(self):
        x = np.array([0, 4, 8, 12])
        y = np.array([0.1, 0.9, 0.9, 0.1])
        self.assertEqual(list(D.peaks(y)), [2])
        self.assertAlmostEqual(D.refine(x, np.array([0.0, 1.0, 0.0, 0.0]), 1), 4.0)
        self.assertAlmostEqual(D.refine(x, np.array([0.5, 1.0, 0.0, 0.0]), 1), 10 / 3)


def planted(inp, pools, noise=0.0, seed=0):
    """Window scores peaking at each GT occurrence centre of the class."""
    rng = np.random.default_rng(seed)
    S = rng.random((len(inp.centres), len(pools))) * noise
    for k, p in enumerate(pools):
        for s, occ in p.gt.items():
            a, b = inp.slices[s]
            for g0, g1 in occ:
                c = (g0 + g1) / 2
                S[a:b, k] = np.maximum(S[a:b, k], 1 - np.abs(inp.centres[a:b] + 0.5 - c) / 30)
    return S


class Engine(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.lengths = rng.integers(30, 120, 60)
        self.inp = inputs(self.lengths)
        self.pools = []
        for k in range(5):
            pos = np.arange(k * 6, k * 6 + 6)
            neg = np.setdiff1d(np.arange(60), pos)[:20]
            gt = {}
            for s in pos:
                L = int(rng.integers(6, 16))
                g0 = int(rng.integers(0, self.lengths[s] - L))
                gt[int(s)] = [(g0, g0 + L)]
            self.pools.append(ClassPool(f"c{k}", pos, neg, gt, width=11.0))

    def test_perfect_scores(self):
        S = planted(self.inp, self.pools)
        CAL.zneg_stats(self.pools, E.smax_from(E.sentence_max_matrix(S, self.inp)))
        m, det, _ = E.run_config(S, self.inp, self.pools, "class_median", 29, 8, -1e9)
        self.assertAlmostEqual(m["sentence"]["macro_ap"], 1.0)
        self.assertAlmostEqual(m["sentence"]["macro_auc"], 1.0)
        loc = m["localisation"]
        self.assertGreater(loc["0.25"]["map"], 0.9)
        for t in ("0.25", "0.5", "0.75"):
            self.assertLessEqual(loc[t]["r_macro"], loc[t]["oracle_recall_macro"] + 1e-9)

    def test_null_baseline_shows_length_bias(self):
        rng = np.random.default_rng(5)
        biased = np.r_[np.full(30, 150), np.full(30, 30)]    # positives long, negatives short
        flat = np.full(60, 90)
        for lengths, expect_bias in ((biased, True), (flat, False)):
            inp = inputs(lengths)
            pools = [ClassPool(f"c{k}", np.arange(k * 6, k * 6 + 6) % 30,
                               np.arange(30, 60), {int(s): [(5, 15)] for s in
                                                   np.arange(k * 6, k * 6 + 6) % 30})
                     for k in range(5)]
            aps = []
            for r in range(20):
                S = rng.random((len(inp.centres), 5))
                M = E.sentence_max_matrix(S, inp)
                m = evaluate(pools, E.smax_from(M), D.Detections.empty(), 0.0, taus=(0.5,),
                             hit_radii=())
                aps.append(m["sentence"]["macro_ap"])
            # a random RANKING of 6 positives among 36 (lengths play no part)
            y = np.r_[np.ones(6), np.zeros(30)]
            chance = np.mean([ap_ranked(y, rng.random(36)) for _ in range(4000)])
            self.assertGreater(chance, m["sentence"]["macro_prevalence"])   # small pools
            if expect_bias:
                self.assertGreater(np.mean(aps), chance + 0.25)  # max over more windows wins
            else:
                self.assertAlmostEqual(np.mean(aps), chance, delta=0.04)

    def test_calibration_threshold(self):
        S = planted(self.inp, self.pools, noise=0.3)
        M = E.sentence_max_matrix(S, self.inp)
        stats = CAL.zneg_stats(self.pools, E.smax_from(M))
        self.assertEqual(len(stats), 5)
        th, f1 = CAL.best_threshold(self.pools, E.smax_from(M), 200)
        self.assertGreater(f1, 0.9)
        thr = E.calibrate_val({"cosine": S, "logit": S * 0.5}, self.inp, self.pools,
                              {"nms_radii": [4, 8], "threshold_grid": 100}, 29)
        self.assertIn(thr["score_type"], ("cosine", "logit"))
        self.assertIn(thr["nms_radius"], (4, 8))

    def test_bootstrap_ci_contains_estimate(self):
        S = planted(self.inp, self.pools, noise=0.8, seed=2)
        M = E.sentence_max_matrix(S, self.inp)
        m = evaluate(self.pools, E.smax_from(M), D.Detections.empty(), 0.0, taus=(0.5,),
                     hit_radii=())
        cnt = BS.counts(60, 200, 0)
        aps = BS.macro_sentence_ap(self.pools, E.smax_from(M), cnt)
        lo, hi = BS.ci(aps)
        self.assertLessEqual(lo, m["sentence"]["macro_ap"] + 0.02)
        self.assertGreaterEqual(hi, m["sentence"]["macro_ap"] - 0.02)
        ones = BS.macro_sentence_ap(self.pools, E.smax_from(M), np.ones((1, 60)))
        self.assertAlmostEqual(float(ones[0]), m["sentence"]["macro_ap"])

    def test_evaluate_makes_no_model_calls(self):
        before = models.BUILD_CALLS
        S = planted(self.inp, self.pools, noise=0.2)
        thr = E.calibrate_val({"cosine": S}, self.inp, self.pools,
                              {"nms_radii": [8], "threshold_grid": 50}, 29)
        out, _, _ = E.evaluate_test({"cosine": S}, thr, self.inp, self.pools,
                                    {"bootstrap": 20, "decode_modes": ["class_median",
                                                                       "peak_fwhm"]}, 29)
        self.assertIn("class_median", out["decode"])
        self.assertEqual(models.BUILD_CALLS, before)


class GroundTruthKinds(unittest.TestCase):
    """auto | verified | verified-only on a hand-made spotting_gt/."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, True)
        self.old = os.environ.get("LIPSPOT_ROOT")
        os.environ["LIPSPOT_ROOT"] = str(self.root)
        self.addCleanup(self._restore)
        g = self.root / "data" / "phase3" / "spotting_gt"
        g.mkdir(parents=True)
        q = pd.DataFrame([
            # class, labeling, split, clip_id, start, end, f0, f1, surface
            ("ev", "lemma", "test", "A", 0.40, 0.80, 10, 20, "ev"),   # verified present, moved
            ("ev", "lemma", "test", "B", 0.20, 0.60, 5, 15, "ev"),    # verified absent
            ("ev", "lemma", "test", "C", 1.00, 1.40, 25, 35, "ev"),   # not sampled
            ("ev", "lemma", "test", "D", 0.10, 0.30, 2, 8, "ev"),     # absent ...
            ("ev", "lemma", "test", "D", 1.00, 1.30, 25, 32, "ev"),   # ... but another stays
            ("ev", "lemma", "test", "E", 0.10, 0.50, 2, 12, "ev"),    # unsure (absent from file)
            ("su", "lemma", "test", "A", 0.00, 0.20, 0, 5, "su"),     # class without verified rows
        ], columns=["class", "labeling", "split", "clip_id", "start_sec", "end_sec",
                    "start_frame", "end_frame", "surface_form"])
        q.to_csv(g / "queries.csv", index=False)
        pd.DataFrame([("ev", "lemma", "test", "N1"), ("su", "lemma", "test", "N1")],
                     columns=["class", "labeling", "split", "clip_id"]).to_csv(
            g / "negatives.csv", index=False)
        v = pd.DataFrame([
            ("ev", "lemma", "A", 0.48, 0.88, 12, 22, 1, "0.4", "0.8", "ev"),
            ("ev", "lemma", "B", None, None, None, None, 0, "0.2", "0.6", "ev"),
            ("ev", "lemma", "D", None, None, None, None, 0, "0.1", "0.3", "ev"),
        ], columns=["class", "labeling", "clip_id", "start_sec", "end_sec", "start_frame",
                    "end_frame", "present", "auto_start_sec", "auto_end_sec", "surface_form"])
        v.to_csv(g / "test_gt_verified.csv", index=False)
        self.n = {c: 50 for c in "ABCDE"} | {"N1": 50}

    def _restore(self):
        if self.old is None:
            os.environ.pop("LIPSPOT_ROOT", None)
        else:
            os.environ["LIPSPOT_ROOT"] = self.old

    def test_auto(self):
        gt = G.load("auto", "test", "lemma", self.n)
        pos, neg = gt.pool("ev")
        self.assertEqual(pos, ["A", "B", "C", "D", "E"])
        self.assertEqual(neg, ["N1"])
        self.assertTrue(gt.provisional)

    def test_verified_overlay(self):
        gt = G.load("verified", "test", "lemma", self.n)
        p = gt.positives["ev"]
        self.assertEqual(p["A"], [(12, 22, 1)])           # corrected boundaries
        self.assertNotIn("B", p)                            # verified absent: removed
        self.assertEqual(p["C"], [(25, 35, 0)])             # not sampled: stays, unverified
        self.assertEqual(p["D"], [(25, 32, 0)])             # the other occurrence remains
        self.assertEqual(p["E"], [(2, 12, 0)])              # unsure: stays
        pos, neg = gt.pool("ev")
        self.assertIn("B", neg)                             # absent and nothing else -> negative
        self.assertNotIn("D", neg)                          # still positive -> never negative
        self.assertFalse(gt.provisional)
        self.assertNotEqual(gt.sha256, G.load("auto", "test", "lemma", self.n).sha256)

    def test_verified_shift_moves_only_corrected_spans(self):
        from types import SimpleNamespace
        from lipspot.spotting.engine import build_pools
        gt = G.load("verified", "test", "lemma", self.n)
        row = {c: i for i, c in enumerate(self.n)}
        inp = SimpleNamespace(row_of=row, n_frames=np.full(len(row), 50))
        plain = build_pools(gt, ["ev"], inp, {}, {})[0].gt
        moved = build_pools(gt, ["ev"], inp, {}, {}, verified_shift=3.5)[0].gt
        self.assertEqual(plain[row["A"]], [(12, 22)])
        self.assertEqual(moved[row["A"]], [(8.5, 18.5)])    # corrected: onto Whisper time
        for c in "CDE":                                     # auto spans are on it already
            self.assertEqual(moved[row[c]], plain[row[c]])
        early = build_pools(gt, ["ev"], inp, {}, {}, verified_shift=30.0)[0].gt[row["A"]]
        self.assertEqual(early, [(0.0, 1.0)])               # clamped to the clip, never empty

    def test_verified_only(self):
        gt = G.load("verified-only", "test", "lemma", self.n)
        self.assertEqual(gt.classes, ["ev"])                # 'su' has no verified rows
        self.assertEqual(gt.positives["ev"], {"A": [(12, 22, 1)]})
        self.assertEqual(sorted(gt.ignore["ev"]), ["C", "D", "E"])
        pos, neg = gt.pool("ev")
        self.assertEqual(pos, ["A"])
        self.assertIn("B", neg)
        self.assertNotIn("C", neg)                          # only-unverified: out of the pool
        self.assertNotIn("C", pos)

    def test_missing_column_is_a_hard_error(self):
        g = self.root / "data" / "phase3" / "spotting_gt"
        v = pd.read_csv(g / "test_gt_verified.csv").drop(columns=["auto_end_sec"])
        v.to_csv(g / "bad.csv", index=False)
        with self.assertRaises(G.GTError) as e:
            G.load("verified", "test", "lemma", self.n, gt_file=g / "bad.csv")
        self.assertIn("auto_end_sec", str(e.exception))

    def test_ignore_regions_are_not_false_positives(self):
        gt = G.load("verified-only", "test", "lemma", self.n)
        _, _, _ = match(np.array([0]), np.array([25.]), np.array([35.]), np.array([1.]),
                        {}, {0: [(25, 35)]}, tau=0.5)
        tp, ign, _ = match(np.array([0]), np.array([25.]), np.array([35.]), np.array([1.]),
                           {}, {0: gt.ignore["ev"]["C"]}, tau=0.5)
        self.assertEqual((int(tp[0]), bool(ign[0])), (0, True))


if __name__ == "__main__":
    unittest.main()
