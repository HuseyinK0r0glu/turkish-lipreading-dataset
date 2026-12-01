"""Plan §7.2 test 5 (orchestration): the ablation matrix expands to the run counts of §6,
--dry-run is stable, CLI overrides parse, the report builds from nothing."""
import io
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import support
from lipspot.ablations import matrix
from lipspot.utils import config


class Matrix(unittest.TestCase):
    def test_run_counts(self):
        runs = matrix.expand("all")
        by = {}
        for r in runs:
            name = "ref" if r.is_ref else r.ablation
            by[name] = by.get(name, 0) + 1
        self.assertEqual(by, {"ref": 3, "data_scaling": 3, "context": 3, "label": 1, "sync": 3,
                              "modality": 6})
        self.assertEqual(len(runs), 19)
        self.assertEqual(len({r.rel for r in runs}), 19)      # every run has its own dir
        ref = [r for r in runs if r.is_ref]
        self.assertEqual(sorted(r.seed for r in ref), [2026, 2027, 2028])
        uses = {u for r in ref for u in r.uses}
        self.assertEqual(uses, {("data_scaling", "p100"), ("context", "W29"), ("label", "lemma"),
                                ("sync", "q0")})
        mod = [r for r in runs if r.ablation == "modality"]
        self.assertEqual(sorted({r.model for r in mod}), ["avhubert_lora", "avkt"])
        lab = [r for r in runs if r.ablation == "label"]
        self.assertEqual(lab[0].labeling, "surface")

    def test_only_modality_needs_no_ref(self):
        runs = matrix.expand(["modality"])
        self.assertEqual(len(runs), 6)
        self.assertFalse(any(r.is_ref for r in runs))

    def test_arms_are_compute_matched(self):
        from lipspot.ablations import arms
        samples = set()
        for r in matrix.expand("all"):
            cfg = arms.resolve(r, "full")
            if r.model == "resnet_mstcn":
                samples.add(cfg["train"]["samples"])
            self.assertEqual(cfg["train"]["seed"], r.seed)
        self.assertEqual(samples, {3_000_000})
        w = {r.arm: arms.resolve(r, "full")["data"]["window"] for r in matrix.expand(["context"])
             if not r.is_ref}
        self.assertEqual(w, {"W19": 19, "W39": 39, "W49": 49})


class Runner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        support.fixture_root()
        support.temp_artifacts()

    def dry(self, *extra):
        import run_pipeline
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = run_pipeline.main(["--dry-run", "--budget", "full", *extra])
        self.assertEqual(rc, 0)
        return buf.getvalue()

    def test_dry_run_is_stable_and_complete(self):
        a, b = self.dry(), self.dry()
        self.assertEqual(a, b)
        self.assertIn("TOTAL", a)
        for m in config.MODELS:
            self.assertIn(f"{m}/lemma", a)
            self.assertIn(f"{m}/surface", a)
        self.assertIn("ablations/ref/s2027/resnet_mstcn/lemma", a)
        self.assertIn("ablations/modality/AV/avhubert_lora/lemma", a)
        self.assertIn("10 main", a)
        self.assertIn("19 ablation runs", a)
        one = self.dry("--model", "resnet_mstcn", "--label", "lemma", "--stage", "train")
        self.assertIn("1 main", one)

    def test_parse_set(self):
        import run_pipeline
        self.assertEqual(run_pipeline.parse_set(["train.batch=48", "runtime.device=cuda",
                                                 "spot.nms_radii=[4, 8]"]),
                         {"train.batch": 48, "runtime.device": "cuda", "spot.nms_radii": [4, 8]})

    def test_report_from_empty(self):
        from lipspot.evaluation import report
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        out = report.build(d, log=lambda *_: None)
        self.assertEqual(out["runs"], 0)
        self.assertTrue((d / "report" / "report.md").exists())


if __name__ == "__main__":
    unittest.main()
