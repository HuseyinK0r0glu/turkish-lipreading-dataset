"""Plan §7.2 test 2 (orchestration side): config, atomic writes, done.json, lock."""
import json
import os
import tempfile
import unittest
from pathlib import Path

import support  # noqa: F401
from lipspot.utils import atomic, config, state


class Config(unittest.TestCase):
    def test_merge_and_hash(self):
        a = {"train": {"lr": 1, "batch": 2}, "runtime": {"num_workers": 4}}
        b = config.deep_merge(a, {"train": {"lr": 3}})
        self.assertEqual(b["train"], {"lr": 3, "batch": 2})
        self.assertEqual(a["train"]["lr"], 1)
        c = config.deep_merge(b, {"runtime": {"num_workers": 0}})
        self.assertEqual(config.config_hash(b), config.config_hash(c))   # runtime unhashed
        self.assertNotEqual(config.config_hash(a), config.config_hash(b))
        self.assertEqual(config.diff(a, b), ["train.lr: 1 -> 3"])

    def test_resolve_all_models_and_budgets(self):
        for budget in ("smoke", "pilot", "full"):
            for m in config.MODELS:
                cfg = config.resolve(m, "lemma", budget)
                self.assertEqual(cfg["model"]["name"], m)
                self.assertGreater(cfg["train"]["samples"], 0)
                self.assertIn(cfg["data"]["window"], (19, 29, 39, 49))
        full = config.resolve("resnet_mstcn", "lemma", "full")
        self.assertEqual(full["train"]["samples"], 5_000_000)
        self.assertEqual(full["train"]["batch"], 64)
        abl = config.resolve("resnet_mstcn", "lemma", "full", ablation=True,
                             overrides={"data.window": 39})
        self.assertEqual(abl["train"]["samples"], 3_000_000)
        self.assertEqual(abl["data"]["window"], 39)


class Atomic(unittest.TestCase):
    def test_write_and_sha_cache(self):
        d = Path(tempfile.mkdtemp())
        p = d / "x" / "f.json"
        atomic.write_json(p, {"ş": 1})
        self.assertEqual(json.loads(p.read_text("utf-8")), {"ş": 1})
        self.assertFalse((d / "x" / "f.json.tmp").exists())
        sc = atomic.ShaCache(d / "sha.json")
        h = sc.get(p)
        self.assertEqual(h, atomic.sha256_file(p))
        self.assertEqual(atomic.ShaCache(d / "sha.json").get(p), h)


class State(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())

    def test_done_skip_and_force(self):
        rd = self.root / "resnet_mstcn" / "lemma"
        state.mark_running(rd, "train", "h1", key={"model": "resnet_mstcn"})
        self.assertFalse(state.stage_done(rd, "train", "h1"))
        self.assertEqual(state.interrupted(self.root), [(rd, "train")])
        state.mark_done(rd, "train", "h1", metrics={"top1": 0.5})
        self.assertTrue(state.stage_done(rd, "train", "h1"))
        self.assertFalse(state.stage_done(rd, "train", "h2"))      # inputs changed
        idx = state.regenerate_index(self.root)
        self.assertEqual(idx["runs"]["resnet_mstcn/lemma"]["stages"]["train"], "done")
        (self.root / "pipeline_state.json").write_text("garbage{", encoding="utf-8")
        idx2 = state.regenerate_index(self.root)                   # derived: rebuilt
        self.assertEqual(idx2["runs"], idx["runs"])
        dest = state.supersede(rd, self.root)
        self.assertTrue((dest / "done.json").exists())
        self.assertFalse(rd.exists())
        self.assertEqual(state.run_dirs(self.root), [])            # _superseded ignored

    def test_lock(self):
        a = state.PipelineLock(self.root).acquire()
        with self.assertRaises(state.LockHeld):
            state.PipelineLock(self.root).acquire()
        b = state.PipelineLock(self.root).acquire(break_lock=True)
        self.assertTrue(b.held)
        b.release()
        a.held = False
        self.assertFalse((self.root / "pipeline.lock").exists())

    def test_no_pid_liveness_syscalls(self):
        """os.kill(pid, 0) terminates the process on Windows: never call os.kill."""
        import ast
        for py in support.PHASE4.rglob("*.py"):
            if "tests" in py.parts:
                continue
            for node in ast.walk(ast.parse(py.read_text("utf-8"))):
                if isinstance(node, ast.Attribute) and node.attr in ("kill", "fork", "flock"):
                    if isinstance(node.value, ast.Name) and node.value.id in ("os", "fcntl"):
                        self.fail(f"{py.name}: os.{node.attr}")
                if isinstance(node, ast.Import) and any(a.name == "fcntl" for a in node.names):
                    self.fail(f"{py.name}: imports fcntl")
                if isinstance(node, ast.Attribute) and node.attr == "compile" and \
                        isinstance(node.value, ast.Name) and node.value.id == "torch":
                    self.fail(f"{py.name}: torch.compile")


if __name__ == "__main__":
    unittest.main()
