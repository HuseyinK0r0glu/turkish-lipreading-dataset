"""Plan §7.2 test 2 (determinism / resume): stop after step N and resume, crash without a
snapshot and resume from the timer snapshot, corrupt last.pt -> last.prev.pt, refuse to
resume when the config changed. CPU, deterministic algorithms, 1 thread: weights after
resuming equal the uninterrupted run within rtol 1e-4 (bit-equal sample stream and
augmentation are tested in test_datasets)."""
import shutil
import tempfile
import unittest
from pathlib import Path

import torch

import support
from lipspot.datasets import crops, manifest as M
from lipspot.trainers import checkpoint as C
from lipspot.trainers.signals import Interrupted
from lipspot.trainers.trainer import Trainer
from lipspot.utils import config
from lipspot.utils.atomic import write_json
from lipspot import paths


def tiny_cfg(**over):
    o = {"train.samples": 160, "train.epoch_samples": 96, "train.batch": 16,
         "train.val_max_samples": 24, "runtime.num_workers": 0, "runtime.log_every": 1,
         "runtime.snapshot_every_min": 100, "data.window": 19}
    o.update(over)
    return config.resolve("conv3d_bigru", "lemma", "smoke", cli=o)


class Resume(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        support.fixture_root()
        support.temp_artifacts()
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(1)
        ci = M.class_index("lemma")
        cls.ci = ci
        cls.train = M.load_words("train", ci)
        cls.val = M.load_words("val", ci)
        tr = cls.train
        norm = crops.crop_stats(tr.npz_paths, 20, 0, paths.resolve)
        write_json(paths.cache() / "norm.json", norm)
        cls.hashes = {"manifest_sha256": "m", "class_sha256": ci.sha256}

    @classmethod
    def tearDownClass(cls):
        torch.use_deterministic_algorithms(False)

    def run_dir(self):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        return d

    def trainer(self, run_dir, cfg=None, force=False):
        return Trainer(cfg or tiny_cfg(), run_dir, self.ci, self.train, self.val,
                       hashes=self.hashes, log=lambda *_: None, force=force)

    def weights(self, run_dir):
        return C.load(run_dir / "checkpoints" / C.LAST)["model"]

    def assert_same(self, a, b):
        for k in a:
            if a[k].dtype.is_floating_point:
                torch.testing.assert_close(a[k], b[k], rtol=1e-4, atol=1e-6, msg=k)
            else:
                self.assertTrue(torch.equal(a[k], b[k]), k)

    def test_stop_and_resume_matches_uninterrupted(self):
        ref_dir = self.run_dir()
        out = self.trainer(ref_dir).fit()
        self.assertEqual(out["global_step"], 10)           # 160 // 16
        ref = self.weights(ref_dir)

        d = self.run_dir()
        with self.assertRaises(Interrupted):
            self.trainer(d).fit(stop_after_steps=4)          # mid epoch 0 (6 steps/epoch)
        ck = C.load(d / "checkpoints" / C.LAST)
        self.assertEqual((ck["epoch"], ck["step_in_epoch"], ck["global_step"]), (0, 4, 4))
        with self.assertRaises(Interrupted):
            self.trainer(d).fit(stop_after_steps=3)          # across the epoch boundary
        self.trainer(d).fit()
        self.assert_same(ref, self.weights(d))
        val = [l for l in (d / "metrics" / "val_log.jsonl").read_text().splitlines() if l]
        self.assertEqual(len(val), 2)                        # no duplicate epoch records

    def test_crash_without_snapshot_resumes_from_timer_snapshot(self):
        ref_dir = self.run_dir()
        self.trainer(ref_dir).fit()
        d = self.run_dir()
        cfg = tiny_cfg(**{"runtime.snapshot_every_min": 0})  # snapshot after every step
        with self.assertRaises(RuntimeError):
            self.trainer(d, cfg).fit(crash_after_steps=7)
        self.assertTrue((d / "checkpoints" / C.PREV).exists())
        self.trainer(d, cfg).fit()                         # runtime.* is not hashed
        self.assert_same(self.weights(ref_dir), self.weights(d))

    def test_dead_worker_restarts_loader_in_place(self):
        """A DataLoader worker death (torch's 'getCount is non-monotonic' start-up assert
        killed one on the dev box) rebuilds the loader at the same step: same weights."""
        from lipspot.trainers import trainer as T
        ref_dir = self.run_dir()
        self.trainer(ref_dir).fit()
        real = T.make_loader
        state = {"failed": False}

        class Dying:
            def __init__(self, dl):
                self.dl = dl

            def __iter__(self):
                for i, b in enumerate(self.dl):
                    if i == 3 and not state["failed"]:
                        state["failed"] = True
                        raise RuntimeError("DataLoader worker (pid(s) 1234) exited unexpectedly")
                    yield b

        T.make_loader = lambda *a, **k: Dying(real(*a, **k))
        try:
            d = self.run_dir()
            self.trainer(d).fit()
        finally:
            T.make_loader = real
        self.assertTrue(state["failed"])
        self.assert_same(self.weights(ref_dir), self.weights(d))

    def test_corrupt_last_falls_back_to_prev(self):
        d = self.run_dir()
        with self.assertRaises(Interrupted):
            self.trainer(d, tiny_cfg(**{"runtime.snapshot_every_min": 0})).fit(
                stop_after_steps=3)
        (d / "checkpoints" / C.LAST).write_bytes(b"\x00garbage")
        ck, path = C.load_latest(d / "checkpoints", log=lambda *_: None)
        self.assertEqual(path.name, C.PREV)
        self.assertEqual(ck["global_step"], 2)

    def test_config_change_refuses_resume(self):
        d = self.run_dir()
        with self.assertRaises(Interrupted):
            self.trainer(d).fit(stop_after_steps=2)
        changed = tiny_cfg(**{"train.lr": 1e-2})
        with self.assertRaises(C.ResumeRefused):
            self.trainer(d, changed).fit()
        with self.assertRaises(Interrupted):                 # --force goes on
            self.trainer(d, changed, force=True).fit(stop_after_steps=1)


if __name__ == "__main__":
    unittest.main()
