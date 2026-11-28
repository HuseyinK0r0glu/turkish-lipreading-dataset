"""Write guard, out-root validation, atomic writes, integrity compare. Stdlib only.

    python -m unittest discover -s scripts/phase2/highres_enhance/test -p "test_*.py" -v
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # scripts/phase2

from highres_enhance import common as C  # noqa: E402


class GuardTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="hre_test_"))
        self.data = self.tmp / "data"
        (self.data / "phase2").mkdir(parents=True)
        (self.data / "reporter_clips.csv").write_text("x\n", encoding="utf-8")
        self.out = self.tmp / "out"
        C.configure_guard(self.out, self.data)

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_refuses_writes_into_data(self):
        for target in (self.data / "reporter_clips.csv", self.data / "phase2" / "x.csv", self.data / "new.txt",
                       self.out / ".." / "data" / "evil.txt"):
            with self.assertRaises(C.UnsafeWriteError, msg=str(target)):
                C.atomic_write_text(target, "nope", overwrite=True)
        self.assertEqual((self.data / "reporter_clips.csv").read_text(encoding="utf-8"), "x\n")
        self.assertFalse((self.data / "new.txt").exists())

    def test_refuses_append_and_mkdir_outside(self):
        with self.assertRaises(C.UnsafeWriteError):
            C.append_csv(self.data / "phase2" / "rows.csv", ["a"], [{"a": 1}])
        with self.assertRaises(C.UnsafeWriteError):
            C.ensure_dir(self.data / "newdir")

    @unittest.skipIf(os.name == "nt", "symlinks need privileges on Windows")
    def test_symlink_escape_refused(self):
        self.out.mkdir(parents=True)
        (self.out / "link").symlink_to(self.data, target_is_directory=True)
        with self.assertRaises(C.UnsafeWriteError):
            C.atomic_write_text(self.out / "link" / "x.txt", "nope")

    def test_allows_out_root_and_no_overwrite(self):
        p = self.out / "a" / "b.json"
        C.atomic_write_json(p, {"k": 1})
        self.assertEqual(C.read_json(p), {"k": 1})
        with self.assertRaises(C.OutputExistsError):
            C.atomic_write_json(p, {"k": 2})
        self.assertEqual(C.read_json(p), {"k": 1})
        C.atomic_write_json(p, {"k": 3}, overwrite=True)
        self.assertEqual(C.read_json(p), {"k": 3})

    def test_failed_write_leaves_nothing(self):
        p = self.out / "partial.bin"
        with self.assertRaises(RuntimeError):
            with C.atomic_output(p) as tmp:
                tmp.write_bytes(b"half")
                raise RuntimeError("crash mid-write")
        self.assertFalse(p.exists())
        self.assertEqual([f for f in self.out.iterdir() if f.name.startswith(".~")], [])

    def test_out_root_validation(self):
        repo_like = self.tmp / "repo"
        data = repo_like / "data"
        data.mkdir(parents=True)
        ok = C.validate_out_root(data / "phase2_sr_test", data, repo_like)
        self.assertTrue(str(ok).endswith("phase2_sr_test"))
        C.validate_out_root(data / "phase2_sr_test" / "run2", data, repo_like)
        C.validate_out_root(self.tmp / "elsewhere", data, repo_like)
        for bad in (data, data / "phase2", data / "lip_crops" / "x", repo_like, repo_like / "scripts" / "out",
                    self.tmp):
            with self.assertRaises(C.UnsafeWriteError, msg=str(bad)):
                C.validate_out_root(bad, data, repo_like)

    def test_scratch_delete_only_own(self):
        s = C.make_scratch("hre_t_")
        (s / "f").write_text("x")
        C.remove_scratch(s)
        self.assertFalse(s.exists())
        with self.assertRaises(C.UnsafeWriteError):
            C.remove_scratch(self.data)
        self.assertTrue(self.data.exists())

    def test_integrity_detects_change(self):
        rels = C.integrity_targets(self.data)
        a = C.integrity_snapshot(self.data, rels)
        self.assertTrue(C.integrity_compare(a, C.integrity_snapshot(self.data, rels))["ok"])
        (self.data / "reporter_clips.csv").write_text("y\n", encoding="utf-8")  # simulated corruption (test data)
        res = C.integrity_compare(a, C.integrity_snapshot(self.data, rels))
        self.assertFalse(res["ok"])
        self.assertIn("reporter_clips.csv", {c["file"] for c in res["changed"]})

    def test_data_path(self):
        self.assertEqual(C.data_path(Path("D:/x/data"), "data/kubra_par_solo_clips/a.mp4"),
                         Path("D:/x/data") / "kubra_par_solo_clips" / "a.mp4")
        self.assertEqual(C.stem_of("data\\a\\b_ş_ğ.mp4"), "b_ş_ğ")


if __name__ == "__main__":
    unittest.main()
