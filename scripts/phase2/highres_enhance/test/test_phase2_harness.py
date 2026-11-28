"""Phase 2 harness: constants copied from Phase 1/2 still match, outputs land only in
the arm folder, resume skips finished clips, the decode cap is raised only for SR arms.

Runs in the REPO's environment (.venv). The end-to-end part needs one real sample
clip: it uses <HRE_TEST_SAMPLE_ROOT or ~/sr_pilot/phase2_sr_test>/samples (from step 02)
and skips if that is absent.
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # scripts/phase2

from highres_enhance import common as C  # noqa: E402

C.bootstrap_paths()
try:
    import mediapipe  # noqa: F401
    import presenter_filter
    import mouth_roi
    HAVE = True
except ImportError:
    HAVE = False

SAMPLE_ROOT = Path(os.environ.get("HRE_TEST_SAMPLE_ROOT", Path.home() / "sr_pilot" / "phase2_sr_test"))


@unittest.skipUnless(HAVE, "needs the repo environment (mediapipe, Phase 2 modules)")
class ConstantsTest(unittest.TestCase):
    def test_copied_constants_match_phase1_and_phase2(self):
        from highres_enhance import roi, tiering
        for name in ("DETECT_WIDTH", "YUNET_MIN_SCORE", "FACE_SCORE_MIN", "MIN_FACE_FRACTION"):
            self.assertEqual(getattr(roi, name), getattr(presenter_filter, name), name)
        self.assertEqual(tiering.MOUTH_MARGIN, mouth_roi.MOUTH_MARGIN)
        self.assertEqual(tiering.CROP_PX, mouth_roi.CROP_SIZE)
        self.assertEqual(str(C.YUNET_MODEL), str(presenter_filter.YUNET_MODEL.resolve()))


@unittest.skipUnless(HAVE, "needs the repo environment")
class HarnessEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = C.read_csv(SAMPLE_ROOT / "samples" / "samples.csv")
        rows = [r for r in rows if (SAMPLE_ROOT / r["local_clip"]).exists()]
        if not rows:
            raise unittest.SkipTest(f"no sample clips under {SAMPLE_ROOT} (run step 02 first)")
        cls.row = sorted(rows, key=lambda r: float(r["local_duration_sec"]))[0]

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="hre_p2_"))
        self.data = self.tmp / "data"
        self.data.mkdir()
        self.out = self.tmp / "out"
        C.configure_guard(self.out, self.data)
        self.layout = C.Layout(C.guard().out_root)

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _job(self, arm, clip, max_h):
        from highres_enhance.phase2_harness import ArmJob
        stem = C.stem_of(self.row["clip_file"])
        d = self.layout.arm_dir(arm)
        return ArmJob(arm=arm, source_clip=self.row["clip_file"], clip_path=str(clip),
                      transcript_path=str(SAMPLE_ROOT / self.row["local_transcript"]),
                      npz_path=str(d / "lip_crops" / self.row["reporter"] / f"{C.short_id(stem)}.npz"),
                      diag_path=str(d / "diag" / f"{C.short_id(stem)}.npz"), device="cpu", max_height=max_h,
                      weights_dir=str(C.DEFAULT_WEIGHTS_DIR))

    def test_outputs_resume_and_decode_cap(self):
        import numpy as np
        from highres_enhance import phase2_harness as H
        from highres_enhance.sr_models import SRConfig, make_backend
        from highres_enhance.sr_pipeline import process_clip
        src = SAMPLE_ROOT / self.row["local_clip"]
        before = {p for p in self.tmp.rglob("*")}
        # baseline arm
        arm_dir = self.layout.arm_dir("baseline")
        H.prepare_arm_dir(arm_dir)
        out = H.run_job(self._job("baseline", src, 1080))
        H.write_outputs(self.layout, arm_dir, self.row, self._job("baseline", src, 1080), out)
        created = {p for p in self.tmp.rglob("*")} - before
        self.assertTrue(created)
        for p in created:
            self.assertTrue(C.is_within(p, arm_dir) or C.is_within(p, self.out), p)
        self.assertEqual(list(self.data.iterdir()), [])
        self.assertIn(self.row["clip_file"], H.done_clips(arm_dir))      # resume key
        rep = C.read_csv(arm_dir / "face_track_report.csv")
        self.assertEqual(len(rep), 1)
        diag = np.load(arm_dir / "diag" / f"{C.short_id(C.stem_of(self.row['clip_file']))}.npz")
        self.assertLessEqual(int(diag["decode_wh"][1]), 1080)
        words = C.read_csv(arm_dir / "word_clips.csv")
        for w in words:
            self.assertTrue(w["npz_path"].startswith("phase2_baseline/lip_crops/"), w["npz_path"])
        # an SR arm (bicubic canvas) decodes at full canvas height
        canvas = self.out / "sr_clips" / "bicubic" / "c.mp4"
        process_clip(src, canvas, make_backend("bicubic", SRConfig()), None, "cpu", self.out / "wd",
                     phase2_scale=2, crf=18, preset="ultrafast")
        from highres_enhance import video as V
        h2 = V.probe(canvas).height
        out2 = H.run_job(self._job("bicubic", canvas, h2))
        self.assertEqual(int(out2["diag"]["decode_wh"][1]), h2)
        self.assertEqual(out2["result"]["n_words"], out["result"]["n_words"])  # same transcript
        import video_io
        self.assertEqual(video_io.ANALYSIS_MAX_HEIGHT, h2)  # the override is per job, in this process only


if __name__ == "__main__":
    unittest.main()
