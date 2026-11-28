"""Frame / fps / audio conservation, SR clip frame count, ROI, PSNR gate logic, resume of 03.

Needs the SR environment (numpy, cv2, torch) and ffmpeg on PATH. Synthetic clips only.
"""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # scripts/phase2

from highres_enhance import common as C  # noqa: E402

try:
    import cv2  # noqa: F401
    import numpy as np
    import torch  # noqa: F401
    import spandrel  # noqa: F401  -- SR environment only (the repo env lacks it)
    import torchvision  # noqa: F401
    HAVE = True
except ImportError:
    HAVE = False


def make_clip(path, seconds=2, fps=30, size="320x240", audio=True, video_offset=None):
    ff = C.find_tool("ffmpeg")
    cmd = [ff, "-v", "error", "-nostdin", "-y", "-f", "lavfi", "-i", f"testsrc2=size={size}:rate={fps}:duration={seconds}"]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=330:duration={seconds}"]
    cmd += ["-c:v", "libx264", "-bf", "2", "-pix_fmt", "yuv420p"]
    if audio:
        cmd += ["-c:a", "aac", "-shortest"]
    cmd.append(str(path))
    C.run_cmd(cmd, timeout=120)
    if video_offset:  # stream-copy trim -> non-zero start times, like the --max-seconds copies
        trimmed = path.with_name("trim_" + path.name)
        C.run_cmd([ff, "-v", "error", "-nostdin", "-y", "-i", path, "-t", f"{seconds - 0.5}", "-c", "copy",
                   "-avoid_negative_ts", "make_zero", trimmed], timeout=120)
        return trimmed
    return path


class _DropLast:
    name, kind, native_scale, needs_cuda = "drop_last", "frame", 2, False

    def upscale_stream(self, frames, n, workdir):
        frames = list(frames)
        for f in frames[:-1]:
            yield cv2.resize(f, (f.shape[1] * 2, f.shape[0] * 2))

    def describe(self):
        return {}


@unittest.skipUnless(HAVE, "needs the SR environment")
class VideoTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="hre_vid_"))
        C.configure_guard(self.tmp / "out", self.tmp / "data")
        (self.tmp / "data").mkdir()
        self.out = self.tmp / "out"
        self.out.mkdir()

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _sr(self, src, backend, name="x.mp4"):
        from highres_enhance import video as V
        from highres_enhance.sr_pipeline import process_clip
        info = V.probe(src)
        roi = {"x": 64, "y": 48, "w": 128, "h": 96}
        return process_clip(src, self.out / name, backend, roi, "cpu", self.out / "wd", phase2_scale=2,
                            native_out=self.out / "native" / name, crf=18, preset="ultrafast"), info

    def test_bicubic_and_realesr_keep_frames_fps_audio(self):
        from highres_enhance import video as V
        from highres_enhance.sr_models import SRConfig, make_backend
        src = make_clip(self.tmp / "data" / "src.mp4")
        meta, info = self._sr(src, make_backend("bicubic", SRConfig()), "bic.mp4")
        self.assertTrue(meta["conservation"]["ok"])
        out = V.probe(self.out / "bic.mp4")
        self.assertEqual(out.n_frames, info.n_frames)
        self.assertEqual(out.fps_str, info.fps_str)
        self.assertEqual((out.width, out.height), (info.width * 2, info.height * 2))
        self.assertEqual(V.audio_md5(src), V.audio_md5(self.out / "bic.mp4"))
        wf = C.DEFAULT_WEIGHTS_DIR / "realesrgan" / "realesr-general-x4v3.pth"
        if wf.exists():
            b = make_backend("realesr_general_x4v3", SRConfig(full_hash=False))
            b.load("cpu")
            meta, _ = self._sr(src, b, "gen.mp4")
            self.assertTrue(meta["conservation"]["ok"])
            self.assertEqual(V.probe(self.out / "native" / "gen.mp4").width, 128 * 4)

    def test_nonzero_start_times_are_kept(self):
        from highres_enhance import video as V
        from highres_enhance.sr_models import SRConfig, make_backend
        src = make_clip(self.tmp / "data" / "src.mp4", seconds=3, video_offset=True)
        meta, info = self._sr(src, make_backend("bicubic", SRConfig()))
        out = V.probe(self.out / "x.mp4")
        self.assertGreater(info.v_start, 0.01)  # the trimmed source really starts late
        self.assertAlmostEqual(out.v_start, info.v_start, delta=V.START_TOL)
        self.assertAlmostEqual(out.a_start, info.a_start, delta=V.START_TOL)

    def test_dropped_frame_is_an_error_and_leaves_no_output(self):
        src = make_clip(self.tmp / "data" / "src.mp4")
        with self.assertRaises(ValueError):  # zip(strict=True): SR stream shorter than the source
            self._sr(src, _DropLast())
        self.assertFalse((self.out / "x.mp4").exists())
        self.assertFalse((self.out / "native" / "x.mp4").exists())
        self.assertEqual([p for p in self.out.rglob("*") if p.name.startswith(".~")], [])

    def test_conservation_detects_reencoded_audio_and_fps(self):
        from highres_enhance import video as V
        src = make_clip(self.tmp / "data" / "src.mp4")
        ff = C.find_tool("ffmpeg")
        bad_audio, bad_fps = self.out / "a.mp4", self.out / "f.mp4"
        C.run_cmd([ff, "-v", "error", "-y", "-i", src, "-vf", "scale=640:480", "-c:a", "aac", "-b:a", "64k", bad_audio])
        C.run_cmd([ff, "-v", "error", "-y", "-i", src, "-vf", "scale=640:480,fps=25", "-c:a", "copy", bad_fps])
        with self.assertRaisesRegex(V.ConservationError, "audio"):
            V.check_conservation(src, bad_audio, 2)
        with self.assertRaisesRegex(V.ConservationError, "frame"):
            V.check_conservation(src, bad_fps, 2)

    def test_temporal_alignment_check(self):
        from highres_enhance.sr_models import TemporalMisalignment, check_temporal_alignment
        rng = np.random.default_rng(0)
        lr = [rng.integers(0, 255, (40, 40, 3), dtype=np.uint8) for _ in range(20)]
        up = [cv2.resize(f, (80, 80), interpolation=cv2.INTER_NEAREST) for f in lr]
        self.assertEqual(check_temporal_alignment(lr, up), 0)
        with self.assertRaises(TemporalMisalignment):
            check_temporal_alignment(lr, up[1:] + up[-1:])

    def test_roi_math_and_no_face(self):
        from highres_enhance import roi as R
        from highres_enhance import video as V
        r = R.compute_roi([(900, 400, 100, 130), (910, 405, 100, 130)], 1920, 1080)
        self.assertEqual(r["w"] % R.ALIGN, 0)
        self.assertEqual(r["h"] % R.ALIGN, 0)
        self.assertLessEqual(r["x"], 900)
        self.assertGreaterEqual(r["x"] + r["w"], 1010)
        edge = R.compute_roi([(0, 0, 100, 130)], 1920, 1080)
        self.assertEqual((edge["x"], edge["y"]), (0, 0))
        src = make_clip(self.tmp / "data" / "src.mp4", audio=False)
        with self.assertRaises(R.NoFaceError):
            R.detect_roi(src, V.probe(src))

    def test_psnr_gate_logic(self):
        from highres_enhance import sanity as S
        seq = S.synthetic_sequence(5, 128)

        class Noise:  # garbage output -> must fail
            name, native_scale = "noise", 4

            def upscale_stream(self, frames, n, wd):
                rng = np.random.default_rng(1)
                for f in frames:
                    yield rng.integers(0, 255, (f.shape[0] * 4, f.shape[1] * 4, 3), dtype=np.uint8)

        class Sharp:  # returns the ground truth -> must pass
            name, native_scale = "sharp", 4

            def upscale_stream(self, frames, n, wd):
                for i, _ in enumerate(frames):
                    yield Sharp.hr[i % len(Sharp.hr)]
        Sharp.hr = seq
        self.assertFalse(S.run_sanity(Noise(), seq, self.out)["passed"])
        self.assertTrue(S.run_sanity(Sharp(), seq, self.out)["passed"])


@unittest.skipUnless(HAVE, "needs the SR environment")
class StepResumeTest(unittest.TestCase):
    """03 run twice on a tiny fake sample: the second run must skip the finished clip."""

    def test_03_resume(self):
        tmp = Path(tempfile.mkdtemp(prefix="hre_resume_"))
        try:
            out, data = tmp / "out", tmp / "data"
            data.mkdir()
            C.configure_guard(out, data)
            src = make_clip(tmp / "src.mp4")
            (out / "samples" / "clips").mkdir(parents=True)
            (out / "samples" / "transcripts").mkdir(parents=True)
            os.replace(src, out / "samples" / "clips" / "fake_clip.mp4")
            C.write_csv(out / "samples" / "samples.csv",
                        ["tier", "reporter", "clip_file", "local_clip", "local_transcript", "local_duration_sec",
                         "face_height_px"],
                        [{"tier": "low", "reporter": "r", "clip_file": "data/r_solo_clips/fake_clip.mp4",
                          "local_clip": "samples/clips/fake_clip.mp4", "local_transcript": "samples/transcripts/x.json",
                          "local_duration_sec": 2.0, "face_height_px": 90}])
            cmd = [sys.executable, str(Path(__file__).parent / "03_run_sr.py"), "--out-root", str(out), "--data-dir",
                   str(data), "--device", "cpu", "--models", "bicubic"]
            env = dict(os.environ, PYTHONUTF8="1")
            r1 = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600)
            self.assertEqual(r1.returncode, 0, r1.stdout[-2000:] + r1.stderr[-2000:])
            mp4 = out / "sr_clips" / "bicubic" / "fake_clip.mp4"
            self.assertTrue(mp4.exists())
            mtime = mp4.stat().st_mtime_ns
            r2 = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600)
            self.assertEqual(r2.returncode, 0)
            self.assertIn("skip (done)", r2.stdout)
            self.assertEqual(mp4.stat().st_mtime_ns, mtime)
            runs = C.read_csv(out / "sr_clips" / "bicubic" / "_runs.csv")
            self.assertEqual(len(runs), 1)
        finally:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
