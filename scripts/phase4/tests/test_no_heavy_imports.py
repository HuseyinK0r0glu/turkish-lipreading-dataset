"""Importing lipspot (as a spawned DataLoader worker does) loads no Phase 1-3 heavy module."""
import json
import subprocess
import sys
import unittest

import support

HEAVY = ["scenedetect", "dlib", "whisper", "zeyrek", "face_recognition", "mediapipe",
         "lemmatize", "segments", "video_io", "manifests", "presenter_filter", "common",
         "run_whisper", "cv2", "fairseq", "omegaconf"]

CODE = """
import json, sys
sys.path.insert(0, {phase4!r})
import lipspot, lipspot.paths, lipspot.contract
import lipspot.datasets.manifest, lipspot.datasets.crops
import lipspot.utils.config, lipspot.utils.state, lipspot.utils.atomic, lipspot.utils.seed
for name in ["lipspot.datasets.windows", "lipspot.datasets.sampler",
             "lipspot.datasets.gpu_augment", "lipspot.datasets.fbank",
             "lipspot.datasets.sentences",
             "lipspot.models", "lipspot.trainers.trainer", "lipspot.spotting.decode",
             "lipspot.spotting.gt", "lipspot.evaluation.spotting_metrics",
             "lipspot.ablations.matrix", "lipspot.models.avhubert.convert"]:
    try:
        __import__(name)
    except ModuleNotFoundError as e:
        if not e.name.startswith("lipspot"):
            raise
print(json.dumps([sorted(sys.modules), sys.path]))
"""


class NoHeavyImports(unittest.TestCase):
    def test_import_lipspot(self):
        out = subprocess.run([sys.executable, "-c", CODE.format(phase4=str(support.PHASE4))],
                             capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(out.returncode, 0, out.stderr)
        modules, path = json.loads(out.stdout.strip().splitlines()[-1])
        roots = {m.split(".")[0] for m in modules}
        loaded = sorted(set(HEAVY) & roots)
        self.assertEqual(loaded, [], f"lipspot imported heavy modules: {loaded}")
        self.assertFalse(any(p.replace("\\", "/").rstrip("/").endswith(("scripts/phase2",
                                                                        "scripts/phase3"))
                             for p in path), "lipspot put a Phase 2/3 folder on sys.path")


if __name__ == "__main__":
    unittest.main()
