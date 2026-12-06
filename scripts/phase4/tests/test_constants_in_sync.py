"""lipspot.contract copies constants and frame math from Phase 2; this keeps them equal.

segments.py / video_io.py are parsed with `ast` (never imported: they pull whisper,
zeyrek, cv2). Constants are compared by value; `frame_of`, `span_frames` and
`padded_window` are extracted from the source, executed against stubs, and compared with
the lipspot copies on random inputs, including exact .5 ties.
"""
import ast
import random
import unittest
from types import SimpleNamespace

import numpy as np

import support  # noqa: F401
from lipspot import contract as K

SEGMENTS = support.REPO / "scripts" / "phase2" / "segments.py"
VIDEO_IO = support.REPO / "scripts" / "phase2" / "video_io.py"


def module_ast(path):
    return ast.parse(path.read_text(encoding="utf-8"))


def constants(tree):
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and \
                isinstance(node.targets[0], ast.Name):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    return out


def function(tree, name, namespace):
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            mod = ast.Module(body=[node], type_ignores=[])
            exec(compile(mod, "<phase2>", "exec"), namespace)
            return namespace[name]
    raise AssertionError(f"{name} not found")


class ConstantsInSync(unittest.TestCase):
    def test_constants(self):
        seg, vio = constants(module_ast(SEGMENTS)), constants(module_ast(VIDEO_IO))
        self.assertEqual(seg["PAD_FRAMES"], K.PAD_FRAMES)
        self.assertEqual(seg["APOSTROPHES"], K.APOSTROPHES)
        self.assertEqual(vio["FPS"], K.FPS)
        self.assertEqual(vio["AUDIO_RATE"], K.AUDIO_RATE)

    def test_frame_math_matches_segments(self):
        vio_tree, seg_tree = module_ast(VIDEO_IO), module_ast(SEGMENTS)
        from typing import Optional, Tuple
        ns = {"FPS": K.FPS, "PAD_FRAMES": K.PAD_FRAMES, "Optional": Optional, "Tuple": Tuple}
        frame_of = function(vio_tree, "frame_of", ns)
        ns["frame_of"] = frame_of
        span_frames = function(seg_tree, "span_frames", dict(ns, Track=object))
        padded_window = function(seg_tree, "padded_window", dict(ns, Track=object))
        rng = random.Random(7)
        for _ in range(3000):
            t = rng.randrange(0, 2000) * 0.02          # Whisper's grid: .5 ties included
            self.assertEqual(frame_of(t), K.frame_of(t))
        nrng = np.random.default_rng(3)
        for _ in range(2000):
            n = int(nrng.integers(20, 300))
            off = int(nrng.integers(-8, 9))
            s = round(float(nrng.uniform(-0.2, n / 25 + 0.2)) / 0.02) * 0.02
            e = s + round(float(nrng.uniform(0, 1.2)) / 0.02) * 0.02
            good = nrng.random(n) > 0.05
            track = SimpleNamespace(n=n, offset=off, good=good)
            ref = span_frames(track, s, e)
            self.assertEqual(ref, K.span_frames(n, off, s, e))
            if ref:
                self.assertEqual(padded_window(track, *ref), K.padded_window(good, *ref))
                c0, c1 = K.core_span([s], [e], [off], [padded_window(track, *ref)[1]])
                self.assertEqual((int(c0[0]), int(c1[0])), ref)


if __name__ == "__main__":
    unittest.main()
