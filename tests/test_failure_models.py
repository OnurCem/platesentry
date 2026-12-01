import contextlib
import importlib.util
import io
import os
import tempfile
import unittest
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("failure_models", os.path.join(ROOT, "tools", "failure_models.py"))
fm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fm)


def signed_volume(tris):
    v = 0.0
    for a, b, c in tris:
        v += (a[0] * (b[1] * c[2] - b[2] * c[1])
              - a[1] * (b[0] * c[2] - b[2] * c[0])
              + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0
    return v


class FailureModelsTest(unittest.TestCase):
    def test_boxes_are_closed_and_face_outward(self):
        for name, boxes in fm.MODELS.items():
            for lo, hi in boxes:
                tris = fm.box_triangles(lo, hi)
                edges = Counter()
                for t in tris:
                    for i in range(3):
                        edges[(t[i], t[(i + 1) % 3])] += 1
                # Closed and consistently wound: every directed edge once, with its reverse once.
                for (a, b), n in edges.items():
                    self.assertEqual(n, 1, name)
                    self.assertEqual(edges[(b, a)], 1, name)
                expected = (hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2])
                self.assertAlmostEqual(signed_volume(tris), expected, places=6, msg=name)

    def test_models_sit_on_the_plate(self):
        for name, boxes in fm.MODELS.items():
            self.assertEqual(min(lo[2] for lo, _ in boxes), 0, name)

    def test_spaghetti_island_floats_and_does_not_touch_the_cube(self):
        cube, island = fm.MODELS["C_spaghetti_island"]
        self.assertGreater(island[0][2], 10)
        self.assertGreater(island[0][0], cube[1][0])  # gap in x

    def test_main_writes_ascii_stl(self):
        with tempfile.TemporaryDirectory() as d:
            with contextlib.redirect_stdout(io.StringIO()):
                fm.main(["--out", d])
            for name in fm.MODELS:
                with open(os.path.join(d, name + ".stl"), encoding="ascii") as f:
                    text = f.read()
                self.assertTrue(text.startswith("solid " + name))
                self.assertEqual(text.count("facet normal"), 12 * len(fm.MODELS[name]))


if __name__ == "__main__":
    unittest.main()
