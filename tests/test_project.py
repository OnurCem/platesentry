import os
import unittest

from platesentry.project import expected_height, pick_plate, progress_ratio, read_project

from .helpers import PNG_1X1, make_3mf, tempdir


class ProjectTest(unittest.TestCase):
    def test_read_project(self):
        path = make_3mf(os.path.join(tempdir(), "job.gcode.3mf"), plate=2, max_z=33.96, layers=212,
                        objects=("Cathook", "Mount"))
        info = read_project(path)
        self.assertEqual(info["plate"], 2)
        self.assertEqual(info["max_z_mm"], 33.96)
        self.assertEqual(info["total_layers"], 212)
        self.assertEqual(info["objects"], ["Cathook", "Mount"])
        self.assertEqual(info["thumbnail"], PNG_1X1)

    def test_pick_plate_prefers_gcode_file(self):
        names = ["Metadata/plate_1.gcode", "Metadata/plate_3.gcode"]
        self.assertEqual(pick_plate(names, "Metadata/plate_3.gcode"), 3)
        self.assertEqual(pick_plate(names, ""), 1)
        self.assertEqual(pick_plate([], ""), 1)

    def test_expected_height(self):
        info = {"max_z_mm": 60.0, "total_layers": 300}
        self.assertEqual(expected_height(info, 150, 300), 30.0)
        self.assertEqual(expected_height(info, None, None, percent=25), 15.0)  # percent fallback
        self.assertEqual(expected_height(info, 150, None), 30.0)  # total from the 3MF
        self.assertIsNone(expected_height(None, 150, 300))
        self.assertIsNone(expected_height(info, 0, 300, 0))

    def test_progress_ratio_is_capped(self):
        self.assertEqual(progress_ratio(400, 300, None), 1.0)


if __name__ == "__main__":
    unittest.main()
