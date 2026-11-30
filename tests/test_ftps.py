import unittest

from platesentry.ftps import match_job_file

FILES = [
    "/cache/Cathook.3mf",
    "/cache/Garden hose sprayer .3mf",
    "/cache/USB_set.stl.3mf",
    "/cache/Benchy.gcode.3mf",
    "/model.3mf",
]


class MatchJobFileTest(unittest.TestCase):
    def test_exact_names(self):
        self.assertEqual(match_job_file(FILES, "Cathook"), "/cache/Cathook.3mf")
        self.assertEqual(match_job_file(FILES, "Garden hose sprayer "), "/cache/Garden hose sprayer .3mf")
        self.assertEqual(match_job_file(FILES, "USB_set.stl"), "/cache/USB_set.stl.3mf")
        self.assertEqual(match_job_file(FILES, "Benchy"), "/cache/Benchy.gcode.3mf")

    def test_gcode_file_wins(self):
        self.assertEqual(match_job_file(FILES, "Cathook", "model.3mf"), "/model.3mf")

    def test_fuzzy_and_missing(self):
        self.assertEqual(match_job_file(FILES, "garden-hose sprayer"), "/cache/Garden hose sprayer .3mf")
        self.assertIsNone(match_job_file(FILES, "Nothing like this"))


if __name__ == "__main__":
    unittest.main()
