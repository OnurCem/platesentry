import unittest

from platesentry.detector import build_context


class BuildContextTest(unittest.TestCase):
    def test_layer_and_reference(self):
        text = build_context({"layer": 50, "total_layers": 100, "percent": 48},
                             {"objects": ["Benchy"], "max_z_mm": 48.0}, 24.0)
        self.assertIn("layer 50 of 100", text)
        self.assertIn("Benchy", text)
        self.assertIn("48.0 mm", text)
        self.assertIn("about 24.0 mm", text)

    def test_percent_only(self):
        self.assertEqual(build_context({"layer": 0, "percent": 30}, None, None), "Print progress: 30% done.")

    def test_empty(self):
        self.assertEqual(build_context(None, None, None), "")


if __name__ == "__main__":
    unittest.main()
