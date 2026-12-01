import unittest

import re

from platesentry.detector import PROMPT, SCHEMA, build_context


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


class PromptTest(unittest.TestCase):
    def test_no_height_threshold_to_copy(self):
        # On a real print, gemma3:4b repeated "the parts should already be at least 10 mm tall" as soon as the
        # expected height passed 10 mm and flagged a clearly visible 13 mm part as air printing.
        self.assertIsNone(re.search(r"\d+ ?mm", PROMPT))

    def test_observation_comes_before_the_verdict(self):
        self.assertEqual(list(SCHEMA["properties"])[0], "observation")
        self.assertEqual(SCHEMA["required"][0], "observation")


if __name__ == "__main__":
    unittest.main()
