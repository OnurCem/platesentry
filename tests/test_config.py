import json
import os
import unittest

from platesentry.config import DEFAULTS, load_config

from .helpers import tempdir


class ConfigTest(unittest.TestCase):
    def test_merges_and_ignores_unknown(self):
        path = os.path.join(tempdir(), "config.json")
        with open(path, "w") as f:
            json.dump({"printer_ip": "10.0.0.5", "typo_key": 1}, f)
        with self.assertLogs("platesentry.config", level="WARNING"):
            cfg = load_config(path)
        self.assertEqual(cfg["printer_ip"], "10.0.0.5")
        self.assertNotIn("typo_key", cfg)
        self.assertEqual(cfg["model"], DEFAULTS["model"])


if __name__ == "__main__":
    unittest.main()
