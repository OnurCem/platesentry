import unittest

from platesentry.monitor import analysis_gate, safe_name


class AnalysisGateTest(unittest.TestCase):
    def status(self, **kw):
        base = {"state": "RUNNING", "stage": 0, "stage_name": "Printing", "layer": 10, "total_layers": 100,
                "percent": 10}
        base.update(kw)
        return base

    def test_printing_is_analyzed(self):
        self.assertIsNone(analysis_gate(self.status(), 2))

    def test_not_running(self):
        self.assertIn("idle", analysis_gate(self.status(state="IDLE"), 2))
        self.assertEqual(analysis_gate(self.status(state="PREPARE"), 2), "Printer is preparing")

    def test_preparation_stage(self):
        reason = analysis_gate(self.status(stage=2, stage_name="Heating bed", layer=0, percent=0), 2)
        self.assertEqual(reason, "Waiting: Heating bed")

    def test_first_layers_are_skipped(self):
        self.assertIsNotNone(analysis_gate(self.status(layer=1, percent=1), 2))

    def test_lagging_layer_number_uses_percent(self):
        # layer_num often lags; 43% of 20 layers is layer 8
        self.assertIsNone(analysis_gate(self.status(layer=0, total_layers=20, percent=43), 2))

    def test_missing_stage_field(self):
        self.assertIsNone(analysis_gate(self.status(stage=None), 2))


class SafeNameTest(unittest.TestCase):
    def test_safe_name(self):
        self.assertEqual(safe_name("Whisker Hook – Cat/../x"), "Whisker_Hook___Cat_.._x")
        self.assertEqual(safe_name(""), "job")


if __name__ == "__main__":
    unittest.main()
