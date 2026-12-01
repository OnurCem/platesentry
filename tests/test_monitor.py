import threading
import unittest

from platesentry.monitor import Monitor, analysis_gate, safe_name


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

    def test_percent_does_not_override_a_reported_layer(self):
        # Seen on a P1S: mc_percent was already 5 at layer 1 of 599, because it counts preparation
        self.assertIsNotNone(analysis_gate(self.status(layer=1, total_layers=599, percent=5), 2))

    def test_missing_layer_number_uses_percent(self):
        # layer_num is sometimes missing; 43% of 20 layers is layer 8
        self.assertIsNone(analysis_gate(self.status(layer=0, total_layers=20, percent=43), 2))
        self.assertIsNone(analysis_gate(self.status(layer=None, total_layers=20, percent=43), 2))

    def test_percent_estimate_discounts_preparation(self):
        status = self.status(layer=0, total_layers=100, percent=5)
        self.assertIsNone(analysis_gate(status, 2))  # 5% of 100 layers
        self.assertIsNotNone(analysis_gate(status, 2, prep_percent=4))  # only 1% after preparation

    def test_missing_stage_field(self):
        self.assertIsNone(analysis_gate(self.status(stage=None), 2))


class PreparationTrackingTest(unittest.TestCase):
    def monitor(self):
        m = Monitor.__new__(Monitor)  # no camera or printer connections
        m.cfg, m.lock, m.enabled, m.printer = {"min_layer": 2}, threading.Lock(), True, object()
        m.prep_job, m.prep_percent = None, 0
        return m

    def test_percent_reported_while_preparing_is_discounted(self):
        m = self.monitor()
        job = {"job": "Phone holder", "total_layers": 100}
        m._track_preparation(dict(job, state="PREPARE", stage=0, layer=0, percent=0))
        m._track_preparation(dict(job, state="RUNNING", stage=14, layer=0, percent=4))
        printing = dict(job, state="RUNNING", stage=0, layer=0, percent=5)
        m._track_preparation(printing)
        self.assertEqual(m.prep_percent, 4)
        self.assertEqual(m._waiting_reason(printing), "Waiting for layer 2")
        self.assertEqual(m._waiting_reason(dict(printing, percent=7)), "")

    def test_state_does_not_deadlock(self):
        m = self.monitor()

        class Stub:
            connected = True

            def latest(self):
                return None, 0

            def snapshot(self):
                return {"job": "A", "state": "RUNNING", "stage": 0, "layer": 5, "total_layers": 100, "percent": 9}

        m.camera = m.printer = Stub()
        m.cfg.update(auto_pause=False, model="m", check_interval_sec=30, failures_to_alert=3)
        m.reference = None
        m.reference_status, m.streak, m.last_error, m.last_check = "Ready", 0, "", 0.0
        m.crop_source = ""
        m.history, m.alerts_dir = [], "/nonexistent"
        result = {}
        t = threading.Thread(target=lambda: result.update(m.state()), daemon=True)
        t.start()
        t.join(2)
        self.assertFalse(t.is_alive(), "Monitor.state() deadlocked")
        self.assertEqual(result["waiting_reason"], "")

    def test_new_job_resets_preparation(self):
        m = self.monitor()
        m._track_preparation({"job": "A", "state": "RUNNING", "stage": 2, "layer": 0, "percent": 30})
        m._track_preparation({"job": "B", "state": "RUNNING", "stage": 0, "layer": 50, "percent": 40})
        self.assertEqual((m.prep_job, m.prep_percent), ("B", 0))


class SafeNameTest(unittest.TestCase):
    def test_safe_name(self):
        self.assertEqual(safe_name("Whisker Hook – Cat/../x"), "Whisker_Hook___Cat_.._x")
        self.assertEqual(safe_name(""), "job")


if __name__ == "__main__":
    unittest.main()
