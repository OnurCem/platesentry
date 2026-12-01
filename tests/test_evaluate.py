import csv
import json
import os
import time
import unittest

from platesentry.dataset import FrameRecorder, load_labeled
from platesentry.evaluate import evaluate, markdown_table, metrics

from .helpers import JPEG_FAKE, make_3mf, tempdir


def pred(label, verdict, confidence=0.9, problem="", predicted="none"):
    return {"file": "x", "label": label, "problem": problem, "verdict": verdict, "predicted_problem": predicted,
            "confidence": confidence, "latency_s": 1.0, "reason": ""}


class MetricsTest(unittest.TestCase):
    def test_confusion_and_rates(self):
        preds = [
            pred("failure", "failure", problem="spaghetti", predicted="spaghetti"),  # TP, problem right
            pred("failure", "failure", 0.3),                                         # low confidence -> FN
            pred("failure", "uncertain"),                                            # FN, uncertain
            pred("ok", "ok"),                                                        # TN
            pred("ok", "failure", 0.8),                                              # FP
            pred("ok", "uncertain"),                                                 # TN, uncertain
        ]
        m = metrics(preds, min_confidence=0.6)
        self.assertEqual((m["tp"], m["fp"], m["fn"], m["tn"]), (1, 1, 2, 2))
        self.assertEqual(m["precision"], 0.5)
        self.assertEqual(m["recall"], 0.333)
        self.assertEqual(m["false_alarm_rate"], 0.333)
        self.assertEqual(m["uncertain_rate"], 0.333)
        self.assertEqual(m["problem_accuracy"], 1.0)

    def test_empty_ratios_are_none(self):
        m = metrics([pred("ok", "ok")], 0.6)
        self.assertIsNone(m["precision"])
        self.assertIsNone(m["recall"])


class DatasetAndEvaluateTest(unittest.TestCase):
    def setUp(self):
        self.root = os.path.join(tempdir(), "dataset")
        ref = make_3mf(os.path.join(tempdir(), "Job.3mf"), max_z=40.0, layers=200)
        rec = FrameRecorder(self.root)
        status = {"job": "Job", "layer": 100, "total_layers": 200, "percent": 50}
        result = {"verdict": "ok", "problem": "none", "confidence": 0.9, "reason": "fine"}
        for _ in range(3):
            rec.record(JPEG_FAKE, status, ref, result, "test-model", 1.0)
        # Label the rows: ok, failure, (unlabeled)
        path = os.path.join(self.root, "labels.csv")
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        rows[0]["label"], rows[1]["label"], rows[1]["problem"] = "ok", "failure", "spaghetti"
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)

    def test_recorder_copies_reference(self):
        rows = load_labeled(self.root)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["reference"], "references/Job.3mf")
        self.assertTrue(os.path.isfile(os.path.join(self.root, rows[0]["file"])))

    def test_recorder_names_frames_by_capture_time(self):
        captured = time.mktime((2026, 12, 1, 13, 4, 33, 0, 0, -1)) + 0.25
        rec = FrameRecorder(os.path.join(tempdir(), "dataset"))
        name = rec.record(JPEG_FAKE, {"job": "Job"}, None, {"verdict": "ok"}, "m", 30.0, captured_at=captured)
        self.assertEqual(os.path.basename(name), "20261201-130433-250.jpg")

    def test_evaluate_with_reference_ablation(self):
        seen = []

        def make_analyzer(model):
            def analyze(frame, status, ref, height):
                seen.append((model, ref is not None, height))
                return {"verdict": "failure", "problem": "spaghetti", "confidence": 0.9, "reason": ""}
            return analyze

        results = evaluate(load_labeled(self.root), self.root, ["a", "b"], make_analyzer, 0.6,
                           ablate_reference=True)
        self.assertEqual([(r["model"], r["reference"]) for r in results],
                         [("a", True), ("a", False), ("b", True), ("b", False)])
        self.assertIn(("a", True, 20.0), seen)   # 3MF loaded, expected height 40 mm * 100/200
        self.assertIn(("a", False, None), seen)
        m = results[0]["metrics"]
        self.assertEqual((m["tp"], m["fp"]), (1, 1))
        table = markdown_table(results)
        self.assertIn("| a | yes |", table)
        json.dumps(results)  # results must be serializable


if __name__ == "__main__":
    unittest.main()
