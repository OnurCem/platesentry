import csv
import json
import os
import time
import unittest

from platesentry import anomaly

from .helpers import tempdir

try:
    import numpy as np
except ImportError:
    np = None


def epoch(name):
    return time.mktime(time.strptime(name, "%Y%m%d-%H%M%S"))


class FrameLoadingTest(unittest.TestCase):
    def test_time_from_name(self):
        self.assertEqual(anomaly._time_from_name("20261201-133645.jpg"), epoch("20261201-133645"))
        self.assertAlmostEqual(anomaly._time_from_name("frames/20261201-133645-621.jpg"),
                               epoch("20261201-133645") + 0.621)
        self.assertIsNone(anomaly._time_from_name("latest.jpg"))

    def test_load_captures_and_dataset(self):
        root = tempdir()
        with open(os.path.join(root, "index.csv"), "w", newline="") as f:
            f.write("file,time,layer,total_layers,percent\n20261201-133645.jpg,1796121405,279,599,40\n")
        caps = anomaly.load_captures(root)
        self.assertEqual(len(caps), 1)
        self.assertEqual((caps[0]["time"], caps[0]["layer"], caps[0]["label"]), (1796121405.0, 279, "ok"))

        with open(os.path.join(root, "labels.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["file", "label", "problem", "layer", "total_layers"])
            w.writerow(["frames/20261201-125108-621.jpg", "ok", "", "1", "599"])
            w.writerow(["frames/20261201-125201-629.jpg", "failure", "spaghetti", "2", "599"])
            w.writerow(["frames/20261201-125301-000.jpg", "", "", "3", "599"])
        ok = anomaly.load_dataset(root)
        self.assertEqual([r["layer"] for r in ok], [1])
        both = anomaly.load_dataset(root, labels=("ok", "failure"))
        self.assertEqual([r["problem"] for r in both], ["", "spaghetti"])


    def test_load_captures_with_labels(self):
        root = tempdir()
        with open(os.path.join(root, "index.csv"), "w", newline="") as f:
            f.write("file,time,layer,total_layers,percent,state,stage,job,label,problem\n"
                    "a.jpg,100,1,75,5,RUNNING,0,J,ok,\n"
                    "b.jpg,110,50,75,70,PAUSE,0,J,skip,\n"
                    "c.jpg,120,51,75,71,RUNNING,0,J,failure,air_printing\n")
        self.assertEqual([r["path"][-5:] for r in anomaly.load_captures(root)], ["a.jpg"])
        both = anomaly.load_captures(root, labels=("ok", "failure"))
        self.assertEqual([(r["label"], r["problem"]) for r in both], [("ok", ""), ("failure", "air_printing")])


class SplitTest(unittest.TestCase):
    def test_blocks_are_held_out_with_a_gap(self):
        times = [i * 10.0 for i in range(1000)]  # 10 s apart, 10 blocks of 100
        train, held = anomaly.time_block_split(times, n_blocks=10, holdout_every=5, gap_s=120.0)
        self.assertEqual(held, list(range(200, 300)) + list(range(700, 800)))
        self.assertFalse(set(train) & set(held))
        # Frames within 120 s of a held-out frame are dropped from training.
        for i in train:
            self.assertTrue(all(abs(times[i] - times[h]) >= 120.0 for h in held))
        self.assertNotIn(199, train)
        self.assertIn(187, train)
        self.assertEqual(len(train) + len(held) + 4 * 11, len(times))  # 110 s on each side

    def test_empty(self):
        self.assertEqual(anomaly.time_block_split([]), ([], []))


@unittest.skipUnless(np is not None, "numpy not installed (pip install -e '.[anomaly]')")
class ScorerTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.good = rng.normal(0, 0.05, (200, 16)) + np.eye(16)[0]  # a tight cluster
        self.times = np.arange(200) * 10.0

    def test_outlier_scores_higher_than_inliers(self):
        s = anomaly.KnnScorer(k=5).fit(self.good, self.times)
        inlier = self.good[:3] + 0.01
        outlier = np.eye(16)[1:3]
        self.assertTrue(s.score(outlier).min() > s.score(inlier).max())

    def test_scale_invariance(self):
        s = anomaly.KnnScorer(k=3).fit(self.good)
        np.testing.assert_allclose(s.score(self.good[5:8]), s.score(10 * self.good[5:8]), atol=1e-6)

    def test_calibrate_excludes_time_neighbours(self):
        s = anomaly.KnnScorer(k=5).fit(self.good, self.times)
        thr_loose = s.calibrate(0.99, exclude_within_s=0.0)  # includes itself: distance 0
        thr = s.calibrate(0.99, exclude_within_s=60.0)
        self.assertGreater(thr, thr_loose)
        self.assertEqual(s.threshold, thr)
        with self.assertRaises(ValueError):
            s.score(self.good[:1], self.times[:1], exclude_within_s=1e9)

    def test_fit_needs_k_frames(self):
        with self.assertRaises(ValueError):
            anomaly.KnnScorer(k=5).fit(self.good[:3])

    def test_save_and_load(self):
        s = anomaly.KnnScorer(k=4).fit(self.good, self.times)
        s.calibrate(0.95, 60.0)
        s.meta["model"] = "fake"
        path = os.path.join(tempdir(), "model.npz")
        s.save(path)
        t = anomaly.KnnScorer.load(path)
        self.assertEqual((t.k, t.meta["model"]), (4, "fake"))
        self.assertAlmostEqual(t.threshold, s.threshold)
        np.testing.assert_allclose(t.score(self.good[:5]), s.score(self.good[:5]))

    def test_temporal_changes(self):
        emb = np.array([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=float)
        pairs = anomaly.temporal_changes(emb, [0, 60, 120, 180], lag_s=60)
        self.assertEqual([(i, j) for i, j, _ in pairs], [(0, 1), (1, 2), (2, 3)])
        self.assertEqual([round(d, 6) for _, _, d in pairs], [0.0, 1.0, 0.0])
        # No partner within tolerance -> no pair.
        self.assertEqual(anomaly.temporal_changes(emb, [0, 500, 1000, 1500], lag_s=60), [])

    def test_summarize(self):
        self.assertEqual(anomaly.summarize([]), {"n": 0})
        s = anomaly.summarize([0.1, 0.2, 0.3])
        self.assertEqual((s["n"], s["min"], s["p50"], s["max"]), (3, 0.1, 0.2, 0.3))


@unittest.skipUnless(np is not None, "numpy not installed (pip install -e '.[anomaly]')")
class EvaluateLabeledTest(unittest.TestCase):
    def test_rates_and_delays(self):
        labels = ["ok"] * 6 + ["failure"] * 6
        scores = [0.1, 0.5, 0.5, 0.5, 0.1, 0.1,   # one run of 3 flagged ok frames
                  0.1, 0.5, 0.1, 0.5, 0.5, 0.5]   # first flag after 10 s, 3 in a row after 50 s
        frames = [{"label": l, "time": 10.0 * i} for i, l in enumerate(labels)]
        r = anomaly.evaluate_labeled(frames, np.array(scores), threshold=0.3, run=3)
        json.dumps(r)  # plain Python types only
        self.assertEqual((r["ok"]["flagged"], r["ok"]["flagged_rate"]), (3, 0.5))
        self.assertEqual((r["failure"]["flagged"], r["failure"]["flagged_rate"]), (4, 0.6667))
        self.assertEqual((r["seconds_to_first_flag"], r["seconds_to_alert"]), (10.0, 50.0))
        self.assertEqual(r["ok_alerts"], 1)

    def test_auroc(self):
        self.assertEqual(anomaly.auroc([0.9, 0.8], [0.1, 0.2]), 1.0)
        self.assertEqual(anomaly.auroc([0.1], [0.9]), 0.0)
        self.assertEqual(anomaly.auroc([0.5], [0.5]), 0.5)
        self.assertIsNone(anomaly.auroc([], [0.1]))

    def test_extend_bank_recalibrates(self):
        rng = np.random.default_rng(1)
        good = rng.normal(0, 0.05, (100, 8)) + np.eye(8)[0]
        s = anomaly.KnnScorer(k=3).fit(good, np.arange(100) * 10.0)
        s.calibrate(0.99, 60.0)
        new_part = rng.normal(0, 0.05, (50, 8)) + np.eye(8)[1]
        self.assertTrue((s.score(new_part) > s.threshold).all())
        t = anomaly.extend_bank(s, new_part[:40], 5000.0 + np.arange(40) * 10.0, exclude_within_s=60.0)
        self.assertEqual(len(t.bank), 140)
        self.assertEqual(t.meta["calibration_quantile"], 0.99)
        self.assertLess(t.score(new_part[40:]).max(), s.score(new_part[40:]).min())
        self.assertEqual(len(s.bank), 100)  # original untouched

    def test_no_failures(self):
        r = anomaly.evaluate_labeled([{"label": "ok", "time": 0.0}], [0.1], 0.3)
        self.assertIsNone(r["seconds_to_alert"])
        self.assertIsNone(r["failure"]["flagged_rate"])


class FakeEmbedder:
    """Embeds by file name: frames named *-odd* go to a different direction."""

    def __init__(self):
        self.calls = 0

    def embed_paths(self, paths, progress=False):
        self.calls += 1
        out = []
        for i, p in enumerate(paths):
            v = np.zeros(8)
            v[0] = 1.0
            v[1 + i % 3] = 0.05
            out.append(v)
        return np.array(out)


@unittest.skipUnless(np is not None, "numpy not installed (pip install -e '.[anomaly]')")
class ReportTest(unittest.TestCase):
    def test_report_end_to_end_with_fake_embeddings(self):
        root = tempdir()
        frames = []
        for i in range(300):
            path = os.path.join(root, "f%03d.jpg" % i)
            frames.append({"path": path, "time": 1000.0 + 10 * i, "layer": i, "total_layers": 300,
                           "label": "ok", "source": "captures"})
        fake = FakeEmbedder()
        cache = os.path.join(root, "cache", "emb.npz")
        emb = anomaly.embed_cached(frames, cache, "fake-model", embedder=fake)
        emb2 = anomaly.embed_cached(frames, cache, "fake-model", embedder=fake)
        self.assertEqual(fake.calls, 1)  # second call hits the cache
        np.testing.assert_allclose(emb, emb2)

        report, scorer = anomaly.build_report(frames, emb, k=5, quantile=0.99, gap_s=60.0, lags=(60.0,))
        self.assertEqual(report["held_out_frames"], 60)
        self.assertEqual(report["train_frames"] + report["held_out_frames"] + report["dropped_gap_frames"], 300)
        self.assertEqual(report["held_out_scores"]["n"], 60)
        self.assertIsNotNone(scorer.threshold)
        self.assertEqual(report["temporal_change"]["lag_60s"]["n"], 295)  # the first 5 frames have no partner
        self.assertIn("No failure frames", report["note"])


if __name__ == "__main__":
    unittest.main()
