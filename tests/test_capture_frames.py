import csv
import importlib.util
import os
import unittest

from .helpers import tempdir

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("capture_frames", os.path.join(ROOT, "tools", "capture_frames.py"))
cf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cf)

T0 = 1796126043.0  # any fixed time


def printer(state, job="Cube"):
    return {"state": state, "job": job, "layer": 5, "total_layers": 75, "percent": 7, "stage": 0}


class CaptureSessionTest(unittest.TestCase):
    def test_single_folder_keeps_every_frame(self):
        s = cf.CaptureSession("out")
        self.assertEqual(s.folder_for(printer("IDLE"), T0), "out")
        self.assertEqual(s.folder_for(printer("RUNNING"), T0 + 10), "out")

    def test_only_printing_skips_idle_and_preparation(self):
        s = cf.CaptureSession("out", only_printing=True)
        self.assertIsNone(s.folder_for(printer("IDLE"), T0))
        self.assertIsNone(s.folder_for(printer("PREPARE"), T0))
        self.assertEqual(s.folder_for(printer("RUNNING"), T0), "out")
        self.assertIsNone(s.folder_for(printer("FINISH"), T0))

    def test_one_folder_per_print_and_a_pause_stays_in_it(self):
        s = cf.CaptureSession("out", per_job=True, only_printing=True)
        first = s.folder_for(printer("RUNNING", "Phone holder"), T0)
        self.assertTrue(os.path.basename(first).endswith("_Phone_holder"))
        self.assertEqual(s.folder_for(printer("PAUSE", "Phone holder"), T0 + 60), first)
        self.assertEqual(s.folder_for(printer("RUNNING", "Phone holder"), T0 + 120), first)
        self.assertIsNone(s.folder_for(printer("FINISH", "Phone holder"), T0 + 180))
        # The same part printed again later gets its own folder
        again = s.folder_for(printer("RUNNING", "Phone holder"), T0 + 7200)
        self.assertNotEqual(again, first)
        # A different job starting right away too
        other = s.folder_for(printer("RUNNING", "Cube"), T0 + 7210)
        self.assertTrue(other.endswith("_Cube"))
        self.assertNotEqual(other, again)

    def test_save_writes_frame_and_index(self):
        out = tempdir()
        s = cf.CaptureSession(out, per_job=True, only_printing=True)
        p = printer("RUNNING", "Cube/../x")
        folder = s.folder_for(p, T0)
        self.assertEqual(os.path.dirname(folder), out)  # the job name cannot escape the folder
        path = s.save(folder, p, b"jpeg", T0)
        s.save(folder, p, b"jpeg", T0 + 10)
        self.assertTrue(os.path.isfile(path))
        with open(os.path.join(folder, "index.csv"), newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 2)
        self.assertEqual((rows[0]["state"], rows[0]["layer"], rows[0]["job"]), ("RUNNING", "5", "Cube/../x"))


if __name__ == "__main__":
    unittest.main()
