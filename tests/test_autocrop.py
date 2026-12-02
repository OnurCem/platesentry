import io
import json
import os
import threading
import unittest
import zipfile

from PIL import Image

from platesentry.autocrop import CropPlanner, crops_for, group_boxes
from platesentry.camera_model import CameraModel, fit, initial_guess, load_camera
from platesentry.project import find_parts, layer_height_mm, read_project, scan_gcode

from .helpers import tempdir


def square(x0, y0, x1, y1, e="E.05"):
    return ["G1 X%s Y%s" % (x0, y0), "G1 X%s Y%s %s" % (x1, y0, e), "G1 X%s Y%s %s" % (x1, y1, e),
            "G1 X%s Y%s %s" % (x0, y1, e), "G1 X%s Y%s %s" % (x0, y0, e)]


def gcode(layers):
    """layers: list of (z, [squares]) in object features, after a purge line that must be ignored."""
    lines = ["; HEADER_BLOCK_START", "; total layer number: %d" % len(layers), "; HEADER_BLOCK_END", "M83",
             "G1 X18 Y1", "G1 X240 Y1 E15"]  # purge line at the front of the plate
    for n, (z, squares) in enumerate(layers, 1):
        lines += ["; CHANGE_LAYER", "; Z_HEIGHT: %s" % z, "; layer num/total_layer_count: %d/%d" % (n, len(layers)),
                  "; FEATURE: Outer wall"]
        for sq in squares:
            lines += square(*sq)
        lines += ["; FEATURE: Prime tower"] + square(240, 240, 250, 250)
    lines += ["; EXECUTABLE_BLOCK_END", "G1 X0 Y0 E5"]
    return "\n".join(lines) + "\n"


def make_job(path, layers, objects, printer="Bambu Lab P1S"):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("Metadata/plate_1.gcode", gcode(layers))
        z.writestr("Metadata/plate_1.json", json.dumps({"bbox_objects": [
            {"name": n, "bbox": b, "layer_height": 0.2} for n, b in objects]}))
        z.writestr("Metadata/project_settings.config", json.dumps({"printer_model": printer}))
    return path


def jpeg(w=1280, h=720):
    out = io.BytesIO()
    Image.new("RGB", (w, h)).save(out, "JPEG")
    return out.getvalue()


P1S = load_camera(None, "Bambu Lab P1S")


class GeometryTest(unittest.TestCase):
    def test_parts_layers_and_island(self):
        # Cube A with an island next to it from layer 2 (missing from the first-layer json box), cube B far away.
        layers = [(0.2, [(100, 100, 120, 120), (200, 30, 220, 50)]),
                  (0.4, [(100, 100, 120, 120), (125, 105, 150, 115), (200, 30, 220, 50)]),
                  (0.6, [(100, 100, 120, 120)])]
        path = make_job(os.path.join(tempdir(), "job.3mf"), layers,
                        [("A", [100, 100, 120, 120]), ("B", [200, 30, 220, 50])])
        info = read_project(path)
        g = info["geometry"]
        self.assertEqual(g["layer_z"], [0.2, 0.4, 0.6])
        self.assertEqual(g["printer_model"], "Bambu Lab P1S")
        parts = sorted(g["parts"], key=lambda p: p["bbox"][0])
        self.assertEqual(len(parts), 2)  # no purge line, no prime tower
        a, b = parts
        self.assertEqual(a["names"], ["A"])
        self.assertLessEqual(a["bbox"][0], 100)
        self.assertGreaterEqual(a["bbox"][2], 150)  # the island belongs to A
        self.assertEqual((a["z_min"], a["z_max"]), (0.2, 0.6))
        self.assertEqual((b["names"], b["z_max"]), (["B"], 0.4))
        self.assertEqual(layer_height_mm(info, 2), 0.4)
        self.assertEqual(layer_height_mm(info, 99), 0.6)

    def test_arcs_are_followed(self):
        lines = ["M83", "; Z_HEIGHT: 0.2", "; FEATURE: Outer wall", "G1 X100 Y100", "G2 X120 Y100 I10 J0 E1"]
        cells = scan_gcode(iter(lines))["cells"]
        ys = [j for _, j in cells]
        # A clockwise half circle from (100,100) to (120,100) around (110,100) goes up to y = 110.
        self.assertEqual(max(ys), 22)

    def test_without_gcode_the_first_layer_boxes_are_used(self):
        path = os.path.join(tempdir(), "nogcode.3mf")
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("Metadata/plate_1.json", json.dumps({"bbox_objects": [{"name": "A", "bbox": [1, 2, 3, 4]}]}))
        parts = read_project(path)["geometry"]["parts"]
        self.assertEqual(parts[0]["bbox"], [1.0, 2.0, 3.0, 4.0])
        self.assertTrue(parts[0]["first_layer_only"])

    def test_find_parts_joins_cells_one_gap_apart(self):
        cells = {(0, 0): [0.2, 1], (2, 0): [0.2, 1], (6, 0): [0.2, 1]}
        self.assertEqual(len(find_parts(cells)), 2)


class CameraModelTest(unittest.TestCase):
    def test_fit_recovers_a_known_camera(self):
        true = initial_guess((-20.0, 20.0, 12.0))
        true.p.update(k1=0.08, k2=-0.05, fy=true.p["fx"] * 1.1, cx=700.0)
        true = CameraModel(true.p)
        pts = []
        for x in (20, 128, 230):
            for y in (20, 128, 230):
                for z_now in (0.5, 40, 100):
                    for h in (0.0, z_now):
                        uv = true.project_bed(x, y, h, z_now)
                        if uv and 0 <= uv[0] < 1280 and 0 <= uv[1] < 720:
                            pts.append({"x": x, "y": y, "h": h, "z_now": z_now, "u": uv[0], "v": uv[1]})
        pts.append(dict(pts[0], x=None, x0=60.0))  # a point with an unknown x
        model, rms, _ = fit(pts, initial_guess((-30.0, 0.0, 0.0)))
        self.assertLess(rms, 0.5)
        self.assertAlmostEqual(model.p["cam_z"], 12.0, delta=1.0)

    def test_save_and_load(self):
        path = os.path.join(tempdir(), "cam.json")
        P1S.save(path)
        again = CameraModel.load(path)
        self.assertEqual(again.project(100, 100, -10), P1S.project(100, 100, -10))

    def test_shipped_p1s_calibration_sees_the_plate_centre(self):
        u, v = P1S.project_bed(128, 128, 0, 0.2)
        self.assertTrue(400 < u < 900 and 250 < v < 450)


class AutoCropTest(unittest.TestCase):
    def geometry(self, *parts):
        return {"parts": [{"bbox": list(b), "z_min": 0.2, "z_max": 15.0, "names": [str(i)]}
                          for i, b in enumerate(parts)], "printer_model": "Bambu Lab P1S"}

    def inside(self, crop, u, v):
        return crop[0] * 1280 <= u <= crop[2] * 1280 and crop[1] * 720 <= v <= crop[3] * 720

    def test_crop_follows_the_bed_down(self):
        g = self.geometry((118, 118, 138, 138))
        low = crops_for(g, P1S, 1.0)[0]
        high = crops_for(dict(g, parts=[dict(g["parts"][0], z_max=100.0)]), P1S, 100.0)[0]
        self.assertGreater(high[3], low[3])  # the plate under the part is lower in the frame

    def test_parts_near_the_edges_stay_inside(self):
        for bbox in ((5, 120, 25, 140), (230, 5, 250, 25), (230, 230, 250, 250), (120, 230, 140, 250),
                     (120, 5, 140, 25)):
            crops = crops_for(self.geometry(bbox), P1S, 10.0)
            self.assertEqual(len(crops), 1, bbox)
            for x in (bbox[0], bbox[2]):
                for y in (bbox[1], bbox[3]):
                    for h in (0.0, 10.0):
                        u, v = P1S.project_bed(x, y, h, 10.0)
                        if 0 <= u <= 1280 and 0 <= v <= 720:
                            self.assertTrue(self.inside(crops[0], u, v), (bbox, x, y, h))

    def test_close_parts_share_a_crop_and_far_parts_get_their_own(self):
        close = crops_for(self.geometry((100, 120, 120, 140), (140, 120, 160, 140)), P1S, 10.0)
        self.assertEqual(len(close), 1)
        far = crops_for(self.geometry((20, 200, 40, 220), (220, 20, 240, 40)), P1S, 10.0)
        self.assertEqual(len(far), 2)

    def test_parts_not_printed_yet_are_skipped(self):
        g = self.geometry((20, 200, 40, 220), (220, 20, 240, 40))
        g["parts"][1]["z_min"] = 12.0
        self.assertEqual(len(crops_for(g, P1S, 5.0)), 1)

    def test_too_many_groups_become_one_crop(self):
        boxes = [(0, 0, 10, 10), (500, 0, 510, 10), (1000, 0, 1010, 10)]
        groups = group_boxes(boxes, 1280, {"merge_max_width": 0.3, "merge_min_fill": 0.3, "max_groups": 2})
        self.assertEqual(len(groups), 1)

    def test_planner_fallbacks(self):
        ref = {"geometry": self.geometry((118, 118, 138, 138))}
        frame = jpeg()
        crops, source = CropPlanner({"auto_crop": True, "crop": [0.1, 0.1, 0.9, 0.9]}).plan(frame, ref, 50)
        self.assertEqual(source, "auto")
        self.assertEqual(CropPlanner({"crop": [0.1, 0.1, 0.9, 0.9]}).plan(frame, None, 50),
                         ([[0.1, 0.1, 0.9, 0.9]], "manual"))
        self.assertEqual(CropPlanner({"auto_crop": False}).plan(frame, ref, 50), ([None], "whole frame"))
        other = {"geometry": dict(ref["geometry"], printer_model="Unknown printer")}
        self.assertEqual(CropPlanner({"auto_crop": True}).plan(frame, other, 50), ([None], "whole frame"))
        self.assertEqual(CropPlanner({"auto_crop": "off"}).plan(frame, ref, 50), ([None], "whole frame"))

    def test_when_needed_keeps_the_manual_crop_while_it_holds_the_parts(self):
        frame = jpeg()
        fixed = [0.28, 0.19, 0.78, 1.0]
        middle = {"geometry": self.geometry((118, 118, 138, 138))}
        corner = {"geometry": self.geometry((5, 230, 25, 250))}
        planner = CropPlanner({"crop": fixed})  # "when_needed" is the default
        self.assertEqual(planner.mode, "when_needed")
        self.assertEqual(planner.plan(frame, middle, 50), ([fixed], "manual"))
        crops, source = planner.plan(frame, corner, 50)
        self.assertEqual(source, "auto")
        self.assertNotEqual(crops, [fixed])
        # Without a manual crop the automatic one is used, not the whole frame.
        self.assertEqual(CropPlanner({}).plan(frame, middle, 50)[1], "auto")
        # A part not printed yet does not need to be covered.
        later = {"geometry": self.geometry((118, 118, 138, 138), (5, 230, 25, 250))}
        later["geometry"]["parts"][1]["z_min"] = 30.0
        later["geometry"]["layer_z"] = [round(0.2 * i, 1) for i in range(1, 151)]  # layer 50 = 10 mm
        self.assertEqual(planner.plan(frame, later, 50), ([fixed], "manual"))

    def test_crop_mode_values(self):
        from platesentry.autocrop import crop_mode
        self.assertEqual([crop_mode(v) for v in (True, False, None, "Always", "off", "when_needed")],
                         ["always", "off", "off", "always", "off", "when_needed"])
        with self.assertRaises(ValueError):
            crop_mode("sometimes")


class GroupStreakTest(unittest.TestCase):
    def test_alert_needs_the_same_group_to_fail(self):
        from platesentry.monitor import Monitor

        m = Monitor.__new__(Monitor)
        m.cfg = {"min_confidence": 0.6, "failures_to_alert": 2, "auto_pause": False, "model": "m"}
        m.lock, m.reference, m.recorder = threading.Lock(), None, None
        m.data_dir = m.alerts_dir = tempdir()
        m.streak, m.group_streaks, m.next_group, m.crop_source, m.alerted = 0, [0], 0, "", False
        m.recheck_group = None
        m.history, m.last_error, m.last_check = [], "", 0.0

        class Planner:
            def plan(self, *a):
                return [[0, 0, 0.5, 1], [0.5, 0, 1, 1]], "auto"

        checked = []

        class Detector:
            def analyze(self, frame, status, ref, height, crop=None):
                checked.append(crop[0])
                bad = crop[0] == 0.5
                return {"verdict": "failure" if bad else "ok", "problem": "spaghetti" if bad else "none",
                        "confidence": 0.9, "reason": "", "crop": crop}

        sent = []

        class Notifier:
            def send(self, *a, **k):
                sent.append(a)

        m.crops, m.detector, m.notifier = Planner(), Detector(), Notifier()
        m._check(b"x", {})  # group 1: ok
        m._check(b"x", {})  # group 2: failure
        self.assertEqual((m.group_streaks, sent), ([0, 1], []))
        m._check(b"x", {})  # group 2 again, to confirm
        self.assertEqual(checked, [0, 0.5, 0.5])
        self.assertEqual(len(sent), 1)

    def test_uncertain_group_does_not_starve_the_others(self):
        from platesentry.monitor import Monitor

        m = Monitor.__new__(Monitor)
        m.lock, m.group_streaks, m.next_group, m.recheck_group, m.crop_source = threading.Lock(), [0, 2], 0, None, ""

        class Planner:
            def plan(self, *a):
                return [["a"], ["b"]], "auto"

        m.crops = Planner()
        self.assertEqual([m._pick_crop(b"", None, {})[0] for _ in range(4)], [0, 1, 0, 1])


if __name__ == "__main__":
    unittest.main()
