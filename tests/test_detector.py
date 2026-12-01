import io
import json
import re
import unittest
from unittest import mock

from PIL import Image

from platesentry.detector import FLAG_CONFIDENCE, PROMPT, SCHEMA, OllamaDetector, crop_jpeg, decide


def jpeg(w=200, h=100):
    out = io.BytesIO()
    Image.new("RGB", (w, h), (40, 40, 40)).save(out, "JPEG")
    return out.getvalue()


class DecideTest(unittest.TestCase):
    def test_strands_are_a_failure(self):
        res = decide({"description": "a cube and a tangle", "solid_part_on_plate": True, "loose_tangled_strands": True})
        self.assertEqual((res["verdict"], res["problem"], res["confidence"]), ("failure", "spaghetti", FLAG_CONFIDENCE))
        self.assertIn("a cube and a tangle", res["reason"])

    def test_part_without_strands_is_ok(self):
        res = decide({"description": "a cube", "solid_part_on_plate": True, "loose_tangled_strands": False})
        self.assertEqual(res["verdict"], "ok")

    def test_no_part_is_uncertain_not_a_failure(self):
        # gemma3:4b claimed a part on every empty-plate frame tested, so "no part" is not trusted as air printing.
        res = decide({"description": "empty", "solid_part_on_plate": False, "loose_tangled_strands": False})
        self.assertEqual(res["verdict"], "uncertain")

    def test_missing_fields_are_uncertain(self):
        self.assertEqual(decide({})["verdict"], "uncertain")
        self.assertEqual(decide({"loose_tangled_strands": "yes"})["verdict"], "uncertain")


class PromptTest(unittest.TestCase):
    def test_no_job_context_or_numbers_to_copy(self):
        # With the 3MF preview and the expected height in the prompt, gemma3:4b described a cube on an empty plate.
        self.assertIsNone(re.search(r"\d+(\.\d+)? ?(mm|%)|layer", PROMPT))
        self.assertNotIn("{", PROMPT)

    def test_description_comes_before_the_decision_fields(self):
        self.assertEqual(list(SCHEMA["properties"])[0], "description")
        self.assertEqual(SCHEMA["required"][0], "description")


class CropTest(unittest.TestCase):
    def test_no_box_returns_the_frame(self):
        frame = jpeg()
        self.assertIs(crop_jpeg(frame, None), frame)

    def test_box_is_in_fractions_of_the_frame(self):
        out = Image.open(io.BytesIO(crop_jpeg(jpeg(200, 100), [0.25, 0.1, 0.75, 0.9])))
        self.assertEqual(out.size, (100, 80))

    def test_invalid_box(self):
        for box in ([0.5, 0, 0.4, 1], [0, 0, 1.2, 1], [-0.1, 0, 1, 1]):
            with self.assertRaises(ValueError):
                crop_jpeg(jpeg(), box)


class AnalyzeTest(unittest.TestCase):
    def run_analyze(self, response, crop=None, **kw):
        sent = {}

        class Resp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def fake_urlopen(req, timeout):
            sent.update(json.loads(req.data))
            return Resp(json.dumps({"response": response}).encode())

        with mock.patch("urllib.request.urlopen", fake_urlopen):
            res = OllamaDetector(crop=crop).analyze(jpeg(), **kw)
        return res, sent

    def test_sends_one_cropped_image_and_no_context(self):
        obs = {"description": "loose filament", "solid_part_on_plate": True, "loose_tangled_strands": True}
        res, sent = self.run_analyze(json.dumps(obs), crop=[0, 0, 0.5, 0.5],
                                     status={"layer": 50, "total_layers": 75}, reference={"thumbnail": b"png"},
                                     height_mm=10.0)
        self.assertEqual(sent["prompt"], PROMPT)
        self.assertEqual(len(sent["images"]), 1)
        import base64
        self.assertEqual(Image.open(io.BytesIO(base64.b64decode(sent["images"][0]))).size, (100, 50))
        self.assertEqual((res["verdict"], res["observation"]), ("failure", "loose filament"))

    def test_crop_per_call_overrides_the_detector_crop(self):
        obs = {"description": "a cube", "solid_part_on_plate": True, "loose_tangled_strands": False}
        import base64
        sent = {}

        class Resp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def fake_urlopen(req, timeout):
            sent.update(json.loads(req.data))
            return Resp(json.dumps({"response": json.dumps(obs)}).encode())

        det = OllamaDetector(crop=[0, 0, 0.5, 0.5])
        with mock.patch("urllib.request.urlopen", fake_urlopen):
            res = det.analyze(jpeg(), crop=[0.5, 0, 1, 1])
            self.assertEqual(Image.open(io.BytesIO(base64.b64decode(sent["images"][0]))).size, (100, 100))
            self.assertEqual(res["crop"], [0.5, 0, 1, 1])
            res = det.analyze(jpeg(), crop=None)  # whole frame
            self.assertEqual(Image.open(io.BytesIO(base64.b64decode(sent["images"][0]))).size, (200, 100))
            self.assertIsNone(res["crop"])
            det.analyze(jpeg())  # the detector's own crop
            self.assertEqual(Image.open(io.BytesIO(base64.b64decode(sent["images"][0]))).size, (100, 50))

    def test_invalid_output_is_uncertain(self):
        self.assertEqual(self.run_analyze("not json")[0]["verdict"], "uncertain")
        self.assertEqual(self.run_analyze("[1, 2]")[0]["verdict"], "uncertain")


if __name__ == "__main__":
    unittest.main()
