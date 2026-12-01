"""Print-failure detection with a local vision model served by Ollama.

Free, and camera images never leave your computer.

The model is asked only what it sees on the plate, as yes/no fields; the verdict is derived from those fields in
code. On the failure tests (docs/TRAINING.md, sections 6-8) `gemma3:4b` described loose strands in its own
observation and still answered "ok" when it had to choose the verdict itself, and with the job's preview and
expected height in the prompt it described a cube on an empty plate. A neutral question on a crop of the plate
found strands in 8 of 11 failure frames and in none of 17 good ones.
"""

import base64
import io
import json
import logging
import urllib.request
from typing import Any, Dict, Optional, Sequence

log = logging.getLogger(__name__)

# No job context (preview, object names, expected height): a 4B model copies it into its answer instead of
# reading the frame.
PROMPT = """This is a photo inside a 3D printer, looking across the build plate. Look only at the build plate.
Report what is physically on the plate. Do not assume anything should be there."""

SCHEMA = {
    "type": "object",
    "properties": {
        "description": {"type": "string"},
        "solid_part_on_plate": {"type": "boolean"},
        "loose_tangled_strands": {"type": "boolean"},
    },
    "required": ["description", "solid_part_on_plate", "loose_tangled_strands"],
}

# The model gives no usable confidence (it said 0.95 for nearly everything), so a flagged frame gets a fixed one.
FLAG_CONFIDENCE = 0.9

# analyze(crop=...) not given: use the detector's own crop.
DEFAULT_CROP = object()


def crop_jpeg(jpeg: bytes, box: Optional[Sequence[float]]) -> bytes:
    """Crops a JPEG to `box` = [left, top, right, bottom] as fractions of the frame (None = whole frame)."""
    if not box:
        return jpeg
    from PIL import Image

    left, top, right, bottom = (float(v) for v in box)
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise ValueError("crop must be [left, top, right, bottom] with 0 <= left < right <= 1 and 0 <= top < bottom <= 1")
    im = Image.open(io.BytesIO(jpeg)).convert("RGB")
    w, h = im.size
    out = io.BytesIO()
    im.crop((round(left * w), round(top * h), round(right * w), round(bottom * h))).save(out, "JPEG", quality=92)
    return out.getvalue()


def decide(obs: Dict[str, Any]) -> Dict[str, Any]:
    """Turns the model's observation fields into the verdict the monitor and the evaluation count."""
    description = str(obs.get("description", ""))
    if obs.get("loose_tangled_strands") is True:
        return {"verdict": "failure", "problem": "spaghetti", "confidence": FLAG_CONFIDENCE,
                "reason": "Loose tangled strands on the plate. " + description}
    if obs.get("solid_part_on_plate") is True:
        return {"verdict": "ok", "problem": "none", "confidence": FLAG_CONFIDENCE, "reason": description}
    # The model reported a solid part on an empty plate in every air-printing frame tested, so "no part" is
    # too unreliable to flag; it leaves the failure streak unchanged instead.
    return {"verdict": "uncertain", "problem": "none", "confidence": 0.0,
            "reason": "No solid part seen. " + description}


class OllamaDetector:
    def __init__(self, model: str = "gemma3:4b", url: str = "http://localhost:11434", timeout: float = 120.0,
                 crop: Optional[Sequence[float]] = None):
        self.model = model
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.crop = crop

    def analyze(self, jpeg: bytes, status: Optional[Dict[str, Any]] = None,
                reference: Optional[Dict[str, Any]] = None, height_mm: Optional[float] = None,
                crop: Any = DEFAULT_CROP) -> Dict[str, Any]:
        """`crop` overrides the detector's own crop for this frame (None = whole frame)."""
        # status, reference and height_mm are accepted for the callers' sake but deliberately not shown to the
        # model (see PROMPT).
        box = self.crop if crop is DEFAULT_CROP else crop
        body = {
            "model": self.model,
            "prompt": PROMPT,
            "images": [base64.b64encode(crop_jpeg(jpeg, box)).decode("ascii")],
            "format": SCHEMA,
            "stream": False,
            "options": {"temperature": 0},
        }
        req = urllib.request.Request(self.url + "/api/generate", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            raw = json.loads(resp.read())
        try:
            obs = json.loads(raw.get("response", ""))
        except ValueError:
            log.warning("Model did not return JSON: %r", raw.get("response"))
            return {"verdict": "uncertain", "problem": "other", "confidence": 0.0, "reason": "invalid model output"}
        if not isinstance(obs, dict):
            return {"verdict": "uncertain", "problem": "other", "confidence": 0.0, "reason": "invalid model output"}
        result = decide(obs)
        result["observation"] = str(obs.get("description", ""))
        result["crop"] = list(box) if box else None
        return result
