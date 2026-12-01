"""Print-failure detection with a local vision model served by Ollama.

Free, and camera images never leave your computer.
"""

import base64
import json
import logging
import urllib.request
from typing import Any, Dict, Optional

log = logging.getLogger(__name__)

PROMPT = """You are inspecting a frame from the built-in camera of a Bambu Lab FDM 3D printer.
The camera has a wide-angle lens and usually looks across the build plate at a shallow angle; the toolhead is
often visible. Because of this, very thin or dark parts on a dark plate, parts far from the camera, and parts
hidden behind or under the toolhead can be hard or impossible to see.
{images}
{context}
Decide whether the print is going wrong. Real failures:
- spaghetti: tangled loose strands of filament instead of a solid part
- detached: a part has come loose, shifted or fallen over on the plate
- blob: a large lump of filament stuck around the nozzle / hotend
- air_printing: there is NO printed part at all on the plate (only bare plate, or only loose strands where
  the part should stand), although the preview shows one and printing is well under way. A solid part
  that is visible on the plate is never air printing, whatever its height.
Normal and NOT failures: small first layers, supports, brims, purge lines, a thin wiped strand, glare, motion
blur, a dark image, a part that is shorter than the finished preview because it is still printing, a low part
you cannot make out at this angle.
Answer "ok" when you can see the part(s) on the plate and none of the failures above; blur, glare,
a dark image or a toolhead partly in the way are not reasons to doubt a part you can see.
Answer "uncertain" only when you cannot see the part(s) well enough to tell at all.
Only report "failure" when it is clearly visible.
First write in "observation" what you actually see on the plate in the live frame, then decide.
Respond with JSON only."""

IMAGES_SINGLE = "You get one image: the live camera frame."
IMAGES_WITH_REF = ("You get two images. Image 1 is the slicer's preview of the FINISHED print, rendered from a "
                   "different angle (not a camera photo); use it only to know what shape, size, number and "
                   "placement of parts to expect, including supports. Image 2 is the live camera frame to judge.")

SCHEMA = {
    "type": "object",
    "properties": {
        # Describing the frame before the verdict keeps the model from deciding on the text context alone.
        "observation": {"type": "string"},
        "verdict": {"type": "string", "enum": ["ok", "failure", "uncertain"]},
        "problem": {"type": "string", "enum": ["none", "spaghetti", "detached", "blob", "air_printing", "other"]},
        "confidence": {"type": "number"},
        "reason": {"type": "string"},
    },
    "required": ["observation", "verdict", "problem", "confidence", "reason"],
}


def build_context(status: Optional[Dict[str, Any]], reference: Optional[Dict[str, Any]],
                  height_mm: Optional[float]) -> str:
    parts = []
    if status and status.get("layer"):
        parts.append("Print progress: layer %s of %s, %s%% done." % (
            status.get("layer"), status.get("total_layers"), status.get("percent")))
    elif status and status.get("percent") is not None:
        parts.append("Print progress: %s%% done." % status.get("percent"))
    if reference:
        if reference.get("objects"):
            parts.append("Objects on this plate: %s." % ", ".join(reference["objects"][:10]))
        if reference.get("max_z_mm"):
            parts.append("Finished height: %.1f mm." % reference["max_z_mm"])
    if height_mm is not None:
        parts.append("So the parts should currently be about %.1f mm tall." % height_mm)
    return " ".join(parts)


class OllamaDetector:
    def __init__(self, model: str = "gemma3:4b", url: str = "http://localhost:11434", timeout: float = 120.0):
        self.model = model
        self.url = url.rstrip("/")
        self.timeout = timeout

    def analyze(self, jpeg: bytes, status: Optional[Dict[str, Any]] = None,
                reference: Optional[Dict[str, Any]] = None, height_mm: Optional[float] = None) -> Dict[str, Any]:
        images = [base64.b64encode(jpeg).decode("ascii")]
        ref_img = reference.get("thumbnail") if reference else None
        if ref_img:
            images.insert(0, base64.b64encode(ref_img).decode("ascii"))
        body = {
            "model": self.model,
            "prompt": PROMPT.format(images=IMAGES_WITH_REF if ref_img else IMAGES_SINGLE,
                                    context=build_context(status, reference, height_mm)),
            "images": images,
            "format": SCHEMA,
            "stream": False,
            "options": {"temperature": 0},
        }
        req = urllib.request.Request(self.url + "/api/generate", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            raw = json.loads(resp.read())
        try:
            result = json.loads(raw.get("response", ""))
        except ValueError:
            log.warning("Model did not return JSON: %r", raw.get("response"))
            return {"verdict": "uncertain", "problem": "other", "confidence": 0.0, "reason": "invalid model output"}
        result.setdefault("confidence", 0.0)
        return result
