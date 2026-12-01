"""Recording analyzed frames as an evaluation dataset.

With "record_frames": true, every analyzed frame is saved together with the
print context and the model's prediction:

  <data_dir>/dataset/
    labels.csv          one row per frame; fill in the "label" column
    frames/*.jpg        camera frames
    references/*.3mf    the job's 3MF (copied once per job)

Labels: "ok", "failure" or "skip" (unusable frame). "problem" is optional
(spaghetti, detached, blob, air_printing, other). Rows with an empty label are
ignored by the evaluation.
"""

import csv
import os
import shutil
import threading
import time
from typing import Any, Dict, List, Optional

COLUMNS = [
    "file", "label", "problem", "job", "layer", "total_layers", "percent", "reference",
    "predicted_verdict", "predicted_problem", "confidence", "model", "latency_s", "reason", "crop",
]


class FrameRecorder:
    def __init__(self, root: str):
        self.root = root
        self.frames_dir = os.path.join(root, "frames")
        self.refs_dir = os.path.join(root, "references")
        self.csv_path = os.path.join(root, "labels.csv")
        self._lock = threading.Lock()
        os.makedirs(self.frames_dir, exist_ok=True)
        os.makedirs(self.refs_dir, exist_ok=True)

    def _reference(self, job: str, source: Optional[str]) -> str:
        if not source or not os.path.isfile(source):
            return ""
        name = os.path.basename(source)
        dest = os.path.join(self.refs_dir, name)
        if not os.path.exists(dest):
            shutil.copyfile(source, dest)
        return "references/" + name

    def record(self, frame: bytes, status: Dict[str, Any], reference_path: Optional[str],
               result: Dict[str, Any], model: str, latency_s: float,
               captured_at: Optional[float] = None) -> str:
        # Name the frame after the moment the camera took it, not after the model answered
        # (25-40 s later), so frames can be matched to the printer's timeline.
        ts = time.time() if captured_at is None else captured_at
        name = time.strftime("%Y%m%d-%H%M%S", time.localtime(ts)) + "-%03d.jpg" % (int(ts * 1000) % 1000)
        with open(os.path.join(self.frames_dir, name), "wb") as f:
            f.write(frame)
        row = {
            "file": "frames/" + name, "label": "", "problem": "",
            "job": status.get("job") or "", "layer": status.get("layer") or "",
            "total_layers": status.get("total_layers") or "", "percent": status.get("percent") or "",
            "reference": self._reference(status.get("job") or "", reference_path),
            "predicted_verdict": result.get("verdict", ""), "predicted_problem": result.get("problem", ""),
            "confidence": result.get("confidence", ""), "model": model, "latency_s": round(latency_s, 2),
            "reason": result.get("reason", ""),
            "crop": " ".join("%.4f" % v for v in result["crop"]) if result.get("crop") else "",
        }
        with self._lock:
            new = not os.path.exists(self.csv_path)
            columns = COLUMNS
            if not new:
                # A labels.csv from an older version keeps its columns (a new column is left out, not misaligned).
                with open(self.csv_path, newline="", encoding="utf-8") as f:
                    columns = next(csv.reader(f), None) or COLUMNS
            with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
                if new:
                    writer.writeheader()
                writer.writerow(row)
        return name


def load_labeled(root: str) -> List[Dict[str, str]]:
    """Rows of <root>/labels.csv that are labeled "ok" or "failure"."""
    with open(os.path.join(root, "labels.csv"), newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if (r.get("label") or "").strip().lower() in ("ok", "failure")]
