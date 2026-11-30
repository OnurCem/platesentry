"""Extracting reference information from a Bambu Studio / Orca 3MF file.

Used entries:
  Metadata/plate_N.png        slicer preview of the plate (the expected result)
  Metadata/plate_N.gcode      "max_z_height" and "total layer number" from the header
  Metadata/slice_info.config  object names
"""

import logging
import re
import xml.etree.ElementTree as ET
import zipfile
from typing import Any, Dict, List, Optional

log = logging.getLogger(__name__)

PLATE_RE = re.compile(r"plate_(\d+)")


def pick_plate(names: List[str], gcode_file: str = "") -> int:
    m = PLATE_RE.search(gcode_file or "")
    if m:
        return int(m.group(1))
    plates = sorted({int(m.group(1)) for n in names
                     for m in [re.match(r"Metadata/plate_(\d+)\.gcode$", n)] if m})
    return plates[0] if plates else 1


def _gcode_header(zf: zipfile.ZipFile, name: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    with zf.open(name) as f:
        for i, raw in enumerate(f):
            if i > 400:
                break
            line = raw.decode("utf-8", "replace").strip().lower()
            m = re.match(r";\s*max_z_height:\s*([\d.]+)", line)
            if m:
                out["max_z_mm"] = float(m.group(1))
            m = re.match(r";\s*total layer number:\s*(\d+)", line)
            if m:
                out["total_layers"] = int(m.group(1))
    return out


def read_project(path: str, gcode_file: str = "") -> Dict[str, Any]:
    """Returns {path, plate, thumbnail (PNG bytes), max_z_mm, total_layers, objects}."""
    info: Dict[str, Any] = {"path": path, "plate": None, "thumbnail": None, "max_z_mm": None,
                            "total_layers": None, "objects": []}
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        plate = pick_plate(names, gcode_file)
        info["plate"] = plate

        for thumb in ("Metadata/plate_%d.png" % plate, "Metadata/top_%d.png" % plate):
            if thumb in names:
                info["thumbnail"] = zf.read(thumb)
                break

        gcode = "Metadata/plate_%d.gcode" % plate
        if gcode in names:
            info.update(_gcode_header(zf, gcode))

        if "Metadata/slice_info.config" in names:
            try:
                root = ET.fromstring(zf.read("Metadata/slice_info.config"))
                for p in root.iter("plate"):
                    idx = next((m.get("value") for m in p.iter("metadata") if m.get("key") == "index"), None)
                    if idx is not None and int(idx) != plate:
                        continue
                    info["objects"] = [o.get("name") for o in p.iter("object") if o.get("name")]
            except (ET.ParseError, ValueError) as exc:
                log.debug("Could not read slice_info.config: %s", exc)
    return info


def progress_ratio(layer: Optional[int], total_layers: Optional[int], percent: Optional[int]) -> Optional[float]:
    """Print progress as 0..1, from the layer number or, if missing, the percentage."""
    if layer and total_layers:
        return min(layer / float(total_layers), 1.0)
    if percent:
        return min(percent / 100.0, 1.0)  # time based, so only a rough estimate
    return None


def expected_height(info: Optional[Dict[str, Any]], layer: Optional[int], total_layers: Optional[int],
                    percent: Optional[int] = None) -> Optional[float]:
    """Approximate current height of the parts in mm."""
    if not info or not info.get("max_z_mm"):
        return None
    ratio = progress_ratio(layer, total_layers or info.get("total_layers"), percent)
    if ratio is None:
        return None
    return round(info["max_z_mm"] * ratio, 1)
