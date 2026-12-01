"""Extracting reference information from a Bambu Studio / Orca 3MF file.

Used entries:
  Metadata/plate_N.png        slicer preview of the plate (the expected result)
  Metadata/plate_N.gcode      "max_z_height" and "total layer number" from the header; the Z of every layer and
                              where filament is extruded (the parts' footprint, for the automatic crop)
  Metadata/plate_N.json       object names and first-layer bounding boxes
  Metadata/slice_info.config  object names
  Metadata/project_settings.config  printer model

The sliced 3MF the printer runs has no meshes, and plate_N.json's boxes cover only the first layer (an overhang or a
floating island is missing), so the parts' extent comes from the extrusion moves in the gcode.
"""

import json
import logging
import math
import re
import xml.etree.ElementTree as ET
import zipfile
from typing import Any, Dict, Iterator, List, Optional, Tuple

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


# Footprint grid cell in mm. Parts closer than one empty cell are one part.
CELL_MM = 5.0
# Extrusion in these features is not part of a printed object.
SKIP_FEATURES = ("custom", "prime tower", "wipe tower", "purge")
_NUM = re.compile(r"([XYZEIJ])(-?\d*\.?\d+)")


def _segment_points(x0: float, y0: float, x1: float, y1: float, step: float) -> Iterator[Tuple[float, float]]:
    n = max(1, int(math.hypot(x1 - x0, y1 - y0) / step))
    for i in range(n + 1):
        yield x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n


def _arc_points(x0: float, y0: float, x1: float, y1: float, i: float, j: float, clockwise: bool,
                step: float) -> Iterator[Tuple[float, float]]:
    cx, cy = x0 + i, y0 + j
    r = math.hypot(i, j)
    a0, a1 = math.atan2(y0 - cy, x0 - cx), math.atan2(y1 - cy, x1 - cx)
    if clockwise:
        while a1 >= a0:
            a1 -= 2 * math.pi
    else:
        while a1 <= a0:
            a1 += 2 * math.pi
    n = max(1, int(abs(a1 - a0) * r / step))
    for k in range(n + 1):
        a = a0 + (a1 - a0) * k / n
        yield cx + r * math.cos(a), cy + r * math.sin(a)


def scan_gcode(lines: Iterator[str], cell: float = CELL_MM) -> Dict[str, Any]:
    """Reads the Z of every layer and the cells where filament is extruded.

    Returns {"layer_z": [z of layer 1, ...], "cells": {(i, j): [first z, last z]}}; cell (i, j) covers
    x in [i*cell, (i+1)*cell). Only moves after the first layer change count (the purge line comes before it),
    and only in object features (no start/end G-code, prime tower or flushing).
    """
    layer_z: List[float] = []
    cells: Dict[Tuple[int, int], List[float]] = {}
    x = y = 0.0
    z = 0.0
    relative_e = False
    in_layers = False
    skip = True
    step = cell / 2
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if line[0] == ";":
            low = line.lower()
            if low.startswith("; z_height:"):
                try:
                    z = float(low.split(":", 1)[1])
                except ValueError:
                    continue
                layer_z.append(z)
                in_layers = True
            elif low.startswith("; feature:"):
                feature = low.split(":", 1)[1].strip()
                skip = any(feature.startswith(f) for f in SKIP_FEATURES)
            elif low.startswith("; executable_block_end"):
                break
            continue
        code = line.split(";", 1)[0].split()
        if not code:
            continue
        cmd = code[0].upper()
        if cmd == "M83":
            relative_e = True
            continue
        if cmd == "M82":
            relative_e = False
            continue
        if cmd not in ("G0", "G1", "G2", "G3"):
            continue
        vals = {k: float(v) for k, v in _NUM.findall(" ".join(code[1:]).upper())}
        nx, ny = vals.get("X", x), vals.get("Y", y)
        extruding = cmd != "G0" and relative_e and vals.get("E", 0.0) > 0 and ("X" in vals or "Y" in vals)
        if extruding and in_layers and not skip:
            if cmd == "G1":
                pts = _segment_points(x, y, nx, ny, step)
            else:
                pts = _arc_points(x, y, nx, ny, vals.get("I", 0.0), vals.get("J", 0.0), cmd == "G2", step)
            for px, py in pts:
                key = (int(math.floor(px / cell)), int(math.floor(py / cell)))
                c = cells.get(key)
                if c is None:
                    cells[key] = [z, z]
                elif z > c[1]:
                    c[1] = z
        x, y = nx, ny
    return {"layer_z": layer_z, "cells": cells}


def find_parts(cells: Dict[Tuple[int, int], List[float]], cell: float = CELL_MM,
               objects: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    """Groups extruded cells into parts: cells less than one empty cell apart belong together.

    Each part: {"bbox": [xmin, ymin, xmax, ymax] mm, "z_min", "z_max", "names"}.
    """
    seen = set()
    parts = []
    for start in sorted(cells):
        if start in seen:
            continue
        seen.add(start)
        stack, members = [start], []
        while stack:
            cur = stack.pop()
            members.append(cur)
            for di in range(-2, 3):
                for dj in range(-2, 3):
                    nb = (cur[0] + di, cur[1] + dj)
                    if nb in cells and nb not in seen:
                        seen.add(nb)
                        stack.append(nb)
        bbox = [min(i for i, _ in members) * cell, min(j for _, j in members) * cell,
                (max(i for i, _ in members) + 1) * cell, (max(j for _, j in members) + 1) * cell]
        part = {"bbox": bbox, "z_min": min(cells[m][0] for m in members),
                "z_max": max(cells[m][1] for m in members), "names": []}
        for obj in objects or []:
            b = obj.get("bbox") or []
            if len(b) == 4 and b[0] < bbox[2] and b[2] > bbox[0] and b[1] < bbox[3] and b[3] > bbox[1]:
                part["names"].append(obj.get("name") or "")
        parts.append(part)
    return parts


def _plate_objects(zf: zipfile.ZipFile, plate: int) -> List[Dict[str, Any]]:
    name = "Metadata/plate_%d.json" % plate
    if name not in zf.namelist():
        return []
    try:
        data = json.loads(zf.read(name))
    except ValueError:
        return []
    out = []
    for o in data.get("bbox_objects") or []:
        b = o.get("bbox")
        if isinstance(b, list) and len(b) == 4:
            out.append({"name": o.get("name") or "", "bbox": [float(v) for v in b],
                        "layer_height": o.get("layer_height")})
    return out


def _printer_model(zf: zipfile.ZipFile) -> Optional[str]:
    name = "Metadata/project_settings.config"
    if name not in zf.namelist():
        return None
    try:
        return json.loads(zf.read(name)).get("printer_model") or None
    except ValueError:
        return None


def read_geometry(zf: zipfile.ZipFile, plate: int) -> Dict[str, Any]:
    """Where the parts are: {"parts", "layer_z", "plate_objects", "printer_model"}.

    "parts" come from the gcode's extrusion (whole print, all heights). Without gcode they are the first-layer
    boxes from plate_N.json, marked "first_layer_only" so the crop can pad them more.
    """
    objects = _plate_objects(zf, plate)
    out: Dict[str, Any] = {"parts": [], "layer_z": [], "plate_objects": objects, "printer_model": _printer_model(zf)}
    gcode = "Metadata/plate_%d.gcode" % plate
    if gcode in zf.namelist():
        with zf.open(gcode) as f:
            scan = scan_gcode(raw.decode("utf-8", "replace") for raw in f)
        out["layer_z"] = scan["layer_z"]
        out["parts"] = find_parts(scan["cells"], objects=objects)
    if not out["parts"] and objects:
        out["parts"] = [{"bbox": o["bbox"], "z_min": 0.0, "z_max": None, "names": [o["name"]],
                         "first_layer_only": True} for o in objects]
    return out


def layer_height_mm(info: Optional[Dict[str, Any]], layer: Optional[int], total_layers: Optional[int] = None,
                    percent: Optional[int] = None) -> Optional[float]:
    """Z of the nozzle at `layer` (1-based): exact from the gcode when known, else estimated from progress."""
    zs = ((info or {}).get("geometry") or {}).get("layer_z") or []
    if layer and zs:
        return zs[min(max(layer, 1), len(zs)) - 1]
    return expected_height(info, layer, total_layers, percent)


def read_project(path: str, gcode_file: str = "") -> Dict[str, Any]:
    """Returns {path, plate, thumbnail (PNG bytes), max_z_mm, total_layers, objects, geometry}."""
    info: Dict[str, Any] = {"path": path, "plate": None, "thumbnail": None, "max_z_mm": None,
                            "total_layers": None, "objects": [], "geometry": None}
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

        try:
            info["geometry"] = read_geometry(zf, plate)
        except (OSError, ValueError, zipfile.BadZipFile) as exc:
            log.warning("Could not read the parts' positions: %s", exc)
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
