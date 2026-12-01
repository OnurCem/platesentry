"""Drawing the camera model's view on recorded frames, to check a calibration and the automatic crop.

  platesentry --overlay data/dataset                      every frame in labels.csv
  platesentry --overlay data/captures/x --reference job.3mf   a capture folder (index.csv) of one job

Each frame gets the plate's outline at the current bed height (blue), the nozzle plane (thin blue), every part's
padded box (yellow) and the crops that would be sent to the model (green). A contact sheet of all frames is
written next to them.
"""

import csv
import os
from typing import Any, Dict, List, Optional, Tuple

from .autocrop import DEFAULTS, _project_box, crops_for, part_boxes
from .camera_model import CameraModel
from .project import layer_height_mm, read_project

PLATE_MM = 256.0


def _polyline(cam: CameraModel, pts: List[Tuple[float, float, float]], z_now: float, sx: float, sy: float):
    out = []
    for x, y, h in pts:
        uv = cam.project_bed(x, y, h, z_now)
        if uv:
            out.append((uv[0] * sx, uv[1] * sy))
    return out


def _edge(a, b, n=24):
    return [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(n + 1)]


def draw(jpeg_path: str, out_path: str, cam: CameraModel, geometry: Optional[Dict[str, Any]],
         z_now: Optional[float], cfg: Optional[Dict[str, Any]] = None, label: str = "") -> List[List[float]]:
    from PIL import Image, ImageDraw

    im = Image.open(jpeg_path).convert("RGB")
    w, h = im.size
    sx, sy = w / cam.width, h / cam.height
    d = ImageDraw.Draw(im)
    z = z_now or 0.0
    corners = [(0, 0), (PLATE_MM, 0), (PLATE_MM, PLATE_MM), (0, PLATE_MM), (0, 0)]
    for hgt, width in ((0.0, 3), (z, 1)):
        for a, b in zip(corners, corners[1:]):
            line = _polyline(cam, [(x, y, hgt) for x, y in _edge(a, b)], z, sx, sy)
            if len(line) > 1:
                d.line(line, fill=(60, 140, 255), width=width)
    crops: List[List[float]] = []
    if geometry:
        c = dict(DEFAULTS, **(cfg or {}))
        for p in part_boxes(geometry, cam, z_now, c):
            l, t, r, b = p["box"]
            d.rectangle([l * sx, t * sy, r * sx, b * sy], outline=(255, 220, 0), width=2)
        for part in geometry.get("parts") or []:  # the unpadded footprint at the plate and at the part's top
            top = min(float(part.get("z_max") or z), z)
            for hgt in (0.0, top):
                x0, y0, x1, y1 = part["bbox"]
                ring = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
                for a, b in zip(ring, ring[1:]):
                    line = _polyline(cam, [(x, y, hgt) for x, y in _edge(a, b, 8)], z, sx, sy)
                    if len(line) > 1:
                        d.line(line, fill=(255, 120, 0), width=1)
        crops = crops_for(geometry, cam, z_now, (w, h), cfg)
        for box in crops:
            d.rectangle([box[0] * w, box[1] * h, box[2] * w, box[3] * h], outline=(0, 255, 90), width=3)
    d.text((8, 8), label, fill=(255, 255, 255))
    im.save(out_path, quality=88)
    return crops


def contact_sheet(paths: List[str], out_path: str, cols: int = 4, thumb_w: int = 480) -> None:
    from PIL import Image

    if not paths:
        return
    thumbs = []
    for p in paths:
        im = Image.open(p)
        thumbs.append(im.resize((thumb_w, round(im.size[1] * thumb_w / im.size[0]))))
    th = max(t.size[1] for t in thumbs)
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb_w, rows * th))
    for i, t in enumerate(thumbs):
        sheet.paste(t, ((i % cols) * thumb_w, (i // cols) * th))
    sheet.save(out_path, quality=85)


def _rows(root: str) -> List[Dict[str, str]]:
    for name in ("labels.csv", "index.csv"):
        path = os.path.join(root, name)
        if os.path.isfile(path):
            with open(path, newline="", encoding="utf-8") as f:
                return list(csv.DictReader(f))
    raise FileNotFoundError("no labels.csv or index.csv in %s" % root)


def overlay_folder(root: str, cam: CameraModel, out_dir: str, reference: Optional[str] = None,
                   cfg: Optional[Dict[str, Any]] = None, every: int = 1) -> str:
    os.makedirs(out_dir, exist_ok=True)
    refs: Dict[str, Optional[Dict[str, Any]]] = {}
    written = []
    for i, row in enumerate(_rows(root)):
        if i % every or (row.get("label") or "").strip().lower() == "skip":
            continue
        ref_path = reference or (os.path.join(root, row["reference"]) if row.get("reference") else None)
        if ref_path not in refs:
            refs[ref_path] = read_project(ref_path) if ref_path and os.path.isfile(ref_path) else None
        info = refs[ref_path]
        layer = int(row["layer"]) if (row.get("layer") or "").strip().isdigit() else None
        total = int(row["total_layers"]) if (row.get("total_layers") or "").strip().isdigit() else None
        z_now = layer_height_mm(info, layer, total)
        frame = row["file"] if os.path.isabs(row["file"]) else os.path.join(root, row["file"])
        if not os.path.isfile(frame):
            continue
        out = os.path.join(out_dir, os.path.basename(frame))
        label = "%s  layer %s  Z %s  %s" % (row.get("job", ""), layer, z_now, row.get("label", ""))
        draw(frame, out, cam, (info or {}).get("geometry"), z_now, cfg, label)
        written.append(out)
    sheet = os.path.join(out_dir, "contact_sheet.jpg")
    contact_sheet(written, sheet)
    return sheet
