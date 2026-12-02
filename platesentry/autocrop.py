"""Choosing the part of the frame to send to the model from where the job's parts are.

Each part (from the job's gcode, see project.read_geometry) becomes a padded 3D box: its footprint plus a margin
for strands and brim, from the plate (where strands collect) up to its printed height plus a little (strands curl
up to the nozzle). The box is projected into the frame with the calibrated camera (camera_model), as the bed is
at the current layer. Parts close together share one crop; parts far apart get a crop each, and the monitor checks
one crop per call, in turn (a call takes ~15 s with gemma3:4b on an 8 GB M1).
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

from .camera_model import CameraModel

Box = Tuple[float, float, float, float]  # left, top, right, bottom in pixels

DEFAULTS = {
    "pad_mm": 12.0,             # around the footprint: strands, brim, blobs
    "pad_first_layer_mm": 25.0,  # when only the first-layer box is known (no gcode): overhangs are unknown
    "pad_top_mm": 8.0,          # above the printed height: strands curl up to the nozzle
    "margin": 0.03,             # extra margin around the projected box, as a fraction of the frame width
    "min_size": 360,            # smallest crop side in pixels, so a small part keeps some context
    "merge_max_width": 0.6,     # parts share a crop while it is at most this fraction of the frame width ...
    "merge_min_fill": 0.3,      # ... and the parts' own boxes fill at least this fraction of it
    "max_groups": 3,            # more groups than this: one crop around all parts
    "cover_pad_mm": 3.0,        # "when_needed": the manual crop is kept while it holds every part plus this margin
                                # (3 mm is about the calibration's 8 px error near the plate centre)
}

MODES = ("off", "when_needed", "always")


def crop_mode(value: Any) -> str:
    """The `auto_crop` setting as "off", "when_needed" or "always" (true/false are accepted too)."""
    if value is True:
        return "always"
    if value is False or value is None:
        return "off"
    value = str(value).strip().lower()
    if value not in MODES:
        raise ValueError("auto_crop must be one of %s, true or false" % ", ".join(MODES))
    return value


def covers(crop: Sequence[float], boxes: List[Box], width: int, height: int) -> bool:
    """True if the crop (fractions of the frame) holds every box (pixels), each clipped to the frame first."""
    l, t, r, b = crop[0] * width, crop[1] * height, crop[2] * width, crop[3] * height
    for bl, bt, br, bb in boxes:
        bl, bt, br, bb = max(bl, 0), max(bt, 0), min(br, width), min(bb, height)
        if br <= bl or bb <= bt:
            continue  # outside the frame: no crop can show it
        if bl < l - 1 or bt < t - 1 or br > r + 1 or bb > b + 1:
            return False
    return True


def _project_box(cam: CameraModel, bbox: Sequence[float], z_lo: float, z_hi: float, z_now: float,
                 samples: int = 6) -> Optional[Box]:
    """Pixel bounding box of a 3D box (bed mm, heights on the part), sampled along its edges."""
    x0, y0, x1, y1 = bbox
    pts = []
    for h in (z_lo, z_hi):
        for i in range(samples + 1):
            t = i / samples
            for x, y in ((x0 + (x1 - x0) * t, y0), (x0 + (x1 - x0) * t, y1),
                         (x0, y0 + (y1 - y0) * t), (x1, y0 + (y1 - y0) * t)):
                pts.append((x, y, h))
    for x, y in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
        for i in range(1, samples):
            pts.append((x, y, z_lo + (z_hi - z_lo) * i / samples))
    uv = [cam.project_bed(x, y, h, z_now) for x, y, h in pts]
    uv = [p for p in uv if p is not None]
    if len(uv) < len(pts) // 2:
        return None
    return min(u for u, _ in uv), min(v for _, v in uv), max(u for u, _ in uv), max(v for _, v in uv)


def part_boxes(geometry: Dict[str, Any], cam: CameraModel, z_now: Optional[float],
               cfg: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Projected boxes of the parts printed so far: [{"box": (l, t, r, b) px, "names": [...]}]."""
    c = dict(DEFAULTS, **(cfg or {}))
    out = []
    for part in geometry.get("parts") or []:
        z_min = float(part.get("z_min") or 0.0)
        z_max = part.get("z_max")
        if z_now is not None and z_min > z_now + 2.0:
            continue  # not printed yet
        # Without a known layer, assume the bed is as low as it will get for this part.
        now = z_now if z_now is not None else float(z_max or 0.0)
        top = min(float(z_max), now) if z_max is not None else now
        pad = c["pad_first_layer_mm"] if part.get("first_layer_only") else c["pad_mm"]
        x0, y0, x1, y1 = part["bbox"]
        box = _project_box(cam, (x0 - pad, y0 - pad, x1 + pad, y1 + pad), 0.0, top + c["pad_top_mm"], now)
        if box:
            out.append({"box": box, "names": list(part.get("names") or [])})
    return out


def _union(a: Box, b: Box) -> Box:
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


def _area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def group_boxes(boxes: List[Box], width: int, cfg: Dict[str, Any]) -> List[List[Box]]:
    """Greedily merges the closest boxes while the merged crop stays narrow and well filled."""
    groups = [[b] for b in boxes]
    while len(groups) > 1:
        best = None
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                u = groups[i][0]
                for b in groups[i][1:] + groups[j]:
                    u = _union(u, b)
                fill = sum(_area(b) for b in groups[i] + groups[j]) / max(_area(u), 1.0)
                if (u[2] - u[0]) <= cfg["merge_max_width"] * width and fill >= cfg["merge_min_fill"]:
                    if best is None or _area(u) < best[0]:
                        best = (_area(u), i, j)
        if best is None:
            break
        _, i, j = best
        groups[i] = groups[i] + groups.pop(j)
    if len(groups) > cfg["max_groups"]:
        groups = [[b for g in groups for b in g]]
    return groups


def _finish(box: Box, width: int, height: int, cfg: Dict[str, Any]) -> Optional[List[float]]:
    """Margin, minimum size, towards square where there is room below, clipped; as fractions of the frame.

    Extra height is added below the box only: above the parts' padded top there is only the toolhead, and on the
    100 mm test print a crop that reached up into it gave 18 false flags instead of 5.
    """
    m = cfg["margin"] * width
    l, t, r, b = box[0] - m, box[1] - m, box[2] + m, box[3] + m
    side = max(cfg["min_size"], r - l, b - t)
    # Width: grow both ways, centred, then shift back inside the frame.
    want = min(max(r - l, side), width)
    grow = (want - (r - l)) / 2
    l, r = l - grow, r + grow
    if l < 0:
        l, r = 0, r - l
    if r > width:
        l, r = max(l - (r - width), 0), width
    # Height: grow downwards only (onto the plate, where strands fall), up to the bottom of the frame.
    b = min(max(b, t + side), height)
    t = max(t, 0)
    if r - l < 16 or b - t < 16:
        return None
    return [round(l / width, 4), round(t / height, 4), round(r / width, 4), round(b / height, 4)]


def crops_for(geometry: Optional[Dict[str, Any]], cam: Optional[CameraModel], z_now: Optional[float],
              size: Optional[Tuple[int, int]] = None, cfg: Optional[Dict[str, Any]] = None) -> List[List[float]]:
    """Crops as [left, top, right, bottom] fractions of the frame, one per group of parts; [] if unknown."""
    if not geometry or cam is None:
        return []
    c = dict(DEFAULTS, **(cfg or {}))
    width, height = size or (cam.width, cam.height)
    sx, sy = width / cam.width, height / cam.height
    boxes = []
    for p in part_boxes(geometry, cam, z_now, c):
        l, t, r, b = p["box"]
        l, t, r, b = max(l * sx, 0), max(t * sy, 0), min(r * sx, width), min(b * sy, height)
        if r - l > 1 and b - t > 1:
            boxes.append((l, t, r, b))
    crops = []
    for g in group_boxes(boxes, width, c):
        u = g[0]
        for b in g[1:]:
            u = _union(u, b)
        box = _finish(u, width, height, c)
        if box:
            crops.append(box)
    return crops


def _jpeg_size(jpeg: bytes) -> Optional[Tuple[int, int]]:
    import io

    from PIL import Image

    try:
        return Image.open(io.BytesIO(jpeg)).size
    except Exception:  # not an image we can read; the detector reports that
        return None


class CropPlanner:
    """Chooses the crops for a frame from the `auto_crop` mode:

    - "when_needed" (default): the manual `crop` while it holds every part printed so far, else the automatic crop.
      The manual crop's false flags on the recorded prints were lower (docs/DESIGN.md, "Third results"), and the
      automatic one is only needed for parts it cannot see (near the plate's edges, far apart). Without a manual
      crop, the automatic one.
    - "always": the automatic crop.
    - "off": the manual crop.

    When the automatic crop is not possible (no 3MF geometry, no camera calibration), the manual crop is used, and
    without one the whole frame. `plan()` returns (crops, source) with source "auto", "manual" or "whole frame"
    and crops a list of boxes (one per group of parts; [None] = whole frame).
    """

    def __init__(self, cfg: Dict[str, Any]):
        self.mode = crop_mode(cfg.get("auto_crop", "when_needed"))
        self.enabled = self.mode != "off"
        self.manual = cfg.get("crop") or None
        self.calibration = cfg.get("camera_calibration") or None
        self.cfg = {"pad_mm": cfg.get("crop_pad_mm", DEFAULTS["pad_mm"]),
                    "max_groups": cfg.get("crop_max_groups", DEFAULTS["max_groups"])}
        self._cams: Dict[Optional[str], Optional[CameraModel]] = {}

    def camera(self, printer_model: Optional[str]) -> Optional[CameraModel]:
        from .camera_model import load_camera

        if printer_model not in self._cams:
            try:
                self._cams[printer_model] = load_camera(self.calibration, printer_model)
            except (OSError, ValueError, KeyError) as exc:
                import logging

                logging.getLogger(__name__).warning("Could not load the camera calibration: %s", exc)
                self._cams[printer_model] = None
        return self._cams[printer_model]

    def plan(self, jpeg: bytes, reference: Optional[Dict[str, Any]], layer: Optional[int],
             total_layers: Optional[int] = None, percent: Optional[int] = None) -> Tuple[List[Any], str]:
        from .project import layer_height_mm

        geometry = (reference or {}).get("geometry")
        if self.enabled and geometry and geometry.get("parts"):
            cam = self.camera(geometry.get("printer_model"))
            size = _jpeg_size(jpeg) if cam else None
            if cam and size:
                z_now = layer_height_mm(reference, layer, total_layers, percent)
                if self.mode == "when_needed" and self.manual:
                    sx, sy = size[0] / cam.width, size[1] / cam.height
                    parts = part_boxes(geometry, cam, z_now, dict(self.cfg, pad_mm=DEFAULTS["cover_pad_mm"]))
                    boxes = [(p["box"][0] * sx, p["box"][1] * sy, p["box"][2] * sx, p["box"][3] * sy)
                             for p in parts]
                    if covers(self.manual, boxes, size[0], size[1]):
                        return [list(self.manual)], "manual"
                crops = crops_for(geometry, cam, z_now, size, self.cfg)
                if crops:
                    return crops, "auto"
        if self.manual:
            return [list(self.manual)], "manual"
        return [None], "whole frame"
