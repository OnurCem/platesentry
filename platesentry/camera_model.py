"""Where a point on the build plate appears in the camera image.

On a Bambu printer with the camera fixed to the chassis (P1S, X1) the bed moves down as the print grows, so a point
at height h on the part, with the nozzle at Z, is at height h - Z in chassis coordinates: the top of the part stays
at the nozzle plane (chassis height 0) while the plate drops to -Z.

The model is a pinhole camera with an equidistant fisheye lens (the P1S lens is a wide angle with strong barrel
distortion):

    camera position C (mm, bed x/y, chassis height), rotation r (Rodrigues vector)
    p = R (P - C);  theta = atan(|p.xy| / p.z);  rd = theta (1 + k1 theta^2 + k2 theta^4)
    u = cx + fx rd p.x / |p.xy|;  v = cy + fy rd p.y / |p.xy|

It is fitted to clicked image points with known bed positions by Levenberg-Marquardt in plain Python (no numpy).
A point may leave its bed x or y unknown ("somewhere on the plate's x = 0 edge"): the fit then solves for it too.
"""

import json
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

PARAMS = ("rx", "ry", "rz", "cam_x", "cam_y", "cam_z", "fx", "fy", "cx", "cy", "k1", "k2")

# Calibrations shipped with PlateSentry, by the printer model named in the 3MF.
SHIPPED = {"Bambu Lab P1S": "p1s.json", "Bambu Lab P1P": "p1s.json"}


def _rodrigues(r: Sequence[float]) -> List[List[float]]:
    rx, ry, rz = r
    t = math.sqrt(rx * rx + ry * ry + rz * rz)
    if t < 1e-12:
        return [[1.0, -rz, ry], [rz, 1.0, -rx], [-ry, rx, 1.0]]
    kx, ky, kz = rx / t, ry / t, rz / t
    c, s, v = math.cos(t), math.sin(t), 1 - math.cos(t)
    return [[c + kx * kx * v, kx * ky * v - kz * s, kx * kz * v + ky * s],
            [ky * kx * v + kz * s, c + ky * ky * v, ky * kz * v - kx * s],
            [kz * kx * v - ky * s, kz * ky * v + kx * s, c + kz * kz * v]]


def _to_rodrigues(m: List[List[float]]) -> List[float]:
    cos_t = max(-1.0, min(1.0, (m[0][0] + m[1][1] + m[2][2] - 1) / 2))
    t = math.acos(cos_t)
    if t < 1e-9:
        return [0.0, 0.0, 0.0]
    s = 2 * math.sin(t)
    return [t * (m[2][1] - m[1][2]) / s, t * (m[0][2] - m[2][0]) / s, t * (m[1][0] - m[0][1]) / s]


def look_at(cam: Sequence[float], target: Sequence[float]) -> List[float]:
    """Rodrigues vector of a camera at `cam` looking at `target` with the image's up pointing up."""
    f = [target[i] - cam[i] for i in range(3)]
    n = math.sqrt(sum(v * v for v in f))
    f = [v / n for v in f]
    r = [f[1], -f[0], 0.0]  # f x (0, 0, 1)
    n = math.sqrt(r[0] ** 2 + r[1] ** 2) or 1.0
    r = [v / n for v in r]
    d = [f[1] * r[2] - f[2] * r[1], f[2] * r[0] - f[0] * r[2], f[0] * r[1] - f[1] * r[0]]
    return _to_rodrigues([r, d, f])


class CameraModel:
    def __init__(self, params: Dict[str, float], width: int = 1280, height: int = 720, **meta: Any):
        self.p = {k: float(params[k]) for k in PARAMS}
        self.width, self.height = int(width), int(height)
        self.meta = meta
        self._r = _rodrigues((self.p["rx"], self.p["ry"], self.p["rz"]))

    def project(self, x: float, y: float, z: float) -> Optional[Tuple[float, float]]:
        """Pixel (u, v) of chassis point (x, y, z), z = height relative to the nozzle plane; None if behind."""
        p = self.p
        d = (x - p["cam_x"], y - p["cam_y"], z - p["cam_z"])
        r = self._r
        px = r[0][0] * d[0] + r[0][1] * d[1] + r[0][2] * d[2]
        py = r[1][0] * d[0] + r[1][1] * d[1] + r[1][2] * d[2]
        pz = r[2][0] * d[0] + r[2][1] * d[1] + r[2][2] * d[2]
        rho = math.hypot(px, py)
        if pz <= 0 and rho < 1e-9:
            return None
        theta = math.atan2(rho, pz)
        if theta > math.radians(100):  # far outside any real field of view
            return None
        t2 = theta * theta
        rd = theta * (1 + p["k1"] * t2 + p["k2"] * t2 * t2)
        if rho < 1e-12:
            return p["cx"], p["cy"]
        return p["cx"] + p["fx"] * rd * px / rho, p["cy"] + p["fy"] * rd * py / rho

    def project_bed(self, x: float, y: float, h: float, z_now: float) -> Optional[Tuple[float, float]]:
        """Pixel of bed point (x, y) at height h on the part while the nozzle is at z_now."""
        return self.project(x, y, h - z_now)

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.meta, params=dict(self.p), width=self.width, height=self.height)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
            f.write("\n")

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CameraModel":
        meta = {k: v for k, v in data.items() if k not in ("params", "width", "height")}
        return cls(data["params"], data.get("width", 1280), data.get("height", 720), **meta)

    @classmethod
    def load(cls, path: str) -> "CameraModel":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


def shipped_path(printer_model: Optional[str]) -> Optional[str]:
    name = SHIPPED.get(printer_model or "")
    if not name:
        return None
    path = os.path.join(os.path.dirname(__file__), "cameras", name)
    return path if os.path.isfile(path) else None


def load_camera(path: Optional[str], printer_model: Optional[str]) -> Optional[CameraModel]:
    """The user's calibration file if given, else the one shipped for this printer model, else None."""
    path = path or shipped_path(printer_model)
    return CameraModel.load(path) if path else None


# --- fitting ---------------------------------------------------------------------------------------------------


def _solve(a: List[List[float]], b: List[float]) -> List[float]:
    """Solves a x = b by Gauss-Jordan elimination with partial pivoting."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(n):
        piv = max(range(c, n), key=lambda i: abs(m[i][c]))
        if abs(m[piv][c]) < 1e-15:
            raise ValueError("singular system")
        m[c], m[piv] = m[piv], m[c]
        inv = 1.0 / m[c][c]
        m[c] = [v * inv for v in m[c]]
        for i in range(n):
            if i != c and m[i][c] != 0.0:
                f = m[i][c]
                m[i] = [vi - f * vc for vi, vc in zip(m[i], m[c])]
    return [m[i][n] for i in range(n)]


def _residuals(cam: List[float], extra: List[float], points: List[Dict[str, Any]], width: int,
               height: int) -> List[float]:
    model = CameraModel(dict(zip(PARAMS, cam)), width, height)
    out = []
    for pt in points:
        x = extra[pt["_x"]] if pt.get("_x") is not None else pt["x"]
        y = extra[pt["_y"]] if pt.get("_y") is not None else pt["y"]
        uv = model.project(x, y, pt["h"] - pt["z_now"])
        if uv is None:
            out += [1e4, 1e4]
        else:
            out += [uv[0] - pt["u"], uv[1] - pt["v"]]
    return out


def fit(points: List[Dict[str, Any]], init: CameraModel, fixed: Sequence[str] = (), iterations: int = 200,
        bounds: Optional[Dict[str, Tuple[float, float]]] = None) -> Tuple[CameraModel, float, List[float]]:
    """Fits the camera to points {x, y, h, z_now, u, v}; x or y may be None (unknown, solved for).

    Unknown coordinates start at `x0`/`y0` of the point (default 128, the plate centre).
    Returns (model, RMS error in px, per-point error in px).
    """
    pts = [dict(p) for p in points]
    extra: List[float] = []
    for p in pts:
        for axis in ("x", "y"):
            if p.get(axis) is None:
                p["_" + axis] = len(extra)
                extra.append(float(p.get(axis + "0", 128.0)))
    free = [k for k in PARAMS if k not in fixed]
    cam = [init.p[k] for k in PARAMS]
    idx = [PARAMS.index(k) for k in free]
    w, h = init.width, init.height

    def unpack(vec: List[float]) -> Tuple[List[float], List[float]]:
        c = cam[:]
        for i, k in enumerate(idx):
            c[k] = vec[i]
        return c, vec[len(idx):]

    vec = [cam[k] for k in idx] + extra
    steps = [1e-4 if PARAMS[k] in ("rx", "ry", "rz", "k1", "k2") else 1e-2 for k in idx] + [1e-2] * len(extra)

    def cost(v: List[float]) -> Tuple[float, List[float]]:
        c, e = unpack(v)
        if bounds:
            for k, (lo, hi) in bounds.items():
                if not lo <= c[PARAMS.index(k)] <= hi:
                    return float("inf"), []
        r = _residuals(c, e, pts, w, h)
        return sum(x * x for x in r), r

    cur, res = cost(vec)
    lam = 1e-3
    n = len(vec)
    for _ in range(iterations):
        jac = []
        for j in range(n):
            v2 = vec[:]
            v2[j] += steps[j]
            c2, e2 = unpack(v2)
            r2 = _residuals(c2, e2, pts, w, h)
            jac.append([(a - b) / steps[j] for a, b in zip(r2, res)])
        jtj = [[sum(a * b for a, b in zip(jac[i], jac[k])) for k in range(n)] for i in range(n)]
        jtr = [sum(a * b for a, b in zip(jac[i], res)) for i in range(n)]
        improved = False
        for _ in range(10):
            a = [row[:] for row in jtj]
            for i in range(n):
                a[i][i] += lam * (a[i][i] + 1e-9)
            try:
                delta = _solve(a, [-g for g in jtr])
            except ValueError:
                lam *= 10
                continue
            trial = [v + d for v, d in zip(vec, delta)]
            new, new_res = cost(trial)
            if new < cur:
                rel = (cur - new) / max(cur, 1e-12)
                vec, cur, res = trial, new, new_res
                lam = max(lam / 3, 1e-9)
                improved = True
                break
            lam *= 10
        if not improved or rel < 1e-10:
            break
    c, _ = unpack(vec)
    model = CameraModel(dict(zip(PARAMS, c)), w, h, **init.meta)
    errs = [math.hypot(res[2 * i], res[2 * i + 1]) for i in range(len(pts))]
    rms = math.sqrt(sum(e * e for e in errs) / max(len(errs), 1))
    return model, rms, errs


def initial_guess(cam: Sequence[float], target: Sequence[float] = (128.0, 128.0, -20.0), width: int = 1280,
                  height: int = 720, fov_deg: float = 110.0) -> CameraModel:
    r = look_at(cam, target)
    f = (width / 2) / math.radians(fov_deg / 2)
    params = dict(zip(PARAMS, (r[0], r[1], r[2], cam[0], cam[1], cam[2], f, f, width / 2, height / 2, 0.0, 0.0)))
    return CameraModel(params, width, height)
