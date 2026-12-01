"""Test models for deliberately failed prints (docs/TRAINING.md, section 1).

Writes small ASCII STL files, one per planned test, into tools/test_prints/:

  A_B_cube_20x20x15.stl        tests A and B: pause at ~10 mm, remove or tip the part
  C_spaghetti_island.stl       test C: 20 mm cube + a floating 30x10 mm island from z = 12 mm
  D_pillar_8x8x60.stl          test D: tall thin pillar, no brim, for natural detachment
  E_two_cubes.stl              test E: two 20x20x15 cubes 40 mm apart on one plate
  G_far_cubes.stl              test G: two 20x20x15 cubes at opposite corners (automatic crop, two crops)
  calib_towers.stl             five 10x10x30 towers at the plate corners and centre (camera calibration)

  python tools/failure_models.py [--out tools/test_prints]

Every model is made of axis-aligned boxes (closed, outward-facing triangles),
in millimetres, with z = 0 on the plate. No dependencies beyond the standard
library. Slicer settings and the procedure for each test are in
tools/test_prints/README.md.
"""

import argparse
import os
from typing import Iterable, List, Tuple

Vec = Tuple[float, float, float]
Triangle = Tuple[Vec, Vec, Vec]
Box = Tuple[Vec, Vec]  # (min corner, max corner)


def box_triangles(lo: Vec, hi: Vec) -> List[Triangle]:
    """12 triangles of an axis-aligned box, counter-clockwise seen from outside."""
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    if not (x1 > x0 and y1 > y0 and z1 > z0):
        raise ValueError("empty box: %r %r" % (lo, hi))
    p = [
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
    ]
    quads = [
        (0, 3, 2, 1),  # bottom (-z)
        (4, 5, 6, 7),  # top (+z)
        (0, 1, 5, 4),  # front (-y)
        (2, 3, 7, 6),  # back (+y)
        (1, 2, 6, 5),  # right (+x)
        (3, 0, 4, 7),  # left (-x)
    ]
    tris = []
    for a, b, c, d in quads:
        tris.append((p[a], p[b], p[c]))
        tris.append((p[a], p[c], p[d]))
    return tris


def _normal(t: Triangle) -> Vec:
    (ax, ay, az), (bx, by, bz), (cx, cy, cz) = t
    ux, uy, uz = bx - ax, by - ay, bz - az
    vx, vy, vz = cx - ax, cy - ay, cz - az
    nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
    n = (nx * nx + ny * ny + nz * nz) ** 0.5
    return (nx / n, ny / n, nz / n)


def stl_text(name: str, boxes: Iterable[Box]) -> str:
    lines = ["solid %s" % name]
    for lo, hi in boxes:
        for t in box_triangles(lo, hi):
            lines.append("  facet normal %g %g %g" % _normal(t))
            lines.append("    outer loop")
            for v in t:
                lines.append("      vertex %g %g %g" % v)
            lines.append("    endloop")
            lines.append("  endfacet")
    lines.append("endsolid %s" % name)
    return "\n".join(lines) + "\n"


def box(x: float, y: float, w: float, d: float, z0: float, z1: float) -> Box:
    return ((x, y, z0), (x + w, y + d, z1))


# Each model: file name -> list of boxes. Kept small: every test should stay
# under ~5 g of PLA with 2 walls and 10-15 % infill.
MODELS = {
    # A and B: plain cube. Pause at ~10 mm, then lift the part off (A, air
    # printing) or tip it over / push it aside (B, detachment), then resume.
    "A_B_cube_20x20x15": [box(0, 0, 20, 20, 0, 15)],
    # C: the cube grows normally; a separate island 2 mm beside it starts in
    # mid-air at z = 12 mm. With supports off, its first layers are laid onto
    # nothing, get dragged around and pile up into spaghetti while the cube
    # keeps printing next to it (a known-good reference in the same frame).
    "C_spaghetti_island": [
        box(0, 0, 20, 20, 0, 20),
        box(22, 5, 30, 10, 12, 18),
    ],
    # D: tall thin pillar for a natural (not staged) detachment. Print with no
    # brim; the nozzle tends to catch and knock it over somewhere above 30 mm.
    "D_pillar_8x8x60": [box(0, 0, 8, 8, 0, 60)],
    # E: two parts on one plate, for repeating A-C with two parts in view.
    # Disturb only one of them so the other stays a good reference.
    "E_two_cubes": [
        box(0, 0, 20, 20, 0, 15),
        box(40, 0, 20, 20, 0, 15),
    ],
    # G: two parts far apart, back-left and front-right, so the automatic crop gives each its own crop and the
    # monitor checks them in turn. Bambu Studio centres the pair: about (38, 208) and (218, 48) on a P1S plate.
    # Disturb only one cube (as in A or B).
    "G_far_cubes": [
        box(0, 160, 20, 20, 0, 15),
        box(180, 0, 20, 20, 0, 15),
    ],
    # Camera calibration: towers 30 mm in from each corner of a 256 mm plate and one in the centre. Centred by
    # the slicer, their corners are at known bed positions to click in a few frames (tools/calibrate_camera.py).
    # Also gives "ok" frames of five parts spread over the plate.
    "calib_towers": [
        box(0, 0, 10, 10, 0, 30),
        box(186, 0, 10, 10, 0, 30),
        box(0, 186, 10, 10, 0, 30),
        box(186, 186, 10, 10, 0, 30),
        box(93, 93, 10, 10, 0, 30),
    ],
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_prints"))
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    for name, boxes in MODELS.items():
        path = os.path.join(args.out, name + ".stl")
        with open(path, "w", encoding="ascii", newline="\n") as f:
            f.write(stl_text(name, boxes))
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
