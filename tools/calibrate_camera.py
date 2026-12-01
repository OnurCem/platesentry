"""Fits PlateSentry's camera model to clicked image points.

  python tools/calibrate_camera.py tools/calibration/p1s_points.csv -o platesentry/cameras/p1s.json

points.csv columns: frame, x, y, h, z_now, u, v, note
  x, y   bed position in mm (Bambu: origin at the front-left corner of the plate); leave one empty when only the
         edge is known (a point somewhere on the plate's front edge has y = 0 and an unknown x)
  h      height of the point on the part (0 = on the plate)
  z_now  nozzle height when the frame was taken (the layer's Z_HEIGHT in the gcode)
  u, v   pixel in the frame (origin top-left)

Prints each point's error so a misclicked point stands out. Without --init it tries several starting positions
around the plate and keeps the best fit.
"""

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from platesentry.camera_model import CameraModel, fit, initial_guess  # noqa: E402


def read_points(path):
    pts = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pts.append({"x": float(row["x"]) if row["x"].strip() else None,
                        "y": float(row["y"]) if row["y"].strip() else None,
                        "h": float(row["h"]), "z_now": float(row["z_now"]),
                        "u": float(row["u"]), "v": float(row["v"]), "note": row.get("note", "")})
    return pts


def calibrate(points, init=None, width=1280, height=720):
    starts = [init] if init else [initial_guess((cx, cy, cz), width=width, height=height)
                                  for cx in (-60.0, 0.0, 128.0, 256.0, 320.0)
                                  for cy in (-80.0, -20.0)
                                  for cz in (0.0, 30.0)]
    best = None
    for start in starts:
        # Lens and centre first held fixed, then everything.
        m, rms, _ = fit(points, start, fixed=("cx", "cy", "k1", "k2", "fy"), iterations=60)
        m, rms, errs = fit(points, m, iterations=200)
        if best is None or rms < best[1]:
            best = (m, rms, errs)
    return best


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("points")
    ap.add_argument("-o", "--out", help="write the calibration JSON here")
    ap.add_argument("--init", help="start from this calibration JSON (e.g. the shipped one)")
    ap.add_argument("--printer", default="", help="printer model to record in the file, e.g. 'Bambu Lab P1S'")
    args = ap.parse_args(argv)
    pts = read_points(args.points)
    model, rms, errs = calibrate(pts, CameraModel.load(args.init) if args.init else None)
    for p, e in zip(pts, errs):
        print("%6.1f px  %s" % (e, p["note"]))
    print("RMS %.1f px over %d points" % (rms, len(pts)))
    print({k: round(v, 4) for k, v in model.p.items()})
    if args.out:
        model.meta.update({"printer_model": args.printer or model.meta.get("printer_model", ""),
                           "rms_px": round(rms, 2), "points": len(pts)})
        model.save(args.out)
        print("Saved", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
