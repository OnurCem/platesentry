"""Command-line entry point.

  platesentry                              start monitoring and the web UI
  platesentry --snapshot frame.jpg         connection test: save one camera frame
  platesentry --test-image photo.jpg       run the model on a photo
  platesentry --project "Job name"         find, download and read a job's 3MF
  platesentry --eval data/dataset          evaluate models on labeled frames
  platesentry --overlay data/dataset       draw the parts and crops on recorded frames
"""

import argparse
import json
import logging
import os
import time
from typing import Any, Dict, Optional

from . import __version__
from .autocrop import CropPlanner
from .camera import PrinterCamera
from .config import load_config
from .dataset import load_labeled
from .detector import OllamaDetector
from .evaluate import evaluate, markdown_table, save_results
from .ftps import PrinterFiles
from .monitor import Monitor, fetch_project
from .project import expected_height, read_project

log = logging.getLogger("platesentry")


def wait_for_frame(cam: PrinterCamera, timeout: float = 30.0) -> Optional[bytes]:
    end = time.time() + timeout
    while time.time() < end:
        frame, _ = cam.latest()
        if frame:
            return frame
        time.sleep(0.5)
    return None


def cmd_snapshot(cfg: Dict[str, Any], out: str) -> int:
    cam = PrinterCamera(cfg["printer_ip"], cfg["access_code"], cfg["camera"], cfg["camera_port"])
    cam.start()
    frame = wait_for_frame(cam)
    cam.stop()
    if not frame:
        log.error("No frame within 30 s. Check the IP address, access code and network access.")
        return 1
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "wb") as f:
        f.write(frame)
    print("Saved %s (%d KB)" % (out, len(frame) // 1024))
    return 0


def crop_analyzer(cfg: Dict[str, Any], model: str):
    """Analyzes a frame on every crop the planner chooses (all groups of parts at once, unlike the monitor,
    which checks one group per call): failure if any crop shows one, else ok if any is ok."""
    det = OllamaDetector(model, cfg["ollama_url"], crop=cfg["crop"])
    planner = CropPlanner(cfg)

    def analyze(frame, status=None, ref=None, height=None):
        status = status or {}
        crops, source = planner.plan(frame, ref, status.get("layer"), status.get("total_layers"),
                                     status.get("percent"))
        results = [det.analyze(frame, status, ref, height, crop=c) for c in crops]
        pick = (next((r for r in results if r.get("verdict") == "failure"), None)
                or next((r for r in results if r.get("verdict") == "ok"), None) or results[0])
        out = dict(pick)
        out["crop_source"] = source
        out["crops"] = [r.get("crop") for r in results]
        return out

    return analyze


def cmd_test_image(cfg: Dict[str, Any], path: str, reference: Optional[str], layer: Optional[str]) -> int:
    with open(path, "rb") as f:
        jpeg = f.read()
    ref = read_project(reference) if reference else None
    status, height = None, None
    if layer:
        cur, total = (int(x) for x in layer.split("/"))
        status = {"layer": cur, "total_layers": total, "percent": round(100 * cur / total)}
        height = expected_height(ref, cur, total)
    t = time.time()
    print(json.dumps(crop_analyzer(cfg, cfg["model"])(jpeg, status, ref, height), ensure_ascii=False, indent=2))
    print("took %.1f s" % (time.time() - t))
    return 0


def cmd_project(cfg: Dict[str, Any], name: str) -> int:
    if os.path.isfile(name):
        info = read_project(name)
    else:
        files = PrinterFiles(cfg["printer_ip"], cfg["access_code"], cfg["ftp_port"])
        print("3MF files on the printer:")
        for n in sorted(files.list_projects()):
            print("  ", n)
        info = fetch_project(cfg, name, "", os.path.join(cfg["data_dir"], "jobs"))
    thumb = info.pop("thumbnail", None)
    print(json.dumps(info, ensure_ascii=False, indent=2))
    if thumb:
        os.makedirs(cfg["data_dir"], exist_ok=True)
        out = os.path.join(cfg["data_dir"], "reference.png")
        with open(out, "wb") as f:
            f.write(thumb)
        print("Preview saved to", out)
    return 0


def cmd_eval(cfg: Dict[str, Any], root: str, models: Optional[str], ablate: bool, no_reference: bool) -> int:
    rows = load_labeled(root)
    if not rows:
        log.error("No labeled rows in %s/labels.csv (set the label column to ok or failure)", root)
        return 1
    names = [m.strip() for m in (models or cfg["model"]).split(",") if m.strip()]
    failures = sum(r["label"].strip().lower() == "failure" for r in rows)
    print("Evaluating %d frames (%d failures) with %s" % (len(rows), failures, ", ".join(names)))

    def make_analyzer(model: str):
        return crop_analyzer(cfg, model)

    results = evaluate(rows, root, names, make_analyzer, cfg["min_confidence"], ablate_reference=ablate,
                       use_reference=not no_reference)
    print()
    print(markdown_table(results))
    print()
    print("Per-frame predictions saved to", save_results(results, root, cfg["min_confidence"]))
    return 0


def cmd_overlay(cfg: Dict[str, Any], root: str, reference: Optional[str], out: Optional[str]) -> int:
    from .camera_model import CameraModel, load_camera
    from .overlay import overlay_folder

    printer_model = None
    if reference:
        printer_model = ((read_project(reference).get("geometry") or {}).get("printer_model"))
    cam = load_camera(cfg["camera_calibration"], printer_model or "Bambu Lab P1S")
    if not isinstance(cam, CameraModel):
        log.error("No camera calibration (set camera_calibration in the config)")
        return 1
    out = out or os.path.join(root, "overlay")
    sheet = overlay_folder(root, cam, out, reference,
                           {"pad_mm": cfg["crop_pad_mm"], "max_groups": cfg["crop_max_groups"]})
    print("Frames with parts and crops drawn on:", out)
    print("Contact sheet:", sheet)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(prog="platesentry",
                                 description="Local print-failure detection for Bambu Lab printers")
    ap.add_argument("--config", default="config.json", help="config file (default: config.json)")
    ap.add_argument("--snapshot", metavar="FILE", help="save one camera frame and exit")
    ap.add_argument("--test-image", metavar="FILE", help="analyze a photo and exit")
    ap.add_argument("--reference", metavar="3MF", help="with --test-image or --overlay: the job's 3MF")
    ap.add_argument("--layer", metavar="N/TOTAL", help="with --test-image: progress, e.g. 120/300")
    ap.add_argument("--project", metavar="JOB", help="read a job's 3MF (printer or local file) and exit")
    ap.add_argument("--eval", metavar="DATASET_DIR", help="evaluate models on a labeled dataset and exit")
    ap.add_argument("--models", metavar="M1,M2", help="with --eval: models to compare (default: config model)")
    ap.add_argument("--ablate-reference", action="store_true", help="with --eval: run with and without the 3MF")
    ap.add_argument("--no-reference", action="store_true", help="with --eval: do not use the 3MF reference")
    ap.add_argument("--overlay", metavar="DIR",
                    help="draw the parts and crops on a dataset (labels.csv) or capture folder (index.csv) and exit")
    ap.add_argument("--out", metavar="DIR", help="with --overlay: output folder (default: DIR/overlay)")
    ap.add_argument("--no-web", action="store_true", help="do not start the web UI")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--version", action="version", version="%(prog)s " + __version__)
    args = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config(args.config)

    if args.overlay:
        return cmd_overlay(cfg, args.overlay, args.reference, args.out)
    if args.eval:
        return cmd_eval(cfg, args.eval, args.models, args.ablate_reference, args.no_reference)
    if args.test_image:
        return cmd_test_image(cfg, args.test_image, args.reference, args.layer)
    if args.project and os.path.isfile(args.project):
        return cmd_project(cfg, args.project)
    if not cfg["printer_ip"] or not cfg["access_code"]:
        log.error("printer_ip and access_code are required in %s", args.config)
        return 2
    if args.project:
        return cmd_project(cfg, args.project)
    if args.snapshot:
        return cmd_snapshot(cfg, args.snapshot)

    monitor = Monitor(cfg)
    server = None
    if not args.no_web:
        from .web import start_web
        server = start_web(monitor, cfg["web_host"], cfg["web_port"])
    try:
        monitor.run()
    except KeyboardInterrupt:
        log.info("Stopped")
        monitor.stop_event.set()
    finally:
        if server:
            server.shutdown()
    return 0
