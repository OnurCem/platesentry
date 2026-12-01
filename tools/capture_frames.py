"""Saves a camera frame every N seconds from a running PlateSentry web UI.

One folder, for a deliberate failure test you are watching:

  python tools/capture_frames.py data/captures/test-a-air-printing --interval 10

Unattended, for days of ordinary prints: only while a print is running or
paused, and one folder per print, named <start time>_<job>:

  python tools/capture_frames.py data/captures --per-job --only-printing

Each folder gets <YYYYmmdd-HHMMSS>.jpg frames and an index.csv:

  file,time,layer,total_layers,percent,state,stage,job

`state` (RUNNING, PAUSE, ...) and `stage` come from the printer, so pauses and
resumes during a deliberate failure test are recorded with the frames and the
failure onset can be labeled from the index. Stop with Ctrl+C.
Standard library only.
"""

import argparse
import csv
import json
import os
import sys
import time
import urllib.request
from typing import Any, Dict, Optional

COLUMNS = ["file", "time", "layer", "total_layers", "percent", "state", "stage", "job"]
PRINTING = ("RUNNING", "PAUSE")  # a pause is part of the same print


def fetch(url: str, timeout: float = 10.0) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def safe_name(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in name)[:80] or "job"


class CaptureSession:
    """Decides where each frame goes, and writes it with its index row."""

    def __init__(self, out: str, per_job: bool = False, only_printing: bool = False):
        self.out = out
        self.per_job = per_job
        self.only_printing = only_printing
        self.folder: Optional[str] = None
        self.job: Optional[str] = None
        self.printing = False

    def folder_for(self, printer: Dict[str, Any], now: float) -> Optional[str]:
        """The folder for a frame taken now, or None to skip it."""
        printing = printer.get("state") in PRINTING
        job = printer.get("job") or ""
        started = printing and (not self.printing or job != self.job)
        self.printing, self.job = printing, (job if printing else self.job)
        if self.only_printing and not printing:
            return None
        if not self.per_job:
            return self.out
        if started or self.folder is None:
            stamp = time.strftime("%Y%m%d-%H%M", time.localtime(now))
            self.folder = os.path.join(self.out, "%s_%s" % (stamp, safe_name(job if printing else "idle")))
        return self.folder

    def save(self, folder: str, printer: Dict[str, Any], frame: bytes, now: float) -> str:
        os.makedirs(folder, exist_ok=True)
        name = time.strftime("%Y%m%d-%H%M%S", time.localtime(now)) + ".jpg"
        with open(os.path.join(folder, name), "wb") as img:
            img.write(frame)
        index = os.path.join(folder, "index.csv")
        new = not os.path.exists(index)
        with open(index, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            if new:
                writer.writeheader()
            writer.writerow({"file": name, "time": int(now), "layer": printer.get("layer") or "",
                             "total_layers": printer.get("total_layers") or "",
                             "percent": printer.get("percent") or "", "state": printer.get("state") or "",
                             "stage": printer.get("stage", ""), "job": printer.get("job") or ""})
        return os.path.join(folder, name)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", help="output directory")
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="PlateSentry web UI")
    ap.add_argument("--interval", type=float, default=10.0, help="seconds between frames (default 10)")
    ap.add_argument("--per-job", action="store_true", help="one subfolder per print, named <start>_<job>")
    ap.add_argument("--only-printing", action="store_true", help="save frames only while printing or paused")
    args = ap.parse_args()
    session = CaptureSession(args.out, args.per_job, args.only_printing)
    while True:
        start = time.time()
        try:
            printer = json.loads(fetch(args.url + "/api/state")).get("printer") or {}
            folder = session.folder_for(printer, start)
            if folder:
                path = session.save(folder, printer, fetch(args.url + "/frame.jpg"), start)
                print("%s  %s layer %s/%s" % (path, printer.get("state"), printer.get("layer"),
                                              printer.get("total_layers")), flush=True)
        except Exception as exc:  # web UI restarting, no frame yet, ...
            print("skip: %s" % exc, file=sys.stderr, flush=True)
        time.sleep(max(0.0, args.interval - (time.time() - start)))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(0)
