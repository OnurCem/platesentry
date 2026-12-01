"""Saves a camera frame every N seconds from a running PlateSentry web UI.

  python tools/capture_frames.py data/captures/test-a-air-printing --interval 10

Writes <out>/<YYYYmmdd-HHMMSS>.jpg and appends to <out>/index.csv:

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

COLUMNS = ["file", "time", "layer", "total_layers", "percent", "state", "stage", "job"]


def fetch(url: str, timeout: float = 10.0) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", help="output directory")
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="PlateSentry web UI")
    ap.add_argument("--interval", type=float, default=10.0, help="seconds between frames (default 10)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    index = os.path.join(args.out, "index.csv")
    new = not os.path.exists(index)
    with open(index, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            writer.writeheader()
        while True:
            start = time.time()
            try:
                printer = json.loads(fetch(args.url + "/api/state")).get("printer") or {}
                frame = fetch(args.url + "/frame.jpg")
            except Exception as exc:  # web UI restarting, no frame yet, ...
                print("skip: %s" % exc, file=sys.stderr)
            else:
                name = time.strftime("%Y%m%d-%H%M%S", time.localtime(start)) + ".jpg"
                with open(os.path.join(args.out, name), "wb") as img:
                    img.write(frame)
                row = {"file": name, "time": int(start), "layer": printer.get("layer") or "",
                       "total_layers": printer.get("total_layers") or "", "percent": printer.get("percent") or "",
                       "state": printer.get("state") or "", "stage": printer.get("stage", ""),
                       "job": printer.get("job") or ""}
                writer.writerow(row)
                f.flush()
                print("%s  %s layer %s/%s" % (name, row["state"], row["layer"], row["total_layers"]))
            time.sleep(max(0.0, args.interval - (time.time() - start)))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(0)
