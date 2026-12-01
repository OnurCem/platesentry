"""Configuration defaults and loading."""

import json
import logging
import os
from typing import Any, Dict

log = logging.getLogger(__name__)

DEFAULTS: Dict[str, Any] = {
    # Printer connection
    "printer_ip": "",
    "access_code": "",
    "serial": "",
    "camera": "auto",          # "auto", "jpeg" (port 6000: A1/P1 series) or "rtsp" (port 322: X1/H2/P2 series)
    "camera_port": None,       # None = protocol default (6000 for jpeg, 322 for rtsp)
    "mqtt_port": 8883,
    "ftp_port": 990,
    # Analysis
    "ollama_url": "http://localhost:11434",
    "model": "gemma3:4b",
    "check_interval_sec": 45,
    "min_layer": 2,            # skip analysis until roughly this many layers are printed
    "failures_to_alert": 3,
    "min_confidence": 0.6,
    "crop": None,              # [left, top, right, bottom] as fractions of the frame: the plate area sent to the model
    "use_reference": True,     # download the job's 3MF and show its preview in the web UI (not sent to the model)
    "record_frames": False,    # save analyzed frames to <data_dir>/dataset for labeling and evaluation
    # Actions
    "auto_pause": False,       # only works in LAN Only Mode + Developer Mode (see README)
    "ntfy_topic": "",
    "ntfy_server": "https://ntfy.sh",
    # Local files and web UI
    "data_dir": "data",
    "web_host": "127.0.0.1",
    "web_port": 8080,
}


def load_config(path: str) -> Dict[str, Any]:
    cfg = dict(DEFAULTS)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            user = json.load(f)
        unknown = sorted(set(user) - set(DEFAULTS))
        if unknown:
            log.warning("Unknown config keys ignored: %s", ", ".join(unknown))
        cfg.update({k: v for k, v in user.items() if k in DEFAULTS})
    else:
        log.warning("%s not found, using defaults", path)
    return cfg
