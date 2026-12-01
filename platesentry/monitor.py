"""The monitoring loop and the state it shares with the web UI."""

import collections
import logging
import os
import threading
import time
import zipfile
from typing import Any, Dict, List, Optional, Tuple

from .autocrop import CropPlanner
from .camera import PrinterCamera
from .dataset import FrameRecorder
from .detector import OllamaDetector
from .ftps import PrinterFiles
from .notify import Notifier
from .project import expected_height, read_project

log = logging.getLogger(__name__)


def safe_name(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in name)[:120] or "job"


def fetch_project(cfg: Dict[str, Any], job: str, gcode_file: str, jobs_dir: str) -> Dict[str, Any]:
    """Downloads the job's 3MF from the printer (unless cached) and reads it."""
    os.makedirs(jobs_dir, exist_ok=True)
    local = os.path.join(jobs_dir, safe_name(job) + ".3mf")
    if os.path.exists(local) and not zipfile.is_zipfile(local):
        os.remove(local)  # leftover from an interrupted download
    if not os.path.exists(local):
        files = PrinterFiles(cfg["printer_ip"], cfg["access_code"], cfg["ftp_port"])
        remote = files.find_job_file(job, gcode_file)
        if not remote:
            raise FileNotFoundError("no 3MF for '%s' on the printer's storage" % job)
        log.info("Downloading 3MF: %s", remote)
        tmp = local + ".part"
        files.download(remote, tmp)
        if not zipfile.is_zipfile(tmp):
            os.remove(tmp)
            raise ValueError("the file is incomplete (the printer may still be downloading it)")
        os.replace(tmp, local)
    return read_project(local, gcode_file)


STATE_WORDS = {"IDLE": "idle", "PREPARE": "preparing", "PAUSE": "paused", "FINISH": "finished",
               "FAILED": "stopped (failed)", "SLICING": "preparing", "UNKNOWN": "not reporting"}


def analysis_gate(status: Dict[str, Any], min_layer: int, prep_percent: int = 0) -> Optional[str]:
    """Returns None when a frame should be analyzed, otherwise the reason to wait.

    prep_percent is the progress percentage the printer already reported before the
    first layer (mc_percent is time based and counts heating, leveling and so on).
    """
    state = status.get("state")
    if state != "RUNNING":
        return "Printer is %s" % STATE_WORDS.get(state or "UNKNOWN", str(state).lower())
    stage = status.get("stage")
    if stage not in (None, 0):
        return "Waiting: %s" % (status.get("stage_name") or "preparing")
    layer = status.get("layer") or 0
    total = status.get("total_layers") or 0
    percent = status.get("percent") or 0
    # A positive layer number is trusted (a stale one is corrected by the periodic full
    # status refresh). Without one, estimate the layer from the percentage, minus the
    # part of it that was spent preparing.
    estimated = layer
    if not layer and total and percent:
        prep = min(max(prep_percent, 0), 99)
        estimated = int(max(percent - prep, 0) * total / (100.0 - prep))
    if total and estimated < min_layer:
        return "Waiting for layer %d" % min_layer
    if not total and not layer and not percent:
        return "Waiting for the first layers"
    return None


class Monitor:
    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        self.data_dir = cfg["data_dir"]
        self.alerts_dir = os.path.join(self.data_dir, "alerts")
        os.makedirs(self.alerts_dir, exist_ok=True)

        self.camera = PrinterCamera(cfg["printer_ip"], cfg["access_code"], cfg["camera"], cfg["camera_port"])
        self.printer = None
        if cfg["serial"]:
            from .printer import PrinterStatus
            self.printer = PrinterStatus(cfg["printer_ip"], cfg["access_code"], cfg["serial"], cfg["mqtt_port"])
        self.detector = OllamaDetector(cfg["model"], cfg["ollama_url"], crop=cfg["crop"])
        self.crops = CropPlanner(cfg)
        self.recorder = FrameRecorder(os.path.join(self.data_dir, "dataset")) if cfg["record_frames"] else None
        self.notifier = Notifier(cfg["ntfy_topic"], cfg["ntfy_server"])

        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.enabled = True
        self.streak = 0
        self.group_streaks: List[int] = [0]  # failure streak per crop (parts far apart are checked in turn)
        self.next_group = 0
        self.recheck_group: Optional[int] = None  # the crop that just showed a failure is checked again next
        self.crop_source = ""
        self.alerted = False
        self.history: collections.deque = collections.deque(maxlen=50)
        self.last_error = ""
        self.last_check = 0.0
        self.reference: Optional[Dict[str, Any]] = None
        self.reference_job: Optional[str] = None
        self.reference_retry_at = 0.0
        self.reference_status = "Off" if not (cfg["use_reference"] and self.printer) else "Waiting for a job"
        self.prep_job: Optional[str] = None
        self.prep_percent = 0  # progress reported before the first layer of prep_job

    # --- reference (3MF) -------------------------------------------------------

    def _maybe_load_reference(self, status: Dict[str, Any]) -> None:
        job = status.get("job")
        if not self.cfg["use_reference"] or not job:
            return
        if job == self.reference_job and (self.reference is not None or time.time() < self.reference_retry_at):
            return
        prepare = status.get("file_prepare_percent")
        if prepare is not None and 0 <= prepare < 100:
            with self.lock:
                self.reference_status = "Printer is downloading the file (%d%%)" % prepare
            return
        self.reference_job = job
        self.reference_retry_at = time.time() + 60  # retry after a minute if it fails
        with self.lock:
            self.reference = None
            self.reference_status = "Downloading..."
        threading.Thread(target=self._load_reference, args=(job, status.get("gcode_file") or ""),
                         name="reference", daemon=True).start()

    def _load_reference(self, job: str, gcode_file: str) -> None:
        try:
            info = fetch_project(self.cfg, job, gcode_file, os.path.join(self.data_dir, "jobs"))
            msg = "Ready" if info.get("thumbnail") else "Ready (no preview image)"
        except Exception as exc:
            log.warning("Could not load reference: %s", exc)
            info, msg = None, "Unavailable: %s" % exc
        with self.lock:
            if self.reference_job == job:
                self.reference, self.reference_status = info, msg
        if info:
            log.info("Reference: plate %s, %s mm, %s layers, objects: %s", info.get("plate"),
                     info.get("max_z_mm"), info.get("total_layers"), ", ".join(info.get("objects") or []))

    def reference_image(self) -> Optional[bytes]:
        with self.lock:
            return self.reference.get("thumbnail") if self.reference else None

    # --- web UI ----------------------------------------------------------------

    def status(self) -> Dict[str, Any]:
        return self.printer.snapshot() if self.printer else {"state": "UNKNOWN"}

    def state(self) -> Dict[str, Any]:
        frame, ts = self.camera.latest()
        status = self.status()
        waiting = self._waiting_reason(status)  # takes the lock itself
        with self.lock:
            ref = self.reference
            return {
                "printer": status,
                "reference": {
                    "status": self.reference_status,
                    "has_image": bool(ref and ref.get("thumbnail")),
                    "max_z_mm": ref.get("max_z_mm") if ref else None,
                    "objects": ref.get("objects") if ref else [],
                    "expected_height_mm": expected_height(ref, status.get("layer"), status.get("total_layers"),
                                                          status.get("percent")),
                },
                "mqtt": None if not self.printer else self.printer.connected,
                "camera_age_sec": None if not frame else round(time.time() - ts, 1),
                "monitoring": self.enabled,
                "waiting_reason": waiting,
                "auto_pause": self.cfg["auto_pause"],
                "can_pause": self.printer is not None,
                "model": self.cfg["model"],
                "interval": self.cfg["check_interval_sec"],
                "streak": self.streak,
                "crop_source": self.crop_source,
                "failures_to_alert": self.cfg["failures_to_alert"],
                "last_error": self.last_error,
                "last_check": self.last_check,
                "history": list(reversed(self.history)),
                "alerts": self.alert_files(),
            }

    def _waiting_reason(self, status: Dict[str, Any]) -> str:
        """Why frames are not being analyzed right now ("" when they are)."""
        if not self.enabled:
            return "Detection is off"
        if not self.printer:
            return ""
        with self.lock:
            prep = self.prep_percent if status.get("job") == self.prep_job else 0
        return analysis_gate(status, self.cfg["min_layer"], prep) or ""

    def _track_preparation(self, status: Dict[str, Any]) -> None:
        """Remembers how much progress the printer reported before printing the first layer."""
        job = status.get("job")
        with self.lock:
            if job != self.prep_job:
                self.prep_job, self.prep_percent = job, 0
            preparing = status.get("state") == "PREPARE" or status.get("stage") not in (None, 0)
            if job and preparing and not status.get("layer"):
                self.prep_percent = max(self.prep_percent, status.get("percent") or 0)

    def alert_files(self, limit: int = 24) -> List[str]:
        try:
            names = [n for n in os.listdir(self.alerts_dir) if n.endswith(".jpg")]
        except OSError:
            return []
        return sorted(names, reverse=True)[:limit]

    def set_enabled(self, enabled: bool) -> None:
        with self.lock:
            self.enabled = enabled
            if not enabled:
                self.streak, self.alerted = 0, False
                self.group_streaks = [0] * len(self.group_streaks)
        log.info("Monitoring %s", "enabled" if enabled else "disabled")

    def pause_print(self) -> Tuple[bool, str]:
        if not self.printer:
            return False, "No serial number configured, cannot pause"
        return self.printer.pause()

    # --- loop ------------------------------------------------------------------

    def run(self) -> None:
        self.camera.start()
        if self.printer:
            self.printer.start()
        else:
            log.warning("No serial number: printer status is unavailable, every frame is analyzed, pause is disabled.")
        log.info("Monitoring started (model=%s, every %d s)", self.cfg["model"], self.cfg["check_interval_sec"])

        last_state = None
        stale_warned = False
        try:
            while not self.stop_event.wait(self.cfg["check_interval_sec"]):
                status = self.status() if self.printer else {}
                state = status.get("state", "RUNNING")

                if self.printer and state != last_state:
                    log.info("Printer state: %s", state)
                    if last_state == "RUNNING" and state in ("FINISH", "FAILED"):
                        self.notifier.send("Print %s" % ("finished" if state == "FINISH" else "failed"),
                                           status.get("job") or "", image=self.camera.latest()[0])
                    if state != "RUNNING":
                        with self.lock:
                            self.streak, self.alerted = 0, False
                            self.group_streaks = [0] * len(self.group_streaks)
                    last_state = state

                if self.printer and state in ("PREPARE", "RUNNING", "PAUSE"):
                    self._maybe_load_reference(status)
                    self._track_preparation(status)

                if self._waiting_reason(status):
                    continue

                frame, ts = self.camera.latest()
                if not frame or time.time() - ts > 60:
                    if not stale_warned:
                        log.warning("No recent camera frame")
                        stale_warned = True
                    continue
                stale_warned = False
                self._check(frame, status, ts)
        finally:
            self.camera.stop()
            if self.printer:
                self.printer.stop()

    def _pick_crop(self, frame: bytes, ref: Optional[Dict[str, Any]], status: Dict[str, Any]) -> Tuple[int, Any]:
        """The crop to check now: the one that just showed a failure again, else the next one in turn."""
        crops, source = self.crops.plan(frame, ref, status.get("layer"), status.get("total_layers"),
                                        status.get("percent"))
        with self.lock:
            if len(crops) != len(self.group_streaks):
                self.group_streaks = [0] * len(crops)  # the grouping changed: start over
                self.next_group, self.recheck_group = 0, None
            if self.recheck_group is not None and self.recheck_group < len(crops):
                idx = self.recheck_group
            else:
                idx = self.next_group % len(crops)
                self.next_group = idx + 1
            self.crop_source = source if len(crops) == 1 else "%s, %d of %d" % (source, idx + 1, len(crops))
        return idx, crops[idx]

    def _check(self, frame: bytes, status: Dict[str, Any], captured_at: Optional[float] = None) -> None:
        with self.lock:
            ref = self.reference
        height = expected_height(ref, status.get("layer"), status.get("total_layers"), status.get("percent"))
        try:
            group, crop = self._pick_crop(frame, ref, status)
            t = time.time()
            res = self.detector.analyze(frame, status, ref, height, crop=crop)
            dt = time.time() - t
        except Exception as exc:
            log.error("Analysis failed (is Ollama running?): %s", exc)
            with self.lock:
                self.last_error = "Analysis failed: %s" % exc
            return

        with open(os.path.join(self.data_dir, "latest.jpg"), "wb") as f:
            f.write(frame)
        if self.recorder:
            try:
                self.recorder.record(frame, status, ref.get("path") if ref else None, res, self.cfg["model"], dt,
                                     captured_at)
            except OSError as exc:
                log.warning("Could not record frame: %s", exc)
        log.info("[layer %s/%s] %s %s (%.2f, %.1f s) - %s", status.get("layer"), status.get("total_layers"),
                 res.get("verdict"), res.get("problem"), res.get("confidence", 0), dt, res.get("reason"))

        alert_file = None
        with self.lock:
            self.last_error = ""
            self.last_check = time.time()
            if group >= len(self.group_streaks):  # regrouped while the model was busy
                self.group_streaks = [0] * (group + 1)
            if res.get("verdict") == "failure" and float(res.get("confidence", 0)) >= self.cfg["min_confidence"]:
                self.group_streaks[group] += 1
                self.recheck_group = group
                alert_file = time.strftime("%Y%m%d-%H%M%S") + "-%s.jpg" % safe_name(str(res.get("problem")))
            else:
                self.recheck_group = None
                if res.get("verdict") == "ok":
                    self.group_streaks[group] = 0
            # "uncertain" leaves the streak unchanged
            self.streak = max(self.group_streaks)
            if self.streak == 0:
                self.alerted = False
            self.history.append({
                "time": time.time(), "layer": status.get("layer"), "total_layers": status.get("total_layers"),
                "percent": status.get("percent"), "verdict": res.get("verdict"), "problem": res.get("problem"),
                "confidence": res.get("confidence"), "reason": res.get("reason"),
                "duration": round(dt, 1), "image": alert_file, "crop": res.get("crop"),
                "crop_source": self.crop_source,
            })
            fire = self.streak >= self.cfg["failures_to_alert"] and not self.alerted
            if fire:
                self.alerted = True

        if alert_file:
            with open(os.path.join(self.alerts_dir, alert_file), "wb") as f:
                f.write(frame)
        if fire:
            note = ""
            if self.cfg["auto_pause"]:
                _, msg = self.pause_print()
                note = " - " + msg
            self.notifier.send("Print problem: %s" % res.get("problem"),
                               "%s%s" % (res.get("reason", ""), note), image=frame, urgent=True)
