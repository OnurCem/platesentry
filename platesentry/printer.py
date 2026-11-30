"""Printer status and commands over the printer's local MQTT broker (port 8883)."""

import json
import logging
import ssl
import threading
import time
from typing import Any, Dict, Optional, Tuple

import paho.mqtt.client as mqtt

log = logging.getLogger(__name__)

# Values of "stg_cur" (current stage) as reported by Bambu firmware. 0 means the
# printer is actually printing; anything else is preparation, calibration or a pause.
STAGES = {
    0: "Printing",
    1: "Auto bed leveling",
    2: "Heating bed",
    3: "Sweeping XY mechanism",
    4: "Changing filament",
    5: "Paused (M400)",
    6: "Paused: filament runout",
    7: "Heating nozzle",
    8: "Calibrating extrusion",
    9: "Scanning bed surface",
    10: "Inspecting first layer",
    11: "Identifying build plate",
    12: "Calibrating micro lidar",
    13: "Homing toolhead",
    14: "Cleaning nozzle tip",
    255: "Idle",
}


def _int_or_none(value: Any) -> Optional[int]:
    """Some fields arrive as strings ("100") depending on the firmware."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def stage_name(stage: Optional[int]) -> Optional[str]:
    if stage is None:
        return None
    return STAGES.get(stage, "Stage %d" % stage)


class PrinterStatus:
    def __init__(self, host: str, access_code: str, serial: str, port: int = 8883):
        self.host = host
        self.port = port
        self.serial = serial
        self._lock = threading.Lock()
        self._state: Dict[str, Any] = {}
        self._replies: Dict[str, Dict[str, Any]] = {}
        self._reply_event = threading.Event()
        self._stop = threading.Event()
        self.connected = False

        self._client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2,
                                   client_id="platesentry-%d" % (time.time() % 100000), protocol=mqtt.MQTTv311)
        self._client.username_pw_set("bblp", access_code)
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE  # the printer uses a self-signed certificate
        self._client.tls_set_context(ctx)
        self._client.on_connect = self._on_connect
        self._client.on_disconnect = self._on_disconnect
        self._client.on_message = self._on_message
        self._client.reconnect_delay_set(2, 60)

    @property
    def _report_topic(self) -> str:
        return "device/%s/report" % self.serial

    @property
    def _request_topic(self) -> str:
        return "device/%s/request" % self.serial

    def start(self) -> None:
        self._client.connect_async(self.host, self.port, keepalive=60)
        self._client.loop_start()
        threading.Thread(target=self._refresh_loop, name="mqtt-refresh", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()
        self._client.loop_stop()
        self._client.disconnect()

    def _on_connect(self, client, userdata, flags, reason_code, properties):
        if reason_code.is_failure:
            log.error("MQTT connection refused: %s (check access code and serial number)", reason_code)
            return
        self.connected = True
        log.info("Printer MQTT connected")
        client.subscribe(self._report_topic)
        # Bambu printers mostly send only changed fields; ask for the full state once.
        self.request_full_status()

    def _on_disconnect(self, client, userdata, flags, reason_code, properties):
        if self.connected:
            log.warning("MQTT disconnected: %s", reason_code)
        self.connected = False

    def _on_message(self, client, userdata, msg):
        try:
            payload = json.loads(msg.payload)
        except ValueError:
            return
        data = payload.get("print")
        if not isinstance(data, dict):
            return
        cmd = data.get("command")
        if cmd and cmd != "push_status":
            # Reply to a command we sent (e.g. pause -> err_code)
            with self._lock:
                self._replies[str(data.get("sequence_id"))] = data
            self._reply_event.set()
            return
        with self._lock:
            self._state.update(data)

    def _publish(self, obj: Dict[str, Any]) -> None:
        self._client.publish(self._request_topic, json.dumps(obj))

    def request_full_status(self) -> None:
        self._publish({"pushing": {"sequence_id": "0", "command": "pushall"}})

    def _refresh_loop(self) -> None:
        # Incremental reports often omit the layer number; refresh the full state
        # every 5 minutes (more often is discouraged on P1/A1 printers).
        while not self._stop.wait(300):
            if self.connected:
                self.request_full_status()

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            s = self._state
            stage = _int_or_none(s.get("stg_cur"))
            lights = s.get("lights_report") or []
            chamber_light = next((l.get("mode") for l in lights if l.get("node") == "chamber_light"), None)
            return {
                "state": s.get("gcode_state", "UNKNOWN"),
                "stage": stage,
                "stage_name": stage_name(stage),
                "percent": _int_or_none(s.get("mc_percent")),
                "layer": _int_or_none(s.get("layer_num")),
                "total_layers": _int_or_none(s.get("total_layer_num")),
                "job": s.get("subtask_name"),
                "gcode_file": s.get("gcode_file"),
                "file_prepare_percent": _int_or_none(s.get("gcode_file_prepare_percent")),
                "remaining_min": _int_or_none(s.get("mc_remaining_time")),
                "chamber_light": chamber_light,
            }

    def pause(self, timeout: float = 8.0) -> Tuple[bool, str]:
        """Sends a pause command and returns (success, message)."""
        seq = str(int(time.time() * 1000) % 1000000000)
        log.warning("Pausing print")
        self._reply_event.clear()
        self._publish({"print": {"sequence_id": seq, "command": "pause", "param": ""}})
        end = time.time() + timeout
        while time.time() < end:
            with self._lock:
                reply = self._replies.pop(seq, None)
                state = self._state.get("gcode_state")
            if reply is not None:
                err = reply.get("err_code")
                if err or str(reply.get("result", "")).lower() == "fail":
                    msg = "The printer rejected the pause command (code 0x%08X)" % int(err or 0)
                    if err:
                        msg += ". Printers in cloud mode do not accept pause from third-party apps."
                    log.warning(msg)
                    return False, msg
            if state == "PAUSE":
                return True, "Print paused"
            self._reply_event.wait(0.5)
            self._reply_event.clear()
        return False, "The printer did not pause within %d s" % timeout
