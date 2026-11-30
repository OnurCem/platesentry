"""Local web UI (Python standard library only)."""

import json
import logging
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

log = logging.getLogger(__name__)

PAGE_PATH = os.path.join(os.path.dirname(__file__), "web_ui.html")
ALERT_NAME = re.compile(r"^[\w.-]+\.jpg$")
BOUNDARY = "platesentryframe"


def make_handler(monitor: Any):
    class Handler(BaseHTTPRequestHandler):
        server_version = "platesentry"

        def log_message(self, fmt, *args):
            log.debug("web: " + fmt, *args)

        def _send(self, code: int, body: bytes, ctype: str, cache: bool = False) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            if not cache:
                self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj: Any, code: int = 200) -> None:
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/":
                with open(PAGE_PATH, "rb") as f:
                    self._send(200, f.read(), "text/html; charset=utf-8")
            elif path == "/api/state":
                self._json(monitor.state())
            elif path == "/frame.jpg":
                frame, _ = monitor.camera.latest()
                if frame:
                    self._send(200, frame, "image/jpeg")
                else:
                    self._send(503, b"no frame yet", "text/plain")
            elif path == "/reference.png":
                img = monitor.reference_image()
                if img:
                    self._send(200, img, "image/png")
                else:
                    self._send(404, b"no reference", "text/plain")
            elif path == "/stream.mjpg":
                self._stream()
            elif path.startswith("/alerts/"):
                name = path[len("/alerts/"):]
                full = os.path.join(monitor.alerts_dir, name)
                if ALERT_NAME.match(name) and os.path.isfile(full):
                    with open(full, "rb") as f:
                        self._send(200, f.read(), "image/jpeg", cache=True)
                else:
                    self._send(404, b"not found", "text/plain")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            # Requiring JSON blocks simple cross-site form posts from other web pages.
            if not self.headers.get("Content-Type", "").startswith("application/json"):
                return self._json({"error": "JSON expected"}, 415)
            length = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except ValueError:
                return self._json({"error": "invalid JSON"}, 400)

            if self.path == "/api/pause":
                ok, msg = monitor.pause_print()
                if ok:
                    return self._json({"ok": True, "message": msg})
                return self._json({"error": msg}, 409)
            if self.path == "/api/monitoring":
                monitor.set_enabled(bool(body.get("enabled")))
                return self._json({"ok": True, "monitoring": monitor.enabled})
            self._json({"error": "not found"}, 404)

        def _stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=" + BOUNDARY)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last_ts = 0.0
            try:
                while not monitor.stop_event.is_set():
                    frame, ts = monitor.camera.latest()
                    if frame and ts != last_ts:
                        last_ts = ts
                        self.wfile.write(("--%s\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n"
                                          % (BOUNDARY, len(frame))).encode())
                        self.wfile.write(frame)
                        self.wfile.write(b"\r\n")
                        self.wfile.flush()
                    time.sleep(0.3)
            except (BrokenPipeError, ConnectionResetError):
                pass

    return Handler


def start_web(monitor: Any, host: str, port: int) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), make_handler(monitor))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, name="web", daemon=True).start()
    log.info("Web UI: http://%s:%d", "localhost" if host in ("127.0.0.1", "0.0.0.0") else host, port)
    if host not in ("127.0.0.1", "localhost", "::1"):
        log.warning("The web UI is reachable from the network and has no password")
    return server
