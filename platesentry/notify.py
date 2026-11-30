"""Notifications: macOS Notification Center and, optionally, ntfy (free phone push)."""

import logging
import subprocess
import sys
import urllib.request
from typing import Optional

log = logging.getLogger(__name__)


def _applescript_str(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


class Notifier:
    def __init__(self, ntfy_topic: str = "", ntfy_server: str = "https://ntfy.sh"):
        self.ntfy_topic = (ntfy_topic or "").strip()
        self.ntfy_server = ntfy_server.rstrip("/")

    def send(self, title: str, message: str, image: Optional[bytes] = None, urgent: bool = False) -> None:
        log.info("NOTIFY: %s - %s", title, message)
        if sys.platform == "darwin":
            self._macos(title, message, urgent)
        if self.ntfy_topic:
            self._ntfy(title, message, image, urgent)

    @staticmethod
    def _macos(title: str, message: str, urgent: bool) -> None:
        script = "display notification %s with title %s sound name %s" % (
            _applescript_str(message), _applescript_str(title), _applescript_str("Sosumi" if urgent else "Glass"))
        try:
            subprocess.run(["osascript", "-e", script], check=False, timeout=10)
        except Exception as exc:
            log.debug("macOS notification failed: %s", exc)

    def _ntfy(self, title: str, message: str, image: Optional[bytes], urgent: bool) -> None:
        url = "%s/%s" % (self.ntfy_server, self.ntfy_topic)
        headers = {"Title": title.encode("utf-8"), "Priority": "urgent" if urgent else "default",
                   "Tags": "warning" if urgent else "printer"}
        try:
            if image:
                headers["Filename"] = "frame.jpg"
                headers["Message"] = message.encode("utf-8")
                req = urllib.request.Request(url, data=image, headers=headers, method="PUT")
            else:
                req = urllib.request.Request(url, data=message.encode("utf-8"), headers=headers, method="POST")
            urllib.request.urlopen(req, timeout=20).close()
        except Exception as exc:
            log.warning("ntfy notification failed: %s", exc)
