"""Built-in camera clients for Bambu Lab printers.

Two protocols exist, depending on the printer model:

* JPEG over TLS on port 6000 (A1, A1 mini, P1P, P1S). After a TLS handshake the
  client sends an 80-byte auth packet:
      <IIII 0x40, 0x3000, 0, 0> + username (32 bytes) + access code (32 bytes)
  and the printer then streams  [16-byte header][JPEG]  frames, where the first
  4 header bytes (little-endian) are the JPEG size.

* RTSPS on port 322 (X1 series, H2 series, P2S and newer). This needs "LAN Only
  Liveview" enabled on the printer and ffmpeg installed; frames are pulled with
  ffmpeg at about one per second.

Only the latest frame is kept in memory.
"""

import logging
import shutil
import socket
import ssl
import struct
import subprocess
import threading
import time
from typing import Optional, Tuple

log = logging.getLogger(__name__)

JPEG_START = b"\xff\xd8"
JPEG_END = b"\xff\xd9"
MAX_FRAME = 4 * 1024 * 1024
DEFAULT_PORTS = {"jpeg": 6000, "rtsp": 322}


def auth_packet(username: str, access_code: str) -> bytes:
    return (
        struct.pack("<IIII", 0x40, 0x3000, 0, 0)
        + username.encode("ascii").ljust(32, b"\0")
        + access_code.encode("ascii").ljust(32, b"\0")
    )


def _recv_exact(sock: ssl.SSLSocket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("camera connection closed")
        buf.extend(chunk)
    return bytes(buf)


def port_open(host: str, port: int, timeout: float = 3.0) -> bool:
    try:
        socket.create_connection((host, port), timeout=timeout).close()
        return True
    except OSError:
        return False


class PrinterCamera:
    """Keeps a background connection to the printer camera.

    mode: "auto" probes port 6000 (JPEG) and then 322 (RTSP) until one answers.
    """

    def __init__(self, host: str, access_code: str, mode: str = "auto", port: Optional[int] = None,
                 username: str = "bblp", timeout: float = 15.0):
        if mode not in ("auto", "jpeg", "rtsp"):
            raise ValueError("camera mode must be auto, jpeg or rtsp")
        self.host = host
        self.access_code = access_code
        self.mode = mode
        self.port = port
        self.username = username
        self.timeout = timeout
        self._lock = threading.Lock()
        self._frame: Optional[bytes] = None
        self._frame_time = 0.0
        self._stop = threading.Event()
        self._proc: Optional[subprocess.Popen] = None

    # --- public -----------------------------------------------------------------

    def start(self) -> None:
        threading.Thread(target=self._run, name="camera", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()
        proc = self._proc
        if proc and proc.poll() is None:
            proc.terminate()

    def latest(self) -> Tuple[Optional[bytes], float]:
        """Returns (jpeg, unix_time), or (None, 0) before the first frame."""
        with self._lock:
            return self._frame, self._frame_time

    # --- internals ----------------------------------------------------------------

    def _set_frame(self, data: bytes) -> None:
        with self._lock:
            self._frame = data
            self._frame_time = time.time()

    def _resolve_mode(self) -> Optional[str]:
        if self.mode != "auto":
            return self.mode
        if port_open(self.host, self.port or DEFAULT_PORTS["jpeg"]):
            return "jpeg"
        if port_open(self.host, self.port or DEFAULT_PORTS["rtsp"]):
            return "rtsp"
        return None

    def _run(self) -> None:
        backoff = 2.0
        while not self._stop.is_set():
            before = self._frame_time
            try:
                mode = self._resolve_mode()
                if mode is None:
                    raise ConnectionError("neither port 6000 (JPEG) nor 322 (RTSP) is reachable")
                if self.mode == "auto":
                    log.info("Camera protocol detected: %s", mode)
                    self.mode = mode
                if mode == "jpeg":
                    self._stream_jpeg()
                else:
                    self._stream_rtsp()
            except Exception as exc:  # network errors, printer off, ...
                if self._frame_time != before:
                    backoff = 2.0  # frames arrived on this connection: retry quickly
                log.warning("Camera error: %s (retrying in %.0f s)", exc, backoff)
            if self._stop.wait(backoff):
                break
            backoff = min(backoff * 2, 60.0)

    def _stream_jpeg(self) -> None:
        port = self.port or DEFAULT_PORTS["jpeg"]
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE  # the printer uses a self-signed certificate
        raw = socket.create_connection((self.host, port), timeout=self.timeout)
        with ctx.wrap_socket(raw, server_hostname=self.host) as sock:
            sock.settimeout(self.timeout)
            sock.sendall(auth_packet(self.username, self.access_code))
            log.info("Camera connected (%s:%d, JPEG)", self.host, port)
            while not self._stop.is_set():
                header = _recv_exact(sock, 16)
                size = struct.unpack("<I", header[:4])[0]
                if size == 0 or size > MAX_FRAME:
                    raise ConnectionError("invalid frame size %d (wrong access code?)" % size)
                data = _recv_exact(sock, size)
                if data.startswith(JPEG_START) and data.endswith(JPEG_END):
                    self._set_frame(data)

    def _stream_rtsp(self) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("this printer streams RTSP; install ffmpeg to use its camera")
        port = self.port or DEFAULT_PORTS["rtsp"]
        url = "rtsps://%s:%s@%s:%d/streaming/live/1" % (self.username, self.access_code, self.host, port)
        cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-rtsp_transport", "tcp", "-i", url,
               "-vf", "fps=1", "-q:v", "5", "-f", "image2pipe", "-vcodec", "mjpeg", "-"]
        log.info("Camera connecting (%s:%d, RTSP via ffmpeg)", self.host, port)
        self._proc = proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        buf = bytearray()
        try:
            while not self._stop.is_set():
                chunk = proc.stdout.read(65536) if proc.stdout else b""
                if not chunk:
                    err = proc.stderr.read().decode("utf-8", "replace").strip() if proc.stderr else ""
                    raise ConnectionError("ffmpeg stopped: %s" % (err.splitlines()[-1] if err else "no output"))
                buf.extend(chunk)
                while True:
                    start = buf.find(JPEG_START)
                    end = buf.find(JPEG_END, start + 2) if start >= 0 else -1
                    if start < 0 or end < 0:
                        if start > 0:
                            del buf[:start]
                        break
                    self._set_frame(bytes(buf[start:end + 2]))
                    del buf[:end + 2]
                if len(buf) > MAX_FRAME:
                    buf.clear()
        finally:
            if proc.poll() is None:
                proc.terminate()
