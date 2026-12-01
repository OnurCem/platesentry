"""Development helper: a fake printer camera (and optionally a fake Ollama).

Serves a JPEG file over the A1/P1 camera protocol (TLS, port 6000 by default),
so the web UI and the camera code can be worked on without a printer.

  python tools/fake_printer.py --image frame.jpg
  python tools/fake_printer.py --image frame.jpg --ollama-port 11435

Then point a config at it, e.g.:
  {"printer_ip": "127.0.0.1", "access_code": "12345678", "camera": "jpeg",
   "ollama_url": "http://127.0.0.1:11435"}

Requires openssl (to create a throwaway TLS certificate).
"""

import argparse
import itertools
import json
import os
import socket
import ssl
import struct
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

VERDICTS = [  # observation fields, as the detector's schema asks for them
    {"description": "A white block on the plate.", "solid_part_on_plate": True, "loose_tangled_strands": False},
    {"description": "Glare on the plate.", "solid_part_on_plate": False, "loose_tangled_strands": False},
    {"description": "Loose strands next to the part.", "solid_part_on_plate": True, "loose_tangled_strands": True},
]


def make_cert() -> ssl.SSLContext:
    d = tempfile.mkdtemp(prefix="fake-printer-")
    cert, key = os.path.join(d, "cert.pem"), os.path.join(d, "key.pem")
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", key, "-out", cert,
                    "-days", "1", "-subj", "/CN=fake-printer"], check=True, capture_output=True)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(cert, key)
    return ctx


def serve_camera(port: int, jpeg: bytes, access_code: str, fps: float) -> None:
    ctx = make_cert()
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
    srv.listen()
    print("Fake camera on 127.0.0.1:%d (access code %s)" % (port, access_code), flush=True)

    def client(conn: socket.socket) -> None:
        try:
            with ctx.wrap_socket(conn, server_side=True) as c:
                auth = c.recv(80)
                if auth[48:48 + len(access_code)] != access_code.encode():
                    print("camera: wrong access code", flush=True)
                    return
                print("camera: client connected", flush=True)
                while True:
                    c.sendall(struct.pack("<IIII", len(jpeg), 0, 1, 0) + jpeg)
                    time.sleep(1.0 / fps)
        except OSError:
            print("camera: client disconnected", flush=True)

    while True:
        conn, _ = srv.accept()
        threading.Thread(target=client, args=(conn,), daemon=True).start()


def serve_ollama(port: int) -> None:
    cycle = itertools.cycle(VERDICTS)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            body = json.dumps({"response": json.dumps(next(cycle))}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    print("Fake Ollama on http://127.0.0.1:%d (cycles ok / uncertain / failure)" % port, flush=True)
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True, help="JPEG file to stream")
    ap.add_argument("--port", type=int, default=6000)
    ap.add_argument("--access-code", default="12345678")
    ap.add_argument("--fps", type=float, default=1.0)
    ap.add_argument("--ollama-port", type=int, help="also run a fake Ollama on this port")
    args = ap.parse_args()
    with open(args.image, "rb") as f:
        jpeg = f.read()
    if args.ollama_port:
        threading.Thread(target=serve_ollama, args=(args.ollama_port,), daemon=True).start()
    try:
        serve_camera(args.port, jpeg, args.access_code, args.fps)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
