import socket
import ssl
import struct
import threading
import time
import unittest

from platesentry.camera import PrinterCamera, auth_packet

from .helpers import JPEG_FAKE, self_signed_cert, tempdir


class AuthPacketTest(unittest.TestCase):
    def test_layout(self):
        pkt = auth_packet("bblp", "12345678")
        self.assertEqual(len(pkt), 80)
        self.assertEqual(struct.unpack("<IIII", pkt[:16]), (0x40, 0x3000, 0, 0))
        self.assertEqual(pkt[16:20], b"bblp")
        self.assertEqual(pkt[48:56], b"12345678")


@unittest.skipUnless(self_signed_cert(tempdir()), "openssl not available")
class JpegStreamTest(unittest.TestCase):
    def setUp(self):
        cert, key = self_signed_cert(tempdir())
        self.ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        self.ctx.load_cert_chain(cert, key)
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen()
        self.port = self.sock.getsockname()[1]
        self.auth = None
        threading.Thread(target=self.serve, daemon=True).start()

    def tearDown(self):
        self.sock.close()

    def serve(self):
        try:
            conn, _ = self.sock.accept()
            with self.ctx.wrap_socket(conn, server_side=True) as c:
                self.auth = c.recv(80)
                for _ in range(3):
                    c.sendall(struct.pack("<IIII", len(JPEG_FAKE), 0, 1, 0) + JPEG_FAKE)
                    time.sleep(0.05)
                time.sleep(1)
        except OSError:
            pass

    def test_receives_frames(self):
        cam = PrinterCamera("127.0.0.1", "12345678", mode="jpeg", port=self.port, timeout=5)
        cam.start()
        frame = None
        for _ in range(50):
            frame, _ = cam.latest()
            if frame:
                break
            time.sleep(0.1)
        cam.stop()
        self.assertEqual(frame, JPEG_FAKE)
        self.assertEqual(self.auth, auth_packet("bblp", "12345678"))


if __name__ == "__main__":
    unittest.main()
