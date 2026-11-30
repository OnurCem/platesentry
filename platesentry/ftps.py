"""Read-only access to the printer's storage over implicit FTPS (port 990).

The printer opens a separate data connection for listings and downloads (passive
mode, ports around 2024-2030 on a P1S), so a firewall between this computer and
the printer must allow those ports as well.
"""

import ftplib
import logging
import posixpath
import ssl
from typing import List, Optional

log = logging.getLogger(__name__)


class _ImplicitFTPS(ftplib.FTP_TLS):
    """Implicit TLS: the control connection is encrypted from the start, and the
    data connection must reuse the control connection's TLS session."""

    def __init__(self, context: ssl.SSLContext):
        super().__init__(context=context)
        self._sock = None

    @property
    def sock(self):
        return self._sock

    @sock.setter
    def sock(self, value):
        if value is not None and not isinstance(value, ssl.SSLSocket):
            value = self.context.wrap_socket(value, server_hostname=self.host)
        self._sock = value

    def ntransfercmd(self, cmd, rest=None):
        conn, size = ftplib.FTP.ntransfercmd(self, cmd, rest)
        if self._prot_p:
            conn = self.context.wrap_socket(conn, server_hostname=self.host, session=self.sock.session)
        return conn, size


def _normalize(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())


def match_job_file(candidates: List[str], job_name: str, gcode_file: str = "") -> Optional[str]:
    """Picks the 3MF that belongs to a job from a list of remote paths."""
    wanted = []
    if gcode_file and gcode_file.lower().endswith(".3mf"):
        wanted.append(posixpath.basename(gcode_file))
    if job_name:
        wanted += [job_name + ".gcode.3mf", job_name + ".3mf"]
    for w in wanted:
        for c in candidates:
            if posixpath.basename(c) == w:
                return c
    if job_name:  # file names are sometimes altered (spaces, punctuation)
        key = _normalize(job_name)
        for c in candidates:
            if key and _normalize(posixpath.basename(c)).startswith(key):
                return c
    return None


class PrinterFiles:
    def __init__(self, host: str, access_code: str, port: int = 990, timeout: float = 20.0):
        self.host = host
        self.port = port
        self.access_code = access_code
        self.timeout = timeout

    def _connect(self) -> _ImplicitFTPS:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE  # the printer uses a self-signed certificate
        ftp = _ImplicitFTPS(ctx)
        ftp.connect(self.host, self.port, timeout=self.timeout)
        ftp.login("bblp", self.access_code)
        ftp.prot_p()
        return ftp

    @staticmethod
    def _nlst(ftp: ftplib.FTP, path: str) -> List[str]:
        try:
            names = ftp.nlst(path)
        except ftplib.error_perm:
            return []
        return [n if n.startswith("/") else posixpath.join(path, n) for n in names]

    def list_dir(self, path: str = "/") -> List[str]:
        ftp = self._connect()
        try:
            return self._nlst(ftp, path)
        finally:
            ftp.close()

    def list_projects(self) -> List[str]:
        """All 3MF files in the storage root and in /cache (where cloud prints go)."""
        ftp = self._connect()
        try:
            found: List[str] = []
            for d in ("/", "/cache"):
                found += [n for n in self._nlst(ftp, d) if n.lower().endswith(".3mf")]
            return found
        finally:
            ftp.close()

    def find_job_file(self, job_name: str, gcode_file: str = "") -> Optional[str]:
        return match_job_file(self.list_projects(), job_name, gcode_file)

    def download(self, remote: str, local: str) -> None:
        ftp = self._connect()
        try:
            with open(local, "wb") as f:
                ftp.retrbinary("RETR " + remote, f.write)
        finally:
            ftp.close()
