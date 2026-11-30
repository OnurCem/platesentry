import os
import shutil
import subprocess
import tempfile
import zipfile

# Smallest valid PNG (1x1, transparent)
PNG_1X1 = bytes.fromhex(
    "89504e470d0a1a0a0000000d4948445200000001000000010806000000"
    "1f15c4890000000d49444154789c6360000002000001e221bc330000000049454e44ae426082"
)
JPEG_FAKE = b"\xff\xd8\xff\xe0" + b"\x00" * 100 + b"\xff\xd9"


def make_3mf(path, plate=1, max_z=60.0, layers=300, objects=("Part A", "Part B")):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("Metadata/plate_%d.png" % plate, PNG_1X1)
        z.writestr("Metadata/plate_%d.gcode" % plate,
                   "; HEADER_BLOCK_START\n; total layer number: %d\n; max_z_height: %.2f\n"
                   "; HEADER_BLOCK_END\nG28\n" % (layers, max_z))
        objs = "".join('<object identify_id="%d" name="%s"/>' % (i, n) for i, n in enumerate(objects))
        z.writestr("Metadata/slice_info.config",
                   '<?xml version="1.0"?><config><plate><metadata key="index" value="%d"/>%s</plate></config>'
                   % (plate, objs))
    return path


def self_signed_cert(directory):
    """Creates a throwaway certificate with openssl; returns (cert, key) or None."""
    if not shutil.which("openssl"):
        return None
    cert, key = os.path.join(directory, "cert.pem"), os.path.join(directory, "key.pem")
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", key, "-out", cert,
                    "-days", "1", "-subj", "/CN=platesentry-test"], check=True, capture_output=True)
    return cert, key


def tempdir():
    return tempfile.mkdtemp(prefix="platesentry-test-")
