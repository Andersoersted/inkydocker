"""Build the generic SD image. No mounts, root privileges or private settings needed."""

import hashlib
from pathlib import Path
import struct
import subprocess
import tempfile

from backend.services import pi_setup as pi

BASE_SHA256 = "90ecad90745ae6eaaed5d3ae1641496ad076d77a9117a752ed98afbbd6ad92d4"


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build(base):
    if checksum(base) != BASE_SHA256:
        raise ValueError("Raspberry Pi OS Lite checksum mismatch")
    if not pi.ASSETS.is_dir():
        raise ValueError("Build the Pi setup bundle before building the image")

    with tempfile.TemporaryDirectory() as work:
        image = Path(work) / "pi.img"
        with image.open("wb") as output:
            subprocess.run(["xz", "-dc", base], check=True, stdout=output)
        with image.open("rb") as source:
            mbr = source.read(512)
        if mbr[510:] != b"\x55\xaa" or mbr[450] not in (0x0B, 0x0C):
            raise ValueError("Expected Raspberry Pi OS with a FAT32 boot partition")
        boot = f"{image}@@{struct.unpack_from('<I', mbr, 454)[0] * 512}"
        script = pi.boot_script("vendor-data", {
            "INKY_HUB_URL": "", "INKY_PAIRING_TOKEN": "", "INKY_AUTO_ADOPT": "true",
            "INKY_FRIENDLY_NAME": "", "INKY_DISABLE_UNATTENDED_UPDATES": "false",
        }, "", "", "DK").encode()
        # Leave Imager's user-data, network-config and the Linux partition intact.
        subprocess.run(["mcopy", "-i", boot, "-", "::vendor-data"], input=script, check=True)
        if subprocess.check_output(["mtype", "-i", boot, "::vendor-data"]) != script:
            raise RuntimeError("The SD card boot file did not verify")
        with pi.IMAGE.open("wb") as output:
            subprocess.run(["xz", "-1", "-T2", "-c", image], check=True, stdout=output)
    subprocess.run(["xz", "-t", pi.IMAGE], check=True)
    digest = checksum(pi.IMAGE)
    pi.CHECKSUM.write_text(f"{digest}  {pi.IMAGE.name}\n")
    print(f"Verified SD image {pi.IMAGE.name} {pi.IMAGE.stat().st_size} bytes SHA256 {digest}", flush=True)


if __name__ == "__main__":
    build(Path("base.img.xz"))
