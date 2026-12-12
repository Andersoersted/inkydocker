"""Build an optional standalone ARM64 image pinned to a public HTTPS release origin."""

import argparse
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


def build(base, hub_url):
    hub_url = pi.validate_hub(hub_url).rstrip("/")
    if not hub_url.startswith("https://"):
        raise ValueError("Provide the HTTPS base URL that will serve the pinned release")
    pi.verify_release()
    if checksum(base) != BASE_SHA256:
        raise ValueError("Raspberry Pi OS Lite checksum mismatch")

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
            "INKY_HUB_URL": hub_url, "INKY_PAIRING_TOKEN": "",
            "INKY_DISABLE_UNATTENDED_UPDATES": "false",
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hub-url", required=True, help="HTTPS origin serving the signed Pi bundle")
    parser.add_argument("--base", type=Path, default=Path("base.img.xz"))
    args = parser.parse_args()
    build(args.base, args.hub_url)
