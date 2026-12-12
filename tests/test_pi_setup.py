"""Regression checks for the SD image, download filenames and first-boot installer."""

import hashlib
import shutil
import subprocess

import pytest
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric import x25519
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from backend.services import pi_setup as pi


def test_setup_command_and_cloud_init_download(client, tmp_path, monkeypatch):
    # Installer and release come from the same origin and have a fixed digest.
    monkeypatch.setattr(pi, "ASSETS", tmp_path / "missing")
    info = client.get("/api/v1/devices/setup-info")
    assert info.cache_control.no_store
    details = info.get_json()
    assert details["inky_version"] == pi.INKY_VERSION
    cmd = details["install_command"]
    assert pi.INSTALLER_URL in cmd and pi.INSTALLER_SHA256 in cmd
    assert "main/install.sh" not in cmd
    subprocess.run(["bash", "-n"], input=cmd, text=True, check=True)

    result = client.post("/api/v1/devices/setup-bundle", json={
        "format": "cloud-init", "hub_url": "https://hub.local", "friendly_name": "Family's $(false) frame",
        "wifi_ssid": "Home Wi-Fi", "wifi_password": "x'y$z",
    })
    assert result.cache_control.no_store
    assert result.mimetype == "application/octet-stream"  # browsers must not append .txt
    assert result.headers["Content-Disposition"] == 'attachment; filename="vendor-data"'
    script = result.get_data(as_text=True)
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)
    assert "After=cloud-final.service" in script
    assert pi.INSTALLER_SHA256 in script and pi.INSTALLER_URL in script
    assert "apt-daily-upgrade.timer" not in script
    assert "INKY_DEFER_REBOOT=1" in script
    assert script.index("sha256sum") < script.index("INKY_DEFER_REBOOT") < script.index("rm -f /boot")
    assert script.endswith("reboot\n")


def test_setup_disallows_multiline_config_and_unsafe_urls(client):
    for fields in ({"friendly_name": "Room\nINKY_HUB_URL=http://other"},
                   {"hub_url": "file:///tmp/test"}, {"hub_url": "http://user:pass@hub.local"}):
        for fmt in ("cloud-init", "firstrun", "env"):
            result = client.post("/api/v1/devices/setup-bundle", json={"format": fmt, **fields})
            assert result.status_code == 400
    assert client.patch("/api/v1/settings", json={"hub_url": "https://a\nb.local"}).status_code == 400


def test_only_current_image_can_be_downloaded_and_resumed(client, tmp_path, monkeypatch):
    image = tmp_path / "test.img.xz"
    digest = tmp_path / "test.img.xz.sha256"
    monkeypatch.setattr(pi, "IMAGE", image)
    monkeypatch.setattr(pi, "CHECKSUM", digest)
    url = "/api/v1/devices/setup-image/test.img.xz"
    assert client.get(url).status_code == 404
    assert client.get("/api/v1/devices/setup-info").get_json()["pi_image"] is None
    image.write_bytes(b"test SD image")
    sha = hashlib.sha256(image.read_bytes()).hexdigest()
    digest.write_text(f"{sha}  {image.name}\n")
    release = client.get("/api/v1/devices/setup-info").get_json()["pi_image"]
    assert release == {"name": image.name, "size": image.stat().st_size, "sha256": sha}
    result = client.get(url, headers={"Range": "bytes=5-6"})
    assert result.status_code == 206 and result.data == b"SD"
    assert result.get_etag()[0] == sha
    assert "attachment" in result.headers["Content-Disposition"]
    assert client.get("/api/v1/devices/setup-image/old.img.xz").status_code == 404
    assert client.get("/api/v1/devices/setup-image/install.sh").status_code == 404


def test_only_verified_artifacts_are_served(client, tmp_path, monkeypatch):
    pi.verify_release()
    assert {"rpiinky-arm64.tar.gz", "rpiinky-armhf.tar.gz"} <= pi.FILES.keys()
    for name, expected in pi.FILES.items():
        response = client.get("/device/v1/release/" + name)
        assert response.status_code == 200 and response.get_etag()[0] == expected
        assert hashlib.sha256(response.data).hexdigest() == expected
        assert client.get("/device/v1/release/" + name, headers={"Range":"bytes=0-3"}).data == response.data[:4]
    assert client.get("/device/v1/release/private.key").status_code == 404
    shutil.copytree(pi.ASSETS, tmp_path / "bad")
    monkeypatch.setattr(pi, "ASSETS", tmp_path / "bad")
    (pi.ASSETS / "rpiinky-armhf.tar.gz").write_bytes(b"corrupt")
    with pytest.raises(RuntimeError, match="Incorrect packaged release"):
        pi.verify_release()


@pytest.mark.parametrize("filename,exception", [
    ("manifest.sig", InvalidSignature),
    ("release.pem", ValueError),
])
def test_release_requires_a_valid_ed25519_signature(tmp_path, monkeypatch, filename, exception):
    shutil.copytree(pi.ASSETS, tmp_path / "release")
    monkeypatch.setattr(pi, "ASSETS", tmp_path / "release")
    if filename == "manifest.sig":
        replacement = bytes(64)
    else:
        key = x25519.X25519PrivateKey.generate().public_key()
        replacement = key.public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo)
    (pi.ASSETS / filename).write_bytes(replacement)
    # Exercise signature verification even when every individual digest matches.
    monkeypatch.setitem(pi.FILES, filename, hashlib.sha256(replacement).hexdigest())
    with pytest.raises(exception):
        pi.verify_release()


def test_manual_and_ssh_render_same_release():
    args = {"INKY_HUB_URL":"https://demo.local/prefix", "INKY_PAIRING_TOKEN":"pair_" + "Z" * 43,
            "INKY_DISABLE_UNATTENDED_UPDATES":"false"}
    for script in [pi.install_command(args["INKY_HUB_URL"], args["INKY_PAIRING_TOKEN"]),
                   pi.boot_script("firstrun.sh", args, "", "", "DK")]:
        assert "https://demo.local/prefix/device/v1/release/install.sh" in script
        assert pi.INSTALLER_SHA256 in script
        assert "main/install.sh" not in script
        subprocess.run(["bash", "-n"], input=script, text=True, check=True)
