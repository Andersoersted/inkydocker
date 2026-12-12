"""Regression checks for the SD image, download filenames and first-boot installer."""

import base64
import hashlib
import subprocess

from backend.services import pi_setup as pi


def test_setup_command_and_cloud_init_download(client, tmp_path, monkeypatch):
    # Local non-Docker installs use a digest-checked fallback from the same commit.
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
        "format": "cloud-init", "friendly_name": "Family's $(false) frame",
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


def test_packaged_setup_contains_checked_installer_and_bundle(client, tmp_path, monkeypatch):
    monkeypatch.setattr(pi, "ASSETS", tmp_path)
    installer = f"RPIINKY_REVISION={pi.PI_REVISION}\nINKY_VERSION={pi.INKY_VERSION}\n".encode()
    monkeypatch.setattr(pi, "INSTALLER_SHA256", hashlib.sha256(installer).hexdigest())
    (tmp_path / "install.sh").write_bytes(installer)
    bundle = f"# v2 git bundle\n{pi.PI_REVISION} refs/heads/main\n".encode() + b"\0fixture"
    (tmp_path / "rpiinky.bundle").write_bytes(bundle)
    for fmt in ("firstrun", "cloud-init"):
        result = client.post("/api/v1/devices/setup-bundle", json={"format": fmt})
        script = result.get_data(as_text=True)
        assert base64.encodebytes(bundle).decode() in script
        assert hashlib.sha256(bundle).hexdigest() in script
        assert installer.decode() in script
        assert "curl " not in script
        subprocess.run(["bash", "-n"], input=script, text=True, check=True)
