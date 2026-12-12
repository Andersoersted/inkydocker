"""One interactive SSH login to a user-selected Pi. No stored credentials or arbitrary commands."""

import base64
from contextlib import contextmanager
import hashlib
import hmac
from ipaddress import IPv4Address, IPv4Network
import re
import shlex
import socket
import time

import paramiko


class SetupError(ValueError):
    pass


PRIVATE = tuple(map(IPv4Network, ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")))


def resolve(host):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.-]{0,252}", host):
        raise SetupError("Enter the Pi hostname or LAN address, without a port or http://.")
    try:
        address = IPv4Address(socket.gethostbyname(host))
    except (OSError, UnicodeError):
        raise SetupError("Could not find that Pi. Try the IP address shown in your router’s device list.") from None
    if not any(address in network for network in PRIVATE):
        raise SetupError("Use the Pi’s private LAN address. For a remote Pi use the copyable command.")
    return str(address)


@contextmanager
def connection(host):
    ip = resolve(host)
    try:
        with socket.create_connection((ip, 22), timeout=7) as sock, paramiko.Transport(sock) as ssh:
            ssh.banner_timeout = 8
            ssh.auth_timeout = 12
            ssh.start_client(timeout=10)
            key = ssh.get_remote_server_key()
            digest = base64.b64encode(hashlib.sha256(key.asbytes()).digest()).decode().rstrip("=")
            yield ssh, {"address": ip, "fingerprint": f"SHA256:{digest}", "algorithm": key.get_name()}
    except paramiko.AuthenticationException:
        raise SetupError("Login failed. Check the username and password you set in Raspberry Pi Imager.") from None
    except (OSError, EOFError, paramiko.SSHException):
        raise SetupError("The hub could not connect. Check Wi-Fi and SSH, or use the copyable command.") from None


# Only the fixed bootstrap reaches the shell. The script arrives over stdin once
# sudo has authenticated. Never put a password or a pairing key on a command line.
BOOTSTRAP = """set -eu
command -v raspi-config >/dev/null
case "$(dpkg --print-architecture)" in arm64|armhf) ;; *) exit 1 ;; esac
umask 077
file=$(mktemp /run/inky-install.XXXXXXXX)
trap 'rm -f "$file"' EXIT
echo INKY_READY
cat > "$file"
echo "EXPECTED_SHA  $file" | sha256sum -c - >/dev/null
bash -n "$file"
systemd-run --no-block --collect --unit=inky-firstboot /bin/bash -c 'trap "rm -f $1" EXIT; /bin/bash "$1"' bash "$file"
trap - EXIT
"""
COMMAND = "sudo -k -S -p INKY_PASSWORD /bin/bash -c " + shlex.quote(BOOTSTRAP)


def _transfer(channel, password, script):
    channel.settimeout(20)
    channel.set_combine_stderr(True)
    channel.exec_command(COMMAND.replace("EXPECTED_SHA", hashlib.sha256(script.encode()).hexdigest()))
    deadline = time.monotonic() + 35
    sent_password = sent_script = False
    output = b""
    while time.monotonic() < deadline:
        if channel.recv_ready():
            output = (output + channel.recv(2048))[-4096:]
            if not sent_script and b"INKY_READY" in output:
                channel.sendall(script.encode())
                channel.shutdown_write()
                sent_script = True
            elif not sent_script and b"INKY_PASSWORD" in output:
                if sent_password:
                    raise SetupError("Administrator login failed. Check the Pi password and sudo access.")
                channel.sendall((password + "\n").encode())
                sent_password = True
                output = b""
        elif channel.exit_status_ready():
            if channel.recv_exit_status() == 0 and sent_script:
                return
            break
        else:
            time.sleep(0.05)
    raise SetupError("Could not start setup. Check for Raspberry Pi OS Bookworm or Trixie, sudo access or an installation already running.")


def install(host, fingerprint, username, password, script):
    if not re.fullmatch(r"[a-z_][a-z0-9_-]{0,31}", username):
        raise SetupError("Enter the username you set in Imager.")
    if not password or any(c in password for c in "\n\r\x00"):
        raise SetupError("Enter your Pi password.")
    with connection(host) as (ssh, identity):
        if not hmac.compare_digest(identity["fingerprint"].encode(), fingerprint.encode()):
            raise SetupError("The Pi’s identity changed. Check its address and verify the fingerprint again.")
        ssh.auth_password(username, password, fallback=False)
        with ssh.open_session(timeout=10) as channel:
            _transfer(channel, password, script)
