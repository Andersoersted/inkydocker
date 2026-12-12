"""Use an in-memory encrypted SSH connection. No privileged command is executed."""

import base64
import hashlib
import socket
from threading import Event, Thread

import paramiko
import pytest

from backend.services import pi_ssh


class TestServer(paramiko.ServerInterface):
    __test__ = False

    def __init__(self):
        self.command = None
        self.login = None
        self.started = Event()

    def check_auth_password(self, username, password):
        self.login = username
        if password == "demo-login":
            return paramiko.AUTH_SUCCESSFUL
        return paramiko.AUTH_FAILED

    def check_channel_request(self, kind, chanid):
        return paramiko.OPEN_SUCCEEDED

    def check_channel_exec_request(self, channel, command):
        self.command = command
        self.started.set()
        return True


@pytest.mark.parametrize("scenario", ["sudo", "passwordless", "changed", "bad-login"])
def test_real_ssh_negotiation_without_a_real_pi(monkeypatch, scenario):
    left, right = socket.socketpair()
    key = paramiko.RSAKey.generate(2048)
    expected = "SHA256:" + base64.b64encode(hashlib.sha256(key.asbytes()).digest()).decode().rstrip("=")
    user = TestServer()
    transport = paramiko.Transport(right)
    transport.add_server_key(key)
    transport.start_server(event=Event(), server=user)
    monkeypatch.setattr(socket, "create_connection", lambda *args, **kw: left)
    received = []

    def serve():
        channel = transport.accept(5)
        if not channel or not user.started.wait(timeout=5):
            return
        channel.settimeout(4)
        if scenario == "sudo":
            channel.sendall(b"INKY_PASSWORD")
            received.append(channel.recv(100))
        channel.sendall(b"INKY_READY\n")
        data = bytearray()
        while part := channel.recv(8192):
            data.extend(part)
        received.append(bytes(data))
        channel.send_exit_status(0)

    worker = Thread(target=serve, daemon=True)
    worker.start()
    fingerprint = "SHA256:other" if scenario == "changed" else expected
    password = "incorrect" if scenario == "bad-login" else "demo-login"
    script = "#!/bin/bash\n" + "# dummy\n" * 8000
    args = ("192.168.10.1", fingerprint, "frame", password, script)
    try:
        if scenario in ("changed", "bad-login"):
            with pytest.raises(pi_ssh.SetupError):
                pi_ssh.install(*args)
            assert user.command is None
            if scenario == "changed":
                assert user.login is None
        else:
            pi_ssh.install(*args)
            assert received[-1] == script.encode()
            assert password.encode() not in user.command
            assert hashlib.sha256(script.encode()).hexdigest().encode() in user.command
            if scenario == "sudo":
                assert received[0] == b"demo-login\n"
    finally:
        transport.close()
        worker.join(timeout=6)
