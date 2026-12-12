"""Package the tested Pi checkout without including any hub settings or credentials."""

from pathlib import Path
import subprocess
import tempfile
from urllib.request import urlopen

from backend.services import pi_setup as pi


def build():
    with urlopen(pi.INSTALLER_URL, timeout=30) as response:
        installer = pi.checked_installer(response.read())
    pi.ASSETS.mkdir(exist_ok=True)
    (pi.ASSETS / "install.sh").write_text(installer)
    with tempfile.TemporaryDirectory() as repo:
        def git(*args):
            return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

        git("init", "--quiet", "--bare", "-b", "main")
        git("fetch", "--quiet", "https://github.com/Andersoersted/rpiinky.git", pi.PI_REVISION)
        git("update-ref", "refs/heads/main", pi.PI_REVISION)
        requirements = git("show", "main:requirements.txt").splitlines()
        if f"inky=={pi.INKY_VERSION}" not in requirements:
            raise RuntimeError("Incorrect Pimoroni version in Pi requirements")
        bundle = str(pi.ASSETS / "rpiinky.bundle")
        git("bundle", "create", bundle, "main")
        git("bundle", "verify", bundle)
    pi.installer_payload()
    print(f"Packaged rpiinky {pi.PI_REVISION} with Pimoroni Inky {pi.INKY_VERSION}")


if __name__ == "__main__":
    build()
