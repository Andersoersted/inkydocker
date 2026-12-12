"""Build both Pi releases off-device, sign outside Docker and pin the hub's downloads."""
import argparse
import base64
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
PI = HERE.parent / "rpiinky"
NODE = HERE.parent / "inky-node"
OUT = HERE / "backend/pi"
ARCH = {"arm64": "aarch64-unknown-linux-gnu", "armhf": "arm-unknown-linux-gnueabihf"}
COMMON = ("requirements.txt", "sync_dependencies.py", "display_worker.py")
LOCK = HERE / "backend/services/pi_release.json"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_wheels(cache):
    cache.mkdir(parents=True, exist_ok=True)
    wheels = {}
    for line in (PI / "requirements.txt").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        name, version = line.split()[0].split("==")
        hashes = set(re.findall(r"sha256:([a-f0-9]{64})", line))
        with urlopen(f"https://pypi.org/pypi/{name}/{version}/json", timeout=30) as resp:
            urls = {file["filename"]: file["url"] for file in json.load(resp)["urls"]
                    if file["digests"]["sha256"] in hashes and file["filename"].endswith(".whl")}
        if name == "gpiod":
            for cp in ("cp311", "cp313"):
                for abi in ("armv6l", "armv7l"):
                    fn = f"gpiod-{version}-{cp}-{cp}-linux_{abi}.whl"
                    urls[fn] = f"https://www.piwheels.org/simple/gpiod/{fn}"
        found = set()
        for filename, url in urls.items():
            dest = cache / filename
            if not dest.is_file():
                with urlopen(url, timeout=60) as resp:
                    data = resp.read()
                if digest(data) not in hashes:
                    raise RuntimeError(f"Unverified wheel: {filename}")
                dest.write_bytes(data)
            data = dest.read_bytes()
            if digest(data) not in hashes:
                raise RuntimeError(f"Corrupt wheel: {filename}")
            found.add(digest(data))
            wheels[filename] = data
        if found != hashes:
            raise RuntimeError(f"Missing wheel for {name}")
    return wheels


def archive(binary, arch, wheels):
    files = {f: (PI / f).read_bytes() for f in COMMON}
    files["bin/rpiinky"] = binary
    for name, data in wheels.items():
        if name.endswith("-any.whl") or ("aarch64" in name) == (arch == "arm64"):
            files["wheels/" + name] = data
    blob = io.BytesIO()
    with gzip.GzipFile(fileobj=blob, mode="wb", mtime=0) as zipped:
        with tarfile.open(fileobj=zipped, mode="w") as tar:
            for name, data in sorted(files.items()):
                entry = tarfile.TarInfo(name)
                entry.size = len(data)
                entry.mode = 0o755 if name.startswith("bin/") else 0o644
                tar.addfile(entry, io.BytesIO(data))
    return blob.getvalue()


def build(args):
    with tempfile.TemporaryDirectory(dir=HERE / "backend") as tmp:
        work = Path(tmp)
        wheels = read_wheels(args.wheels)
        sources = [PI / f for f in (*COMMON, "pi_update.py", "Cargo.toml", "Cargo.lock", "protocol/Cargo.toml")]
        sources += [f for folder in ("src", "templates", "protocol/src") for f in (PI / folder).rglob("*") if f.is_file()]
        fingerprint = digest(b"".join(str(f.relative_to(PI)).encode() + b"\0" + f.read_bytes() for f in sorted(sources)))
        driver = re.search(r"^inky==([^ ]+)", (PI / "requirements.txt").read_text(), re.M)[1]
        data = {"source_sha256": fingerprint, "worker": 1, "protocol": 1, "driver": driver,
                "requirements": digest((PI / "requirements.txt").read_bytes()), "binaries": {}, "archives": {}}
        for arch, target in ARCH.items():
            if not args.skip_compile:
                subprocess.run(["cargo", "zigbuild", "--locked", "--release", "--target", target + ".2.36",
                                "--target-dir", args.target_dir], check=True, cwd=PI)
            binary = (args.target_dir / target / "release/rpiinky").read_bytes()
            if binary[:4] != b"\x7fELF" or int.from_bytes(binary[18:20], "little") != {"armhf": 40, "arm64": 183}[arch]:
                raise RuntimeError(f"Wrong executable for {arch}")
            data["binaries"][arch] = digest(binary)
            content = archive(binary, arch, wheels)
            data["archives"][arch] = digest(content)
            (work / f"rpiinky-{arch}.tar.gz").write_bytes(content)
        manifest = work / "manifest.json"
        manifest.write_text(json.dumps(data, sort_keys=True) + "\n")
        revision = digest(manifest.read_bytes())
        key = args.signing_key
        if not key.exists():
            key.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
            with key.open("xb") as f:
                os.fchmod(f.fileno(), 0o600)
                subprocess.run(["openssl", "genpkey", "-algorithm", "ED25519"], stdout=f, check=True)
        if key.stat().st_mode & 0o077:
            raise RuntimeError("Make the signing key private (chmod 600)")
        pub = subprocess.check_output(["openssl", "pkey", "-in", key, "-pubout"])
        subprocess.run(["openssl", "pkeyutl", "-sign", "-rawin", "-inkey", key, "-in", manifest,
                        "-out", work / "manifest.sig"], check=True)
        (work / "release.pem").write_bytes(pub)
        subprocess.run(["openssl", "pkeyutl", "-verify", "-rawin", "-inkey", work / "release.pem", "-pubin",
                        "-in", manifest, "-sigfile", work / "manifest.sig"], check=True)
        helper = (PI / "pi_update.py").read_bytes()
        (work / "manager.py").write_bytes(helper)
        installer = (NODE / "install.sh").read_text().replace("@MANIFEST@", revision).replace(
            "@PUBLIC_KEY@", base64.b64encode(pub).decode()).replace("@HELPER_SHA@", digest(helper))
        (work / "install.sh").write_text(installer)
        subprocess.run(["bash", "-n", work / "install.sh"], check=True)
        metadata = {p.name: digest(p.read_bytes()) for p in sorted(work.iterdir())}
        OUT.mkdir(exist_ok=True)
        for f in work.iterdir():
            os.replace(f, OUT / f.name)
        LOCK.write_text(json.dumps({"driver": driver, "files": metadata}, indent=2) + "\n")
        for f in ("Cargo.toml", "src/lib.rs"):
            dest = HERE / "vendor/inky-protocol" / f
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(PI / "protocol" / f, dest)
        print(f"Packaged armhf + arm64 release {revision}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-dir", type=Path, default=PI / "target")
    parser.add_argument("--wheels", type=Path, default=PI / "target/wheels")
    parser.add_argument("--skip-compile", action="store_true", help="Package existing cross-builds")
    parser.add_argument("--signing-key", type=Path, default=Path.home()/".local/share/rpiinky/release.key")
    args = parser.parse_args()
    args.target_dir = args.target_dir.resolve()
    build(args)
