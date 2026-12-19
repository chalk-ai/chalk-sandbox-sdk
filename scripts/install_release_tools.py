"""Install pinned wheel build tools on the macOS or Linux runner before building."""

import hashlib
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

# Digests cover the upstream archives, before extraction.
PROTOC = {
    "osx-universal_binary": "c06b6c5527c9b11a30a9c103400ee59eb6882f1766ea786fe4bdbb7f55ee5e6f",
    "linux-x86_64": "f853e691868d0557425ea290bf7ba6384eef2fa9b04c323afab49a770ba9da80",
    "linux-aarch_64": "9eae1f20f70cccc912d1c318c3929b86aebf5afd4b0f32c196ef682c222ed5ae",
}
MATURIN = {
    "x86_64": "804add817bf3b8a3760324ace2e2c39c345f7a99b3ace1296aeed1abc3a1d8c4",
    "aarch64": "7b7321340805f90d65f138ba8831c789b706086153f1cfb97d915c5ac6ad6c4d",
}


def download(url: str, sha256: str, archive: Path) -> None:
    # With an output file curl can discard a partial response before retrying.
    subprocess.run(
        [
            "curl",
            "-fsSL",
            "--connect-timeout",
            "10",
            "--max-time",
            "60",
            "--retry",
            "3",
            "--retry-all-errors",
            "--retry-max-time",
            "240",
            "--output",
            str(archive),
            url,
        ],
        check=True,
    )
    actual = hashlib.sha256(archive.read_bytes()).hexdigest()
    if actual != sha256:
        raise ValueError(f"SHA-256 mismatch for {url}: expected {sha256}, got {actual}")


def install(destination: Path, system: str, arch: str) -> None:
    if system == "Darwin":
        protoc = "osx-universal_binary"
    elif system == "Linux" and arch in MATURIN:
        protoc = "linux-aarch_64" if arch == "aarch64" else "linux-x86_64"
    else:
        raise ValueError(f"Unsupported build host: {system} {arch}")

    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "protoc.zip"
        download(
            f"https://github.com/protocolbuffers/protobuf/releases/download/v25.3/protoc-25.3-{protoc}.zip",
            PROTOC[protoc],
            archive,
        )
        subprocess.run(["unzip", "-oq", archive, "-d", destination], check=True)
        if system == "Linux":
            archive = Path(tmp) / "maturin.tar.gz"
            download(
                f"https://github.com/PyO3/maturin/releases/download/v1.16.0/maturin-{arch}-unknown-linux-musl.tar.gz",
                MATURIN[arch],
                archive,
            )
            subprocess.run(
                ["tar", "-xzf", archive, "-C", destination / "bin", "maturin"],
                check=True,
            )


if __name__ == "__main__":
    install(Path(sys.argv[1]), platform.system(), platform.machine())
