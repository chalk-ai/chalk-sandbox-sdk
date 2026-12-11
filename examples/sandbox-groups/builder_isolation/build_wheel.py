#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["pip"]
# ///
"""Build the staged package from a mounted ChalkFS handoff with PyPI access.

The temporary build directory is removed on exit. The wheel remains on the
mount for the builder to commit; the demo controller deletes the volume.
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# Build in scratch so only the wheel crosses the shared-volume boundary.
# Pip isolates build dependencies by default for this pyproject.toml project.
mount = Path(sys.argv[1])
with tempfile.TemporaryDirectory() as scratch:
    source = Path(scratch) / "source"
    shutil.copytree(mount / "source", source)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "--isolated",
            "--disable-pip-version-check",
            "wheel",
            "--no-deps",
            "--index-url",
            "https://pypi.org/simple",
            "--wheel-dir",
            str(mount / "dist"),
            str(source),
        ],
        check=True,
    )
