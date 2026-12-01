#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Copy the adjacent package fixture to the publisher's mounted ChalkFS volume.

The mount must be writable and have no source or dist directories yet. The
publisher commits the staged files; the demo controller deletes the volume.
"""

import shutil
import sys
from pathlib import Path

mount = Path(sys.argv[1])
shutil.copytree(Path(__file__).resolve().parent / "source", mount / "source")
(mount / "dist").mkdir()
