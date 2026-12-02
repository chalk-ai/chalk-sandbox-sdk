#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Report the size and SHA-256 of the expected wheel on the ChalkFS handoff.

The publisher inspects the reloaded mount after the builder commits. The
inspection reads bytes without extracting, installing, or modifying the wheel.
"""

import hashlib
import json
import os
import stat
import sys

# Open relative to the mounted directories and reject symlinks at each step.
# The builder can change directory entries anywhere on the shared ref.
mount, wheel = sys.argv[1:]
directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
limit = 1024 * 1024
mount_fd = os.open(mount, directory_flags)
try:
    dist_fd = os.open("dist", directory_flags, dir_fd=mount_fd)
    try:
        if os.listdir(dist_fd) != [wheel]:
            raise ValueError("Expected exactly one wheel with the fixture's filename")
        if not stat.S_ISREG(
            os.stat(wheel, dir_fd=dist_fd, follow_symlinks=False).st_mode
        ):
            raise ValueError("Expected the wheel path to be a regular file")
        fd = os.open(wheel, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dist_fd)
        with os.fdopen(fd, "rb") as artifact:
            info = os.fstat(artifact.fileno())
            if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= limit:
                raise ValueError("Expected a regular, nonempty wheel of at most 1 MiB")
            data = artifact.read(limit + 1)
            if len(data) != info.st_size:
                raise ValueError("Wheel size changed while reading")
    finally:
        os.close(dist_fd)
finally:
    os.close(mount_fd)
print(json.dumps({"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}))
