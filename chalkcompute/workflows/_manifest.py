"""The manifest a deploy ships with a workflow's source, naming the module to import.

The deploy writes it and the worker reads it, so the server needs no part in it.
Every group mounts ``RUNTIME_DIR``, which holds the manifest and, for dev builds of
chalkcompute, the wheel to run instead of an installed release.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass

RUNTIME_DIR = "/__chalk_workflow"
MANIFEST_PATH = f"{RUNTIME_DIR}/workflow.json"


@dataclass(frozen=True)
class Manifest:
    module: str
    """Dotted name of the module that defines the workflow."""

    path: str
    """Directory to put on ``sys.path`` before importing ``module``."""


def write_manifest(manifest: Manifest) -> str:
    """Write ``manifest`` to a local file to upload, and return its path."""
    directory = tempfile.mkdtemp(prefix="chalkcompute-workflow-")
    path = os.path.join(directory, os.path.basename(MANIFEST_PATH))
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"module": manifest.module, "path": manifest.path}, f)
    return path


def read_manifest(path: str) -> Manifest:
    """Read a manifest, raising ``ValueError`` with the reason it can't be used."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        raise ValueError(f"{path} doesn't exist") from None
    except (OSError, ValueError) as e:
        raise ValueError(f"{path} can't be read: {e}") from None
    if (
        not isinstance(data, dict)
        or not isinstance(data.get("module"), str)
        or not isinstance(data.get("path"), str)
        or not data["module"]
    ):
        raise ValueError(
            f'{path} must be a JSON object such as {{"module": "pipelines.nightly", '
            + f'"path": "/app"}}, got {data!r}'
        )
    return Manifest(module=data["module"], path=data["path"])
