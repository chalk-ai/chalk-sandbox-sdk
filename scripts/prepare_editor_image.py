"""Prepare the function editor build context and print its GAR tag."""

import hashlib
from pathlib import Path
import re
import sys

from scripts.verify_release_wheel import select_wheel


def extract_driver(source: str) -> bytes:
    # Match the frontend's String.raw template without evaluating TypeScript.
    if 'const EDITOR_SANDBOX_BASE_IMAGE = "python:3.14-slim-trixie";' not in source:
        raise ValueError("Unexpected function editor base image")
    if 'const DEPLOY_DRIVER_PATH = "/opt/chalk/deploy_driver.py";' not in source:
        raise ValueError("Unexpected function editor driver path")
    drivers = re.findall(
        r"^const DEPLOY_DRIVER_SOURCE = String\.raw`([^`]+)`;$", source, re.M
    )
    if len(drivers) != 1 or "${" in drivers[0]:
        raise ValueError("Expected a single literal function editor driver")
    return drivers[0].encode("utf-8")


def prepare_image(source: Path, context: Path) -> str:
    wheel = select_wheel(context, "3.14", "manylinux_2_28_x86_64")
    version = wheel.name.split("-")[1]
    driver = extract_driver(source.read_text(encoding="utf-8"))
    # Keep this contract in sync with functionEditorTag in chalk-private.
    tag = f"py314-slim-trixie-{version}-{hashlib.sha256(driver).hexdigest()}"
    if not re.fullmatch(r"[a-zA-Z0-9_.-]{1,128}", tag):
        raise ValueError("Invalid function editor image tag")
    (context / "deploy_driver.py").write_bytes(driver)
    return tag


if __name__ == "__main__":
    print(prepare_image(Path(sys.argv[1]), Path(sys.argv[2])))
