from pathlib import Path


def read_image_marker() -> str:
    return Path("/opt/function-benchmark").read_text().strip()
