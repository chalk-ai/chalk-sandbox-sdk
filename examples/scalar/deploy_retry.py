#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["chalkcompute>=2.11.1"]
# ///

"""Deploy a function used to exercise queue retries."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from tempfile import gettempdir

import chalkcompute


@chalkcompute.function(
    name=os.environ.get("CHALK_E2E_FUNCTION_NAME", "ex-retry"),
    # Retries share the temporary filesystem of this single replica, even
    # when different Python workers execute the attempts.
    max_replicas=1,
    retries=1,
)
def retry_once(token: str) -> str:
    """Fail the first attempt for each token and succeed on its retry."""
    marker = (
        Path(gettempdir()) / f"chalk-retry-{hashlib.sha256(token.encode()).hexdigest()}"
    )
    try:
        marker.touch(exist_ok=False)
    except FileExistsError:
        marker.unlink()
        return f"{token}:attempt-2"
    raise RuntimeError(f"intentional first failure for {token}")
