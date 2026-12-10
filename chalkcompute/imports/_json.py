"""JSON encoding shared by the loaders and ``insert_trajectory_trace``."""

from __future__ import annotations

import json
from datetime import date, datetime, time
from typing import Any
from uuid import UUID


def _default(value: Any) -> Any:
    # Vendor SDK exports hold datetimes and UUIDs. isoformat() gives the
    # RFC3339 "T"-separated form the server parses; str() would give a space.
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, UUID):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=_default)
