"""Name sanitization and validation for images and workloads."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence

from chalkcompute._chalk_identity import OIDCTokenFile
from chalkcompute._secret import Secret

_DNS_LABEL_RE = re.compile(r"^[a-z]([a-z0-9-]{0,61}[a-z0-9])?$")

# Exclusive bound: a DNS label must be shorter than this (RFC 1123 caps it at 63).
MAX_DNS_LABEL = 64


def validate_registered_name(name: str) -> None:
    """Validate one function or class name. Dots separate class methods."""
    if not isinstance(name, str):
        raise TypeError("Registered names must be strings")
    if not name.isidentifier() and not re.fullmatch(
        r"[A-Za-z_][A-Za-z0-9_]*(?:-+[A-Za-z0-9_]+)+", name
    ):
        raise ValueError(
            f"Invalid registered name {name!r}. Use a Python identifier or a hyphenated alias."
        )


def distinct_function_label(name: str, environment_id: str | None) -> str:
    """Build a deterministic alternate for servers that require a group name."""
    suffix = hashlib.sha256(name.encode()).hexdigest()[:8]
    budget = 63 - (len(environment_id) + 1 if environment_id else 0)
    limit = budget - len(suffix) - 1
    if limit < 1:
        raise ValueError("Environment ID is too long for a function hostname")
    try:
        prefix = sanitize_dns_label(name, limit)
    except ValueError:
        prefix = "fn"[:limit]
    return f"{prefix}-{suffix}"


def validate_dns_label(name: str, environment_id: str | None = None) -> None:
    """Validate that ``name`` is a well-formed DNS label.

    Must be 1–63 chars, lowercase letters/digits/hyphens only, starting with a
    letter and ending alphanumeric. When ``environment_id`` is given, also check
    that the derived ``<environment_id>-<name>`` routable hostname stays under
    ``MAX_DNS_LABEL`` chars (over it, a function deploys but fails to route).

    Parameters
    ----------
    name
        Name to validate.
    environment_id
        Deploy target; when set, ``<environment_id>-<name>`` length is checked.

    Raises
    ------
    ValueError
        If ``name`` isn't a valid DNS label, or the derived label is too long.
    """
    if not _DNS_LABEL_RE.match(name):
        raise ValueError(
            f"Invalid name {name!r}: must be a valid DNS label "
            "(lowercase letters, digits, and hyphens only, 1-63 chars, "
            "must start with a letter and end with an alphanumeric character)."
        )
    if not environment_id:
        return
    label = f"{environment_id}-{name}"
    if len(label) >= MAX_DNS_LABEL:
        budget = MAX_DNS_LABEL - len(environment_id) - 2
        raise ValueError(
            f"Function name {name!r} is too long: with the {environment_id!r} "
            f"environment prefix its routable hostname is {len(label)} chars; a DNS "
            f"label must be under {MAX_DNS_LABEL} chars. Shorten the name to at most "
            f"{budget} characters."
        )


def sanitize_dns_label(name: str, max_length: int = 63) -> str:
    """Sanitize a string into a valid DNS label.

    Lowercases all characters, replaces underscores and dots with hyphens,
    strips characters that aren't alphanumeric or hyphens, collapses
    consecutive hyphens, strips leading/trailing hyphens, and truncates
    to ``max_length``.

    Parameters
    ----------
    name
        Raw name to sanitize.
    max_length
        Maximum length of the returned label.

    Returns
    -------
    str
        A valid DNS label.

    Raises
    ------
    ValueError
        If the sanitized result is empty or starts with a digit.
    """
    name = name.lower()
    name = name.replace("_", "-").replace(".", "-")
    name = re.sub(r"[^a-z0-9-]", "", name)
    name = re.sub(r"-{2,}", "-", name)
    name = name.strip("-")
    name = name[:max_length].rstrip("-")
    if not name or not name[0].isalpha():
        raise ValueError(
            f"Cannot create a valid DNS label from {name!r}: "
            "the name must contain at least one letter and not start with a digit."
        )
    return name


def validate_exec_command(method: str, command: object, args: Sequence[object]) -> None:
    """Validate an exec-style ``command`` and ``args`` before any RPC.

    ``method`` is the user-facing name (e.g. ``"Sandbox.exec"``) used in the
    error message. A list or tuple passed as the command gets a hint to pass
    the command and its args as separate strings.
    """
    short = method.rsplit(".", 1)[-1]
    if isinstance(command, (list, tuple)):
        raise TypeError(
            f"{method}() takes the command and its args as separate "
            f'strings: {short}("echo", "hello"), not {short}(["echo", "hello"])'
        )
    if not isinstance(command, str):
        raise TypeError(
            f"{method}() command must be a str, got {type(command).__name__}"
        )
    for arg in args:
        if not isinstance(arg, str):
            raise TypeError(
                f"{method}() args must be str, got {type(arg).__name__}: {arg!r}"
            )


def stdin_bytes(method: str, data: object) -> bytes:
    """Return stdin ``data`` as bytes, UTF-8 encoding a ``str``.

    ``method`` is the user-facing name (e.g. ``"write_stdin"``) used in the
    error message for anything that is not str or bytes-like.
    """
    if isinstance(data, str):
        return data.encode("utf-8")
    if isinstance(data, (bytearray, memoryview)):
        return bytes(data)
    if not isinstance(data, bytes):
        raise TypeError(
            f"{method}() data must be str or bytes, got {type(data).__name__}"
        )
    return data


def validate_env(env: Mapping[str, str] | None) -> None:
    """Validate that an ``env`` mapping has non-empty string keys and string values.

    Every consumer that accepts ``env`` (functions, classes, containers,
    scaling groups, sandboxes, images) ultimately serializes it into a proto
    ``map<string, string>`` (``envVars`` / per-exec ``env``). A non-string
    value — most commonly ``None`` from ``os.getenv("X")`` when ``X`` is unset
    — serializes to JSON ``null`` and is rejected server-side with an opaque
    ``invalid value for string field value: null`` error. Catch it here so the
    failure surfaces client-side, naming the offending key and the usual cause.

    Parameters
    ----------
    env
        The mapping to validate. ``None`` and empty mappings are accepted.

    Raises
    ------
    ValueError
        If a key is not a non-empty string.
    TypeError
        If a value is not a string.
    """
    if not env:
        return
    for k in env:
        if not isinstance(k, str) or not k:
            raise ValueError(f"env keys must be non-empty strings, got {k!r}")
    secret_keys = [k for k, v in env.items() if isinstance(v, Secret)]
    if secret_keys:
        raise TypeError(
            f"Secret values are not supported in this env mapping: {secret_keys!r}. "
        )
    token_file_keys = [k for k, v in env.items() if isinstance(v, OIDCTokenFile)]
    if token_file_keys:
        raise TypeError(
            f"OIDCTokenFile values are not supported in this env mapping: "
            f"{token_file_keys!r}. They are only supported in the env of a Sandbox "
            'created with chalk_identity=ChalkIdentity(mode="sandbox"); image '
            "env, per-exec env and other workloads cannot carry them."
        )
    bad = {k: v for k, v in env.items() if not isinstance(v, str)}
    if bad:
        offenders = ", ".join(
            f"{k!r}: {type(v).__name__}" for k, v in sorted(bad.items())
        )
        raise TypeError(
            "env values must be strings; got non-string for "
            f"{{{offenders}}}. A common cause is passing os.getenv('X') for an "
            "unset variable (which returns None) — set the variable, supply a "
            "string default, or pass it as a Secret instead."
        )


def normalize_image_name(name: str) -> str:
    """Return a canonical name:tag for a published image.

    Names use lowercase repository paths. Tags are case-sensitive and default
    to latest.
    """
    repository, separator, version = name.strip().partition(":")
    if not separator:
        version = "latest"
    if (
        not 1 <= len(repository) <= 128
        or not 1 <= len(version) <= 128
        or re.fullmatch(r"[a-z0-9][a-z0-9._-]*(/[a-z0-9][a-z0-9._-]*)*", repository)
        is None
        or re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", version) is None
    ):
        raise ValueError(
            "Use a lowercase image name with an optional :tag, e.g. analytics/runtime:v1"
        )
    return f"{repository}:{version}"
