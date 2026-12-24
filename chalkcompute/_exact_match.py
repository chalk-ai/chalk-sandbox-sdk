"""Self-contained source shipped for the default exact-match scorer."""

from typing import Any

from chalkcompute import EvaluationScorerResult


def _text(value: Any) -> str:
    """A missing column reads as empty rather than failing the row."""
    return "" if value is None else str(value)


def _normalized(
    value: Any,
    *,
    case_insensitive: bool = False,
    strip: bool = True,
    normalize_whitespace: bool = False,
) -> str:
    text = _text(value)
    if normalize_whitespace:
        text = " ".join(text.split())
    elif strip:
        text = text.strip()
    return text.casefold() if case_insensitive else text


def _compare(
    output: str,
    expected: str,
    case_insensitive: bool,
    strip: bool,
    normalize_whitespace: bool,
) -> EvaluationScorerResult:
    left = _normalized(
        output,
        case_insensitive=case_insensitive,
        strip=strip,
        normalize_whitespace=normalize_whitespace,
    )
    right = _normalized(
        expected,
        case_insensitive=case_insensitive,
        strip=strip,
        normalize_whitespace=normalize_whitespace,
    )
    matched = left == right
    return EvaluationScorerResult(
        score=1.0 if matched else 0.0, metadata={"matched": matched}
    )


def exact_match(output: str, expected: str) -> EvaluationScorerResult:
    return _compare(output, expected, False, True, False)
