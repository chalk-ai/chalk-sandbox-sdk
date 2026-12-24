"""Generated compilation source follows the actual closure and helper code."""

from __future__ import annotations

from typing import Any

from chalkcompute._evaluation import EvaluationScorerResult
from chalkcompute._scorer_source import scorer_compilation_source


def _helper(value: str) -> bool:
    return value.startswith("changed-helper")


def _make_body(prefix: str):
    def compare(**columns: Any) -> EvaluationScorerResult:
        matched = _helper(prefix + columns["output"])
        return EvaluationScorerResult(
            score=float(matched), metadata={"matched": matched}
        )

    return compare


_WRAPPER = (
    "def scorer(output: str) -> __chalk_result__:\n"
    "    return __chalk_body__(output=output)\n"
)


def test_extracts_real_helper_source_and_captured_values():
    body = _make_body("changed-")
    source = scorer_compilation_source(_WRAPPER, body)
    assert source is not None
    assert "def _helper(" in source
    assert "startswith('changed-helper')" in source
    namespace = {}
    exec(source, namespace)
    for value in ["helper", "other"]:
        assert namespace["scorer"](value) == body(output=value)


def test_unsupported_capture_keeps_python_deployment():
    state = {"matched": True}

    def compare(**columns: Any) -> EvaluationScorerResult:
        return EvaluationScorerResult(score=float(state["matched"]))

    assert scorer_compilation_source(_WRAPPER, compare) is None


def test_missing_source_keeps_python_deployment():
    namespace = {"EvaluationScorerResult": EvaluationScorerResult}
    exec("def compare(**columns): return EvaluationScorerResult(score=1.0)", namespace)
    assert scorer_compilation_source(_WRAPPER, namespace["compare"]) is None
