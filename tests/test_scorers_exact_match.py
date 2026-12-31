"""Tests for ``chalkcompute.scorers.exact_match``."""

from __future__ import annotations

import inspect
import itertools

import pytest

from chalkcompute import ScaleFromZeroRequestPolicy, scorers
from chalkcompute._evaluation import EvaluationScorerResult

pytestmark = pytest.mark.usefixtures("no_deploy")


def _score(scorer, output: str | None, expected: str | None) -> EvaluationScorerResult:
    return scorer._func(output=output, expected=expected)


def test_scores_one_for_the_same_text_and_zero_otherwise() -> None:
    scorer = scorers.exact_match()

    assert _score(scorer, "Paris", "Paris") == EvaluationScorerResult(
        score=1.0, metadata={"matched": True}
    )
    assert _score(scorer, "Paris", "Lyon") == EvaluationScorerResult(
        score=0.0, metadata={"matched": False}
    )


def test_deploys_under_a_default_name_with_the_declared_columns() -> None:
    scorer = scorers.exact_match(inputs=("answer", "gold"))

    assert scorer._explicit_name == "exact-match"
    assert list(inspect.signature(scorer._func).parameters) == ["answer", "gold"]
    assert scorers.exact_match(name="answer-match")._explicit_name == "answer-match"


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({}, (0, 1, 1)),
        ({"target_queue_depth": 4}, (0, 1, 4)),
        ({"min_replicas": 1}, (1, 1, None)),
        ({"max_replicas": 1}, (1, 1, None)),
        ({"max_replicas": 3}, (1, 3, None)),
        ({"min_replicas": 0, "max_replicas": 4}, (0, 4, None)),
        ({"gpu": "nvidia-t4:1", "target_gpu_utilization_percentage": 75}, (1, 1, None)),
    ],
)
def test_scorer_replica_defaults(options, expected) -> None:
    scorer = scorers.exact_match(**options)

    assert (
        scorer._min_replicas,
        scorer._max_replicas,
        scorer._target_queue_depth,
    ) == expected


def test_scorer_with_hold_still_requests_async_queue_activation() -> None:
    # HOLD serves synchronous traffic. The platform rejects HOLD plus a queue
    # trigger, so an incompatible override cannot silently strand an Eval call.
    scorer = scorers.exact_match(
        scale_from_zero_request_policy=ScaleFromZeroRequestPolicy.HOLD
    )

    assert scorer._scale_from_zero_request_policy is ScaleFromZeroRequestPolicy.HOLD
    assert scorer._target_queue_depth == 1


def test_strips_by_default_and_can_fold_case_or_whitespace() -> None:
    assert _score(scorers.exact_match(), " Paris ", "Paris").score == 1.0
    assert _score(scorers.exact_match(strip=False), " Paris ", "Paris").score == 0.0
    assert _score(scorers.exact_match(), "paris", "Paris").score == 0.0
    assert (
        _score(scorers.exact_match(case_insensitive=True), "paris", "Paris").score
        == 1.0
    )

    collapsing = scorers.exact_match(normalize_whitespace=True)
    assert _score(collapsing, "a  b\n c", "a b c").score == 1.0
    assert _score(scorers.exact_match(), "a  b\n c", "a b c").score == 0.0


def test_missing_and_empty_columns_do_not_fail_the_row() -> None:
    scorer = scorers.exact_match()

    assert _score(scorer, "", "").score == 1.0
    assert _score(scorer, None, None).score == 1.0
    assert _score(scorer, None, "Paris").score == 0.0


def test_rejects_inputs_that_are_not_a_pair() -> None:
    with pytest.raises(ValueError, match="candidate column"):
        scorers.exact_match(inputs=("output",))
    with pytest.raises(ValueError, match="candidate column"):
        scorers.exact_match(inputs=("output", "expected", "extra"))


def test_default_exact_match_source_on_app_volume(monkeypatch):
    from pathlib import Path

    from chalkcompute._function import _cleanup_temp_files
    from chalkcompute._function_deployment import _source_trees

    monkeypatch.setenv("CHALK_FUNCTION_STRIP_SOURCE", "0")
    scorer = scorers.exact_match()
    try:
        image = scorer._build_deploy_image()
        location = scorer._source_location
        assert location is not None
        assert location.column_number == 1
        mounts, trees = _source_trees(image)
        mount = next(m for m in mounts if m.mount_path == "/app")
        manifest = trees[mount.tree_digest].source_manifest()
        assert location.path in {f"/app/{f['path']}" for f in manifest["files"]}
        file = next(f for f in image.lazy_local_files if f.dest == location.path)
        source = Path(file.src).read_text()
        assert source.splitlines()[location.line_number - 1].startswith(
            f"def {scorer._func.__name__}("
        )
        namespace = {}
        exec(compile(source, location.path, "exec"), namespace)
        for pair in [(" a ", "a"), ("A", "a"), (None, "")]:
            assert namespace[scorer._func.__name__](*pair) == _score(scorer, *pair)
    finally:
        _cleanup_temp_files(scorer._temp_files)


@pytest.mark.parametrize(
    "options", [{"strip": False}, {"inputs": ("a", "b")}, {"min_replicas": 1}]
)
def test_custom_exact_match_has_compilation_source(monkeypatch, options):
    from chalkcompute._function import _cleanup_temp_files

    monkeypatch.setenv("CHALK_FUNCTION_STRIP_SOURCE", "0")
    scorer = scorers.exact_match(**options)
    try:
        scorer._build_deploy_image()
        assert scorer._source_location is not None
    finally:
        _cleanup_temp_files(scorer._temp_files)


@pytest.mark.parametrize(
    ("case_insensitive", "strip", "normalize_whitespace"),
    itertools.product((False, True), repeat=3),
)
@pytest.mark.parametrize("inputs", [("output", "expected"), ("answer", "gold")])
def test_generated_source_matches_factory_options(
    case_insensitive, strip, normalize_whitespace, inputs
):
    scorer = scorers.exact_match(
        inputs=inputs,
        case_insensitive=case_insensitive,
        strip=strip,
        normalize_whitespace=normalize_whitespace,
    )
    source = scorer._func.__chalk_compilation_source__
    namespace = {}
    exec(compile(source, "<scorer>", "exec"), namespace)
    for pair in [
        (" Paris ", "Paris"),
        ("Straße", "STRASSE"),
        ("a  b\n c", "a b c"),
        (None, ""),
        ("Paris", "Lyon"),
    ]:
        columns = dict(zip(inputs, pair))
        assert namespace[scorer._func.__name__](**columns) == scorer._func(**columns)


def test_generated_source_keeps_each_factory_configuration_separate():
    scorers_to_compare = [
        scorers.exact_match(case_insensitive=False),
        scorers.exact_match(case_insensitive=True),
    ]
    for scorer in scorers_to_compare:
        namespace = {}
        exec(scorer._func.__chalk_compilation_source__, namespace)
        assert namespace[scorer._func.__name__]("A", "a") == _score(scorer, "A", "a")


def test_generated_source_avoids_image_module_collision_and_is_cleaned_up(
    monkeypatch, tmp_path
):
    from pathlib import Path

    from chalkcompute import Image
    from chalkcompute._function import _cleanup_temp_files

    monkeypatch.setenv("CHALK_FUNCTION_STRIP_SOURCE", "0")
    existing = tmp_path / "_chalk_scorer.py"
    existing.write_text("EXISTING_MODULE = True\n")
    scorer = scorers.exact_match(
        image=Image.debian_slim().add_local_file(str(existing), "/app/_chalk_scorer.py")
    )
    try:
        image = scorer._build_deploy_image()
        assert scorer._source_location is not None
        assert scorer._source_location.path == "/app/_chalk_scorer_2.py"
        generated = next(
            f for f in image.lazy_local_files if f.dest == scorer._source_location.path
        )
        generated_path = Path(generated.src)
        assert generated.src in scorer._temp_files
        assert generated_path.exists()
    finally:
        _cleanup_temp_files(scorer._temp_files)
    assert not generated_path.exists()
    assert existing.exists()
