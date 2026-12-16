import json
from pathlib import Path
import re
from unittest.mock import Mock

import pytest
import yaml

from e2etests._ci_resources import SCOPED_NAME_RE
from e2etests.function.benchmarks import deploy


def test_pairs_reuse_only_the_image(monkeypatch, tmp_path: Path) -> None:
    names: list[str] = []
    commands: list[str] = []
    functions: list[Mock] = []

    def create(probe, *, name, image):
        assert probe is deploy.read_image_marker
        step = image.to_proto().steps[0].step
        assert step.field == "run_commands"
        command = step.value.commands[0]
        nonce = re.search(r"[a-f0-9]{32}", command)
        assert nonce is not None
        assert "uuid.uuid4()" in command
        names.append(name)
        commands.append(command)
        fn = Mock()
        fn.remote.return_value = f"{nonce.group()} {'a' * 32}"
        functions.append(fn)
        return fn

    monkeypatch.setattr(deploy, "RemoteFunction", create)
    times = iter([0, 10, 12, 20, 25, 26, 30, 42, 43, 50, 54, 55])
    monkeypatch.setattr(deploy, "perf_counter", lambda: next(times))
    output = tmp_path / "results.json"
    monkeypatch.setenv("CHALK_BENCHMARK_PYPERF_OUTPUT", str(output))
    deploy.cli(["--trials", "2"])

    assert len(set(names)) == 4
    assert all(SCOPED_NAME_RE.fullmatch(name) for name in names)
    assert commands[0] == commands[1] != commands[2] == commands[3]
    for fn in functions:
        fn.deploy.assert_called_once_with()
        fn.remote.assert_called_once_with()
        fn.delete.assert_called_once_with()
    records = json.loads(output.read_text())["benchmarks"]
    status = records.pop()["metadata"]
    assert status["request_type"] == "function-deploy"
    assert status["benchmark_error_count"] == 0
    assert all(record["metadata"]["unit"] == "second" for record in records)
    assert {r["metadata"]["name"]: r["runs"][0]["values"] for r in records} == {
        "cold-deploy": [10, 12],
        "cold-first-call": [2, 1],
        "cold-deploy-to-response": [12, 13],
        "warm-deploy": [5, 4],
        "warm-first-call": [1, 1],
        "warm-deploy-to-response": [6, 5],
    }


@pytest.mark.parametrize("failure", ["deploy", "remote", "wrong image", "rebuilt"])
def test_failure_keeps_verified_samples_and_cleans_up(
    monkeypatch, tmp_path: Path, failure: str
) -> None:
    nonce = "a" * 32
    monkeypatch.setattr(deploy, "uuid", Mock(uuid4=Mock(return_value=Mock(hex=nonce))))
    cold, warm = Mock(), Mock()
    cold.remote.return_value = f"{nonce} {'b' * 32}"
    if failure == "wrong image":
        warm.remote.return_value = f"{'d' * 32} {'b' * 32}"
    elif failure == "rebuilt":
        warm.remote.return_value = f"{nonce} {'c' * 32}"
    else:
        getattr(warm, failure).side_effect = RuntimeError(failure)
    monkeypatch.setattr(deploy, "RemoteFunction", Mock(side_effect=[cold, warm]))
    output = tmp_path / "failed.json"
    with pytest.raises(
        deploy.BenchmarkFailure, match=f"warm trial 1 failed: .*{failure}"
    ):
        deploy.cli(["--trials", "1", "--output", str(output)])

    cold.delete.assert_called_once_with()
    warm.delete.assert_called_once_with()
    records = json.loads(output.read_text())["benchmarks"]
    assert records.pop()["metadata"]["benchmark_error_count"] == 1
    assert [r["metadata"]["name"] for r in records] == [
        "cold-deploy",
        "cold-first-call",
        "cold-deploy-to-response",
    ]


def test_requires_positive_trial_count() -> None:
    with pytest.raises(SystemExit):
        deploy.cli(["--trials", "0"])


def test_scheduled_deploy_metrics_reach_dashboard() -> None:
    root = Path(__file__).parents[1]
    directory = root / "e2etests/function/benchmarks"
    pipeline = yaml.safe_load((root / ".buildkite/sandbox-benchmark.yml").read_text())
    (step,) = (s for s in pipeline["steps"] if "Function deployment" in s["label"])
    assert set(step["matrix"]) == {"staging/ftqa", "meta-ci"}
    assert (
        'e2etests/function/benchmarks/justfile deploy "{{matrix}}"' in step["command"]
    )
    recipe = (directory / "justfile").read_text()
    assert f"--case {deploy.CASE}" in recipe
    assert "python -m e2etests.function.benchmarks.deploy" in recipe

    dashboard = json.loads(
        (directory / "grafana/function-deploy-benchmarks.json").read_text()
    )
    (environment,) = dashboard["templating"]["list"]
    assert environment["name"] == "environment"
    assert "Function Deployment Benchmarks ($environment)" in recipe
    assert "Function Deployment Benchmarks (%)" in environment["query"]
    charts = []
    for panel in dashboard["panels"]:
        for target in panel["targets"]:
            assert target["datasource"]["uid"] == "benchmark-pg"
            sql = target["rawSql"]
            assert f"case_name = '{deploy.CASE}'" in sql
            assert "${environment:sqlstring}" in sql
            assert "$__timeFilter(created_at)" in sql
            assert "benchmark-status" in sql
            if panel["type"] == "timeseries":
                assert "batch_id" in sql
                charts.append(sql)
    for phase in ("deploy", "first-call", "deploy-to-response"):
        assert any(
            f"'cold-{phase}'" in sql and f"'warm-{phase}'" in sql for sql in charts
        )
