import os
from pathlib import Path
import shlex
import shutil
import subprocess

import pytest
import yaml


ROOT = Path(__file__).parents[1]


@pytest.mark.skipif(shutil.which("just") is None, reason="just is not installed")
def test_scheduled_recipes_share_runner() -> None:
    pipeline = yaml.safe_load((ROOT / ".buildkite/sandbox-benchmark.yml").read_text())
    jobs = set()
    for step in pipeline["steps"]:
        if "e2etests/benchmarks/justfile" not in step["command"]:
            continue
        matrix = step["matrix"]["setup"]
        for recipe in matrix["benchmark"]:
            for environment in matrix["environment"]:
                command = (
                    step["command"]
                    .replace("{{matrix.benchmark}}", recipe)
                    .replace("{{matrix.environment}}", environment)
                )
                args = shlex.split(command)
                assert args[:3] == [
                    "just",
                    "--justfile",
                    "e2etests/benchmarks/justfile",
                ]
                result = subprocess.run(
                    [*args[:3], "--dry-run", *args[3:]],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                invocation = shlex.split(result.stderr + result.stdout)
                assert invocation[:3] == [
                    ".buildkite/run-benchmark.sh",
                    "--environment",
                    environment,
                ]
                case = invocation[invocation.index("--case") + 1]
                assert (case, environment) not in jobs
                jobs.add((case, environment))
                if case == "function-deploy":
                    assert "Function Deployment Benchmarks" in invocation
                    assert "e2etests.function.benchmarks.deploy" in invocation
    for case in ("function-deploy", "sandbox-tti", "volume-fio"):
        assert {env for job, env in jobs if job == case} == {"meta-ci", "staging/ftqa"}


@pytest.mark.parametrize("exit_code", [0, 7])
def test_ci_uploads_results_without_printing_samples(
    tmp_path: Path, exit_code: int
) -> None:
    ci = tmp_path / ".buildkite"
    ci.mkdir()
    shutil.copy(ROOT / ".buildkite/select-env-file.sh", ci)
    (ci / "setup-benchmark-env.sh").write_text(
        'test "$BENCHMARK_ENV_FILE" = .env.meta-ci.enc\n'
    )
    uploader = tmp_path / "runner"
    uploader.write_text(
        '#!/bin/bash\nset -eu\nprintf "%s\\n" "$@" > args\n'
        'cp "$CHALK_BENCHMARK_PYPERF_OUTPUT" uploaded\n'
    )
    uploader.chmod(0o755)
    result = subprocess.run(
        [
            str(ROOT / ".buildkite/run-benchmark.sh"),
            "--environment",
            "meta-ci",
            "--suite",
            "Function Deployment Benchmarks",
            "--case",
            "function-deploy",
            "--tags",
            "sandbox,compute",
            "--",
            "bash",
            "-c",
            'echo timing-summary; echo diagnostic >&2; echo sample > "$CHALK_BENCHMARK_PYPERF_OUTPUT"; '
            f"exit {exit_code}",
        ],
        env={
            **os.environ,
            "BUILDKITE": "true",
            "CHALK_TARGET_ENV": "",
            "BENCHMARK_RUNNER": str(uploader),
            "BENCHMARK_RESULTS_URL": "https://example.invalid",
        },
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == exit_code
    assert "timing-summary" not in result.stdout + result.stderr
    assert "diagnostic" in result.stderr
    assert (tmp_path / "uploaded").read_text().strip() == "sample"
    args = (tmp_path / "args").read_text().splitlines()
    assert "Function Deployment Benchmarks (meta-ci)" in args
    assert "sandbox,compute,meta-ci" in args
    assert not Path(args[args.index("--input-json-file") + 1]).exists()
