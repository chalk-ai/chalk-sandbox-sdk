from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from chalkcompute._gen.chalk.server.v1 import (
    training_runs_pb as tr_pb,
)
from chalkcompute._training_entrypoint import (
    _deserialize_config,
    _discover_function,
    _load_dataframe,
    _update_status,
    main,
)


@dataclass
class _TestCfg:
    lr: float = 0.0
    epochs: float = 0.0


@dataclass
class _StrictCfg:
    required_field: str


# --- _update_status ---


def test_update_status_working() -> None:
    mock_client = MagicMock()
    _update_status(mock_client, "run-1", tr_pb.TrainingRunStatus.WORKING)

    mock_client.call.assert_called_once()
    req = mock_client.call.call_args[0][1]
    assert req.training_run_id == "run-1"
    assert req.update.status == tr_pb.TrainingRunStatus.WORKING
    assert list(req.update_mask.paths) == ["status"]


def test_update_status_failed_with_error() -> None:
    mock_client = MagicMock()
    _update_status(
        mock_client,
        "run-2",
        tr_pb.TrainingRunStatus.FAILED,
        error_message="boom",
    )

    req = mock_client.call.call_args[0][1]
    assert req.update.status == tr_pb.TrainingRunStatus.FAILED
    assert req.update.error_message == "boom"
    assert "status" in req.update_mask.paths
    assert "error_message" in req.update_mask.paths


# --- _discover_function ---


def test_discover_function() -> None:
    func = _discover_function("chalkcompute._training.TrainingFunction")
    from chalkcompute._training import TrainingFunction

    assert func is TrainingFunction


def test_discover_function_bad_format() -> None:
    with pytest.raises(RuntimeError, match="<module>.<function>"):
        _discover_function("no_dot_here")


def test_discover_function_not_found() -> None:
    with pytest.raises(RuntimeError, match="not found"):
        _discover_function("chalkcompute._training.does_not_exist")


# --- _deserialize_config ---


def test_deserialize_config_none() -> None:
    assert _deserialize_config(None, lambda df, config: None) is None


def test_deserialize_config_dict() -> None:
    from protobuf.wkt import Struct

    s = Struct.from_python({"lr": 0.01, "epochs": 10})
    result = _deserialize_config(s, lambda df, config: None)
    assert isinstance(result, dict)
    assert result["lr"] == pytest.approx(0.01)
    assert result["epochs"] == pytest.approx(10.0)


def test_deserialize_config_dataclass() -> None:
    from protobuf.wkt import Struct

    def my_train(df: Any, config: _TestCfg) -> None:
        pass

    s = Struct.from_python({"lr": 0.01, "epochs": 10})
    result = _deserialize_config(s, my_train)
    assert isinstance(result, _TestCfg)
    assert result.lr == pytest.approx(0.01)


def test_deserialize_config_dataclass_fallback() -> None:
    from protobuf.wkt import Struct

    def my_train(df: Any, config: _StrictCfg) -> None:
        pass

    s = Struct.from_python({"unexpected": "data"})
    result = _deserialize_config(s, my_train)
    assert isinstance(result, dict)


# --- _load_dataframe ---


def test_load_dataframe_no_files(tmp_path: Path) -> None:
    assert _load_dataframe(str(tmp_path)) is None


def test_load_dataframe_parquet(tmp_path: Path) -> None:
    try:
        import polars as pl
    except ImportError:
        pytest.skip("polars not installed")

    df = pl.DataFrame({"a": [1, 2], "b": [3, 4]})
    df.write_parquet(tmp_path / "part-0.parquet")

    result = _load_dataframe(str(tmp_path))
    assert result is not None
    collected = result.collect()
    assert len(collected) == 2


# --- main ---


def test_main_missing_run_id(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CHALK_TRAINING_RUN_ID", raising=False)
    with pytest.raises(SystemExit):
        main()


def test_main_missing_module(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHALK_TRAINING_RUN_ID", "run-abc")
    monkeypatch.delenv("CHALK_TRAINING_MODULE", raising=False)
    with pytest.raises(SystemExit):
        main()


def test_main_happy_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from protobuf.wkt import Struct

    monkeypatch.setenv("CHALK_TRAINING_RUN_ID", "abcdef12-0000-0000-0000-000000000000")
    monkeypatch.setenv(
        "CHALK_TRAINING_MODULE", "chalkcompute._training._NoOpTrainingFunction"
    )
    monkeypatch.setenv("CHALK_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("CHALK_CHECKPOINT_DIR", str(tmp_path / "ckpt"))
    monkeypatch.setenv("CHALK_DATASET_REVISION_ID", "")

    mock_run = tr_pb.TrainingRun(
        id="abcdef12-0000-0000-0000-000000000000",
        config=Struct.from_python({"lr": 0.01}),
    )

    mock_client = MagicMock()
    mock_client.call.return_value = tr_pb.GetTrainingRunResponse(
        training_run=mock_run,
    )

    fake_func = MagicMock(return_value="model")

    with (
        patch(
            "chalkcompute._training_entrypoint.ConnectClient", return_value=mock_client
        ),
        patch(
            "chalkcompute._training_entrypoint._discover_function",
            return_value=fake_func,
        ),
    ):
        main()

    status_calls = [
        c
        for c in mock_client.call.call_args_list
        if len(c[0]) >= 2 and isinstance(c[0][1], tr_pb.UpdateTrainingRunRequest)
    ]
    assert len(status_calls) == 2
    assert status_calls[0][0][1].update.status == tr_pb.TrainingRunStatus.WORKING
    assert status_calls[1][0][1].update.status == tr_pb.TrainingRunStatus.COMPLETED

    fake_func.assert_called_once()


def test_main_gives_an_experiments_function_its_context(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from protobuf.wkt import Struct

    import chalkcompute

    monkeypatch.setenv("CHALK_TRAINING_RUN_ID", "abcdef12-0000-0000-0000-000000000000")
    monkeypatch.setenv("CHALK_TRAINING_MODULE", "my_mod.train")
    monkeypatch.setenv("CHALK_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("CHALK_CHECKPOINT_DIR", str(tmp_path / "ckpt"))
    monkeypatch.setenv("CHALK_DATASET_REVISION_ID", "")
    # The entrypoint writes this itself; registering it here restores it afterwards.
    monkeypatch.setenv("CHALK_EXPERIMENT_CONTEXT", "")

    experiment = {
        "experiment_id": "exp-1",
        "evaluation_id": "eval-1",
        "base_model": "Qwen/Qwen3-4B-Instruct-2507",
        "adapter_out": "adapter-exp-1-1",
        "adapter_dir": "/chalk/adapters",
        "policy_server_url": "http://policy.internal:8000",
        "policy_adapter_dir": "/chalk/adapters",
    }
    mock_client = MagicMock()
    mock_client.call.return_value = tr_pb.GetTrainingRunResponse(
        training_run=tr_pb.TrainingRun(
            id="abcdef12-0000-0000-0000-000000000000",
            config=Struct.from_python({"lr": 0.01, "experiment": experiment}),
        ),
    )
    seen: list[str] = []

    def train(df: object, config: object) -> None:
        seen.append(chalkcompute.experiment_context().adapter_name)

    with (
        patch(
            "chalkcompute._training_entrypoint.ConnectClient", return_value=mock_client
        ),
        patch(
            "chalkcompute._training_entrypoint._discover_function", return_value=train
        ),
    ):
        main()

    assert seen == ["adapter-exp-1-1"]


def test_main_function_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from protobuf.wkt import Struct

    monkeypatch.setenv("CHALK_TRAINING_RUN_ID", "abcdef12-0000-0000-0000-000000000000")
    monkeypatch.setenv("CHALK_TRAINING_MODULE", "my_mod.train")
    monkeypatch.setenv("CHALK_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("CHALK_CHECKPOINT_DIR", str(tmp_path / "ckpt"))
    monkeypatch.setenv("CHALK_DATASET_REVISION_ID", "")

    mock_run = tr_pb.TrainingRun(
        id="abcdef12-0000-0000-0000-000000000000",
        config=Struct.from_python({}),
    )
    mock_client = MagicMock()
    mock_client.call.return_value = tr_pb.GetTrainingRunResponse(
        training_run=mock_run,
    )

    def boom(*args: Any, **kwargs: Any) -> None:
        raise ValueError("training crashed")

    with (
        patch(
            "chalkcompute._training_entrypoint.ConnectClient", return_value=mock_client
        ),
        patch(
            "chalkcompute._training_entrypoint._discover_function", return_value=boom
        ),
        pytest.raises(SystemExit),
    ):
        main()

    update_calls = [
        c
        for c in mock_client.call.call_args_list
        if len(c[0]) >= 2 and isinstance(c[0][1], tr_pb.UpdateTrainingRunRequest)
    ]
    statuses = [c[0][1].update.status for c in update_calls]
    assert tr_pb.TrainingRunStatus.WORKING in statuses
    assert tr_pb.TrainingRunStatus.FAILED in statuses

    failed_call = [
        c
        for c in update_calls
        if c[0][1].update.status == tr_pb.TrainingRunStatus.FAILED
    ][0]
    assert "training crashed" in failed_call[0][1].update.error_message


# --- data volume name from env ---


def test_entrypoint_uses_data_volume_name_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from protobuf.wkt import Struct

    monkeypatch.setenv("CHALK_TRAINING_RUN_ID", "abcdef12-0000-0000-0000-000000000000")
    monkeypatch.setenv("CHALK_TRAINING_MODULE", "my_mod.train")
    monkeypatch.setenv("CHALK_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("CHALK_CHECKPOINT_DIR", str(tmp_path / "ckpt"))
    monkeypatch.setenv("CHALK_DATASET_REVISION_ID", "rev-42")
    monkeypatch.setenv("CHALK_DATA_VOLUME_NAME", "training-data-my-run")

    mock_run = tr_pb.TrainingRun(
        id="abcdef12-0000-0000-0000-000000000000",
        config=Struct.from_python({}),
    )
    mock_client = MagicMock()
    mock_client.call.return_value = tr_pb.GetTrainingRunResponse(
        training_run=mock_run,
    )

    fake_func = MagicMock(return_value="model")

    with (
        patch(
            "chalkcompute._training_entrypoint.ConnectClient", return_value=mock_client
        ),
        patch(
            "chalkcompute._training_entrypoint._discover_function",
            return_value=fake_func,
        ),
        patch("chalkcompute._training_entrypoint._load_dataset") as mock_load,
    ):
        main()

    mock_load.assert_called_once_with(
        mock_client, "training-data-my-run", "rev-42", str(tmp_path)
    )


# --- retry logic ---


def test_retry_first_attempt_succeeds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from protobuf.wkt import Struct

    monkeypatch.setenv("CHALK_TRAINING_RUN_ID", "abcdef12-0000-0000-0000-000000000000")
    monkeypatch.setenv("CHALK_TRAINING_MODULE", "my_mod.train")
    monkeypatch.setenv("CHALK_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("CHALK_CHECKPOINT_DIR", str(tmp_path / "ckpt"))
    monkeypatch.setenv("CHALK_DATASET_REVISION_ID", "")
    monkeypatch.setenv("CHALK_MAX_RETRIES", "3")
    monkeypatch.setenv("CHALK_TRAINING_RUN_NAME", "my-run")

    mock_run = tr_pb.TrainingRun(
        id="abcdef12-0000-0000-0000-000000000000",
        config=Struct.from_python({}),
    )
    mock_client = MagicMock()
    mock_client.call.return_value = tr_pb.GetTrainingRunResponse(
        training_run=mock_run,
    )

    fake_func = MagicMock(return_value="model")
    mock_commit = MagicMock()

    with (
        patch(
            "chalkcompute._training_entrypoint.ConnectClient", return_value=mock_client
        ),
        patch(
            "chalkcompute._training_entrypoint._discover_function",
            return_value=fake_func,
        ),
        patch("chalkcompute._training_entrypoint._commit_retry_count", mock_commit),
    ):
        main()

    assert mock_commit.call_count == 2
    mock_commit.assert_any_call(
        "training-ckpt-my-run", ".retry_count_abcdef12-0000-0000-0000-000000000000", 1
    )
    mock_commit.assert_any_call(
        "training-ckpt-my-run", ".retry_count_abcdef12-0000-0000-0000-000000000000", 0
    )


def test_retry_increments_counter_on_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from protobuf.wkt import Struct

    monkeypatch.setenv("CHALK_TRAINING_RUN_ID", "abcdef12-0000-0000-0000-000000000000")
    monkeypatch.setenv("CHALK_TRAINING_MODULE", "my_mod.train")
    monkeypatch.setenv("CHALK_DATA_DIR", str(tmp_path))
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    monkeypatch.setenv("CHALK_CHECKPOINT_DIR", str(ckpt_dir))
    monkeypatch.setenv("CHALK_DATASET_REVISION_ID", "")
    monkeypatch.setenv("CHALK_MAX_RETRIES", "3")
    monkeypatch.setenv("CHALK_TRAINING_RUN_NAME", "my-run")

    mock_run = tr_pb.TrainingRun(
        id="abcdef12-0000-0000-0000-000000000000",
        config=Struct.from_python({}),
    )
    mock_client = MagicMock()
    mock_client.call.return_value = tr_pb.GetTrainingRunResponse(
        training_run=mock_run,
    )

    def boom(*args: Any, **kwargs: Any) -> None:
        raise ValueError("crash")

    mock_commit = MagicMock()

    with (
        patch(
            "chalkcompute._training_entrypoint.ConnectClient", return_value=mock_client
        ),
        patch(
            "chalkcompute._training_entrypoint._discover_function", return_value=boom
        ),
        patch("chalkcompute._training_entrypoint._commit_retry_count", mock_commit),
        pytest.raises(SystemExit),
    ):
        main()

    mock_commit.assert_called_once_with(
        "training-ckpt-my-run", ".retry_count_abcdef12-0000-0000-0000-000000000000", 1
    )

    update_calls = [
        c
        for c in mock_client.call.call_args_list
        if len(c[0]) >= 2 and isinstance(c[0][1], tr_pb.UpdateTrainingRunRequest)
    ]
    statuses = [c[0][1].update.status for c in update_calls]
    assert tr_pb.TrainingRunStatus.FAILED not in statuses


def test_last_retry_runs_the_function(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from protobuf.wkt import Struct

    # One attempt has started, so max_retries=1 still allows this restart.
    monkeypatch.setenv("CHALK_TRAINING_RUN_ID", "abcdef12-0000-0000-0000-000000000000")
    monkeypatch.setenv("CHALK_TRAINING_MODULE", "my_mod.train")
    monkeypatch.setenv("CHALK_DATA_DIR", str(tmp_path))
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / ".retry_count_abcdef12-0000-0000-0000-000000000000").write_text("1")
    monkeypatch.setenv("CHALK_CHECKPOINT_DIR", str(ckpt_dir))
    monkeypatch.setenv("CHALK_DATASET_REVISION_ID", "")
    monkeypatch.setenv("CHALK_MAX_RETRIES", "1")
    monkeypatch.setenv("CHALK_TRAINING_RUN_NAME", "my-run")

    mock_run = tr_pb.TrainingRun(
        id="abcdef12-0000-0000-0000-000000000000",
        config=Struct.from_python({}),
    )
    mock_client = MagicMock()
    mock_client.call.return_value = tr_pb.GetTrainingRunResponse(
        training_run=mock_run,
    )
    fake_func = MagicMock(side_effect=ValueError("crash again"))
    mock_commit = MagicMock()

    with (
        patch(
            "chalkcompute._training_entrypoint.ConnectClient", return_value=mock_client
        ),
        patch(
            "chalkcompute._training_entrypoint._discover_function",
            return_value=fake_func,
        ),
        patch("chalkcompute._training_entrypoint._commit_retry_count", mock_commit),
        pytest.raises(SystemExit, match="1"),
    ):
        main()

    fake_func.assert_called_once()
    mock_commit.assert_called_once_with(
        "training-ckpt-my-run", ".retry_count_abcdef12-0000-0000-0000-000000000000", 2
    )
    update_calls = [
        c
        for c in mock_client.call.call_args_list
        if len(c[0]) >= 2 and isinstance(c[0][1], tr_pb.UpdateTrainingRunRequest)
    ]
    assert update_calls[-1][0][1].update.status == tr_pb.TrainingRunStatus.FAILED
    assert "crash again" in update_calls[-1][0][1].update.error_message


def test_retry_exhausted(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # The first attempt and the one retry both started; a crash in the retry restarts here.
    monkeypatch.setenv("CHALK_TRAINING_RUN_ID", "abcdef12-0000-0000-0000-000000000000")
    monkeypatch.setenv("CHALK_TRAINING_MODULE", "my_mod.train")
    monkeypatch.setenv("CHALK_DATA_DIR", str(tmp_path))
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / ".retry_count_abcdef12-0000-0000-0000-000000000000").write_text("2")
    monkeypatch.setenv("CHALK_CHECKPOINT_DIR", str(ckpt_dir))
    monkeypatch.setenv("CHALK_DATASET_REVISION_ID", "")
    monkeypatch.setenv("CHALK_MAX_RETRIES", "1")
    monkeypatch.setenv("CHALK_TRAINING_RUN_NAME", "my-run")

    mock_client = MagicMock()

    with (
        patch(
            "chalkcompute._training_entrypoint.ConnectClient", return_value=mock_client
        ),
        pytest.raises(SystemExit, match="0"),
    ):
        main()

    update_calls = [
        c
        for c in mock_client.call.call_args_list
        if len(c[0]) >= 2 and isinstance(c[0][1], tr_pb.UpdateTrainingRunRequest)
    ]
    assert len(update_calls) == 2
    assert update_calls[0][0][1].update.status == tr_pb.TrainingRunStatus.WORKING
    assert update_calls[1][0][1].update.status == tr_pb.TrainingRunStatus.FAILED
    assert "Exhausted 1 retries" in update_calls[1][0][1].update.error_message


def test_no_retries_reports_failed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from protobuf.wkt import Struct

    monkeypatch.setenv("CHALK_TRAINING_RUN_ID", "abcdef12-0000-0000-0000-000000000000")
    monkeypatch.setenv("CHALK_TRAINING_MODULE", "my_mod.train")
    monkeypatch.setenv("CHALK_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("CHALK_CHECKPOINT_DIR", str(tmp_path / "ckpt"))
    monkeypatch.setenv("CHALK_DATASET_REVISION_ID", "")
    monkeypatch.delenv("CHALK_MAX_RETRIES", raising=False)

    mock_run = tr_pb.TrainingRun(
        id="abcdef12-0000-0000-0000-000000000000",
        config=Struct.from_python({}),
    )
    mock_client = MagicMock()
    mock_client.call.return_value = tr_pb.GetTrainingRunResponse(
        training_run=mock_run,
    )

    def boom(*args: Any, **kwargs: Any) -> None:
        raise ValueError("crash")

    with (
        patch(
            "chalkcompute._training_entrypoint.ConnectClient", return_value=mock_client
        ),
        patch(
            "chalkcompute._training_entrypoint._discover_function", return_value=boom
        ),
        pytest.raises(SystemExit),
    ):
        main()

    update_calls = [
        c
        for c in mock_client.call.call_args_list
        if len(c[0]) >= 2 and isinstance(c[0][1], tr_pb.UpdateTrainingRunRequest)
    ]
    statuses = [c[0][1].update.status for c in update_calls]
    assert tr_pb.TrainingRunStatus.FAILED in statuses


_USER_MODULES = {
    "attr_style": 'import chalkcompute\n\n@chalkcompute.training(data="ds")\ndef train(df, config):\n    return "trained"\n',
    "from_style": 'from chalkcompute import training\n\n@training(data="ds")\ndef train(df, config):\n    return "trained"\n',
}


def _run_entrypoint_script(tmp_path: Path, script: str) -> str:
    import os
    import subprocess
    import sys

    for name, source in _USER_MODULES.items():
        (tmp_path / f"{name}.py").write_text(source)
    env = {
        **os.environ,
        "CHALK_TRAINING_RUN_ID": "run-1",
        "PYTHONPATH": str(tmp_path),
    }
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=env
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_entrypoint_does_not_shadow_training_decorator(tmp_path: Path) -> None:
    # Subprocess: importing the training subpackage in-process would leak.
    out = _run_entrypoint_script(
        tmp_path,
        "import sys\n"
        "from chalkcompute._training_entrypoint import _discover_function\n"
        "assert 'chalkcompute.training' not in sys.modules\n"
        "for name in ('attr_style', 'from_style'):\n"
        "    print(_discover_function(name + '.train')(None, None))\n",
    )
    assert out.split() == ["trained", "trained"]


def test_legacy_entrypoint_path_restores_training_decorator(tmp_path: Path) -> None:
    # Mirrors ``python -m chalkcompute.training.entrypoint`` with main() stubbed.
    out = _run_entrypoint_script(
        tmp_path,
        "import runpy\n"
        "import chalkcompute._training_entrypoint as entrypoint\n"
        "def fake_main():\n"
        "    for name in ('attr_style', 'from_style'):\n"
        "        print(entrypoint._discover_function(name + '.train')(None, None))\n"
        "entrypoint.main = fake_main\n"
        "runpy.run_module('chalkcompute.training.entrypoint', run_name='__main__', alter_sys=True)\n",
    )
    assert out.split() == ["trained", "trained"]
