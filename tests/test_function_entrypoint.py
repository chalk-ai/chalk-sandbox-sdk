import os
import subprocess
import sys
import tomllib
from pathlib import Path
from unittest.mock import patch

import pytest

from chalkcompute._function import (
    RemoteFunction,
    _LOCAL_COPY_ENV_VAR,
    _LOCAL_REMOTE_CALL_WHEEL_ENV_VAR,
    _LOCAL_WHEEL_ENV_VAR,
    _make_base_image,
    _local_install_entrypoint,
    _remote_call_container_env,
)
from chalkcompute._local_dev import (
    build_function_runtime_image,
    function_runtime_image_or_none,
)


def test_host_drain_requires_the_pinned_runtime_marker(monkeypatch):
    from importlib.metadata import PackageNotFoundError

    import chalk_remote_call

    flag = "CHALK_FNQ_HOST_DRAIN_SUPPORTED"
    user_env = {flag: "true"}
    monkeypatch.delenv(_LOCAL_REMOTE_CALL_WHEEL_ENV_VAR, raising=False)
    monkeypatch.delattr(chalk_remote_call, "SUPPORTS_FNQ_HOST_DRAIN", raising=False)
    assert flag not in _remote_call_container_env(user_env)
    assert user_env[flag] == "true"

    monkeypatch.setattr(
        chalk_remote_call, "SUPPORTS_FNQ_HOST_DRAIN", True, raising=False
    )
    assert _remote_call_container_env({})[flag] == "true"
    with patch("importlib.metadata.distribution", side_effect=PackageNotFoundError):
        assert flag not in _remote_call_container_env(user_env)
    with patch.object(
        chalk_remote_call.__spec__, "origin", "/app/chalk_remote_call.py"
    ):
        assert flag not in _remote_call_container_env(user_env)
    with patch.object(chalk_remote_call, "__version__", "other"):
        assert flag not in _remote_call_container_env(user_env)


def test_host_drain_skips_runtime_overrides(monkeypatch):
    import chalk_remote_call

    from chalkcompute import Image

    flag = "CHALK_FNQ_HOST_DRAIN_SUPPORTED"
    monkeypatch.setattr(
        chalk_remote_call, "SUPPORTS_FNQ_HOST_DRAIN", True, raising=False
    )
    monkeypatch.delenv(_LOCAL_REMOTE_CALL_WHEEL_ENV_VAR, raising=False)
    built = Image._from_built("registry/image:built", ())
    assert flag not in _remote_call_container_env({flag: "true"}, image=built)
    assert flag not in _remote_call_container_env({"PYTHONPATH": "/custom"})
    image = Image.debian_slim().env({"PATH": "/custom"})
    assert flag not in _remote_call_container_env({}, image=image)
    monkeypatch.setenv(_LOCAL_REMOTE_CALL_WHEEL_ENV_VAR, "/tmp/override.whl")
    assert flag not in _remote_call_container_env({})


def test_local_sdk_copy_extracts_archive_to_local_tmp() -> None:
    with patch.dict(os.environ, {}, clear=False):
        os.environ[_LOCAL_COPY_ENV_VAR] = "1"
        os.environ.pop(_LOCAL_WHEEL_ENV_VAR, None)
        os.environ["CHALK_FUNCTION_STRIP_SOURCE"] = "0"
        entrypoint = _local_install_entrypoint(
            ["chalk-remote-call", "--handler", "handler.handler"]
        )

    assert entrypoint[:2] == ["sh", "-c"]
    command = entrypoint[2]
    assert "cat /tmp/sdk/_archive.part.* > /tmp/_archive.tar.gz" in command
    assert (
        "tar xzf /tmp/_archive.tar.gz -C /tmp/chalkcompute-sdk-src/chalkcompute"
        in command
    )
    assert "export PYTHONPATH=/tmp/chalkcompute-sdk-src:$PYTHONPATH" in command
    assert "python -m pip install /tmp/chalkcompute-sdk-src" not in command
    assert "tar xzf /tmp/sdk/_archive.tar.gz -C /tmp/sdk" not in command


@pytest.mark.parametrize("layout", ["checkout", "site-packages"])
def test_sdk_overlay_preserves_installed_runtime(tmp_path, monkeypatch, layout):
    from chalkcompute import Image, _local_dev

    caller = tmp_path / layout
    sdk = caller / "chalkcompute"
    sdk.mkdir(parents=True)
    (sdk / "__init__.py").write_text("origin = 'local-sdk'\n")
    (sdk / "_local_dev.py").write_text("")
    # A sibling runtime must never travel with the SDK overlay. In practice
    # this can contain a native extension built for the caller's OS.
    sibling = caller / "chalk_remote_call"
    sibling.mkdir()
    (sibling / "__init__.py").write_text(
        "raise RuntimeError('caller runtime copied')\n"
    )
    installed = tmp_path / "container-site-packages" / "chalk_remote_call"
    installed.mkdir(parents=True)
    (installed / "__init__.py").write_text("origin = 'installed-runtime'\n")
    monkeypatch.setattr(_local_dev, "__file__", str(sdk / "_local_dev.py"))
    monkeypatch.setenv("CHALK_FUNCTION_LOCAL_SDK_COPY", "1")
    monkeypatch.setenv("CHALK_FUNCTION_STRIP_SOURCE", "0")
    monkeypatch.delenv("CHALK_FUNCTION_LOCAL_SDK_WHEEL", raising=False)
    monkeypatch.delenv("CHALK_FUNCTION_REMOTE_CALL_WHEEL", raising=False)
    image = _local_dev.apply_local_dev_mounts(
        Image.debian_slim(),
        remote_call_runtime_package="chalk-remote-call-python==1.9.2",
    )
    mount = tmp_path / "sdk-mount"
    mount.mkdir()
    for file in image.lazy_local_files:
        (mount / Path(file.dest).name).write_bytes(Path(file.src).read_bytes())
    command = _local_dev.wrap_entrypoint_for_local_dev(
        [
            sys.executable,
            "-c",
            "import chalkcompute, chalk_remote_call; "
            "assert chalkcompute.origin == 'local-sdk'; "
            "assert chalk_remote_call.origin == 'installed-runtime'",
        ]
    )
    command[2] = (
        command[2]
        .replace("/tmp/sdk", str(mount))
        .replace("/tmp/chalkcompute-sdk-src", str(tmp_path / "overlay"))
        .replace("/tmp/_archive.tar.gz", str(tmp_path / "archive.tar.gz"))
    )
    result = subprocess.run(
        command,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(installed.parent)},
    )
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "overlay" / "chalk_remote_call").exists()


def test_local_remote_call_wheel_force_reinstalls_before_handler(
    tmp_path,
) -> None:
    wheel = tmp_path / "chalk_remote_call_python-0.0.0-cp311-cp311-linux_x86_64.whl"
    wheel.write_bytes(b"wheel")

    with patch.dict(os.environ, {}, clear=False):
        os.environ[_LOCAL_REMOTE_CALL_WHEEL_ENV_VAR] = str(wheel)
        os.environ.pop(_LOCAL_COPY_ENV_VAR, None)
        os.environ.pop(_LOCAL_WHEEL_ENV_VAR, None)
        os.environ["CHALK_FUNCTION_STRIP_SOURCE"] = "0"
        entrypoint = _local_install_entrypoint(
            ["chalk-remote-call", "--handler", "handler.handler"]
        )

    assert entrypoint[:2] == ["sh", "-c"]
    assert (
        "python -m pip install --force-reinstall "
        "/tmp/remote-call-wheel/chalk_remote_call_python-0.0.0-cp311-cp311-linux_x86_64.whl"
    ) in entrypoint[2]


def test_local_sdk_wheel_installs_runtime_dependencies_before_overlay(tmp_path) -> None:
    wheel = tmp_path / "chalkcompute-0.0.0-cp314-cp314-linux_x86_64.whl"
    wheel.write_bytes(b"wheel")

    with patch.dict(os.environ, {}, clear=False):
        os.environ[_LOCAL_WHEEL_ENV_VAR] = str(wheel)
        os.environ.pop(_LOCAL_COPY_ENV_VAR, None)
        os.environ["CHALK_FUNCTION_STRIP_SOURCE"] = "0"
        image = _make_base_image(None)
        entrypoint = _local_install_entrypoint(
            ["chalk-remote-call", "--handler", "handler.handler"]
        )

    packages = image.to_proto().steps[0].step.value.packages
    assert packages[0].startswith("chalk-remote-call-python")
    assert "connectrpc>=0.12.1,<0.13.0" in packages
    assert any(lf.src == str(wheel) for lf in image.lazy_local_files)
    assert (
        "python -m pip install --force-reinstall --no-deps "
        "/tmp/sdk/chalkcompute-0.0.0-cp314-cp314-linux_x86_64.whl"
    ) in entrypoint[2]


def test_make_base_image_mounts_local_remote_call_wheel(
    tmp_path,
) -> None:
    wheel = tmp_path / "chalk_remote_call_python-0.0.0-cp311-cp311-linux_x86_64.whl"
    wheel.write_bytes(b"wheel")

    with patch.dict(os.environ, {}, clear=False):
        os.environ[_LOCAL_REMOTE_CALL_WHEEL_ENV_VAR] = str(wheel)
        os.environ.pop(_LOCAL_COPY_ENV_VAR, None)
        os.environ.pop(_LOCAL_WHEEL_ENV_VAR, None)
        os.environ["CHALK_FUNCTION_STRIP_SOURCE"] = "0"
        image = _make_base_image(None)

    assert any(
        lf.src == str(wheel)
        and lf.dest
        == "/tmp/remote-call-wheel/chalk_remote_call_python-0.0.0-cp311-cp311-linux_x86_64.whl"
        for lf in image.lazy_local_files
    )


def test_function_deploy_image_groups_local_mounts_by_purpose(
    tmp_path,
) -> None:
    wheel = tmp_path / "chalk_remote_call_python-0.0.0-cp311-cp311-linux_x86_64.whl"
    wheel.write_bytes(b"wheel")

    def add(x: int, y: int) -> int:
        return x + y

    with patch.dict(os.environ, {}, clear=False):
        os.environ[_LOCAL_COPY_ENV_VAR] = "1"
        os.environ[_LOCAL_REMOTE_CALL_WHEEL_ENV_VAR] = str(wheel)
        os.environ.pop(_LOCAL_WHEEL_ENV_VAR, None)
        os.environ["CHALK_FUNCTION_STRIP_SOURCE"] = "0"
        fn = RemoteFunction(add)
        image = fn._build_deploy_image()

    grouped = image.lazy_local_files_grouped_for_volume_mounts()
    assert set(grouped) == {
        "/app",
        "/app/tests",
        "/tmp/remote-call-wheel",
        "/tmp/sdk",
    }


def test_build_function_runtime_image_uses_standard_local_sdk_base() -> None:
    image = build_function_runtime_image()

    proto = image.to_proto()
    assert proto.base_image.startswith("python:3.11-slim")
    assert proto.steps[0].step.value.packages == ["chalkcompute==0.0.0"]


def test_function_runtime_image_or_none_returns_none_inside_pod() -> None:
    with patch.dict(os.environ, {"CHALK_REMOTE_FUNCTION": "1"}, clear=False):
        assert function_runtime_image_or_none() is None


def test_function_runtime_image_or_none_builds_image_outside_pod() -> None:
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("CHALK_REMOTE_FUNCTION", None)
        image = function_runtime_image_or_none()

    assert image is not None
    proto = image.to_proto()
    assert proto.base_image.startswith("python:3.11-slim")


@pytest.mark.parametrize("overlay", ["source", "wheel"])
def test_local_sdk_overlay_runtime_requirements_match_project(
    tmp_path, monkeypatch, overlay
) -> None:
    from chalkcompute import Image, _local_dev

    monkeypatch.setenv("CHALK_FUNCTION_STRIP_SOURCE", "0")
    monkeypatch.delenv("CHALK_FUNCTION_REMOTE_CALL_WHEEL", raising=False)
    if overlay == "wheel":
        wheel = tmp_path / "chalkcompute-0.0.0-cp314-cp314-linux_x86_64.whl"
        wheel.write_bytes(b"wheel")
        monkeypatch.setenv("CHALK_FUNCTION_LOCAL_SDK_WHEEL", str(wheel))
        monkeypatch.delenv("CHALK_FUNCTION_LOCAL_SDK_COPY", raising=False)
    else:
        monkeypatch.setenv("CHALK_FUNCTION_LOCAL_SDK_COPY", "1")
        monkeypatch.delenv("CHALK_FUNCTION_LOCAL_SDK_WHEEL", raising=False)

    project = tomllib.loads(
        (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text()
    )["project"]
    remote_call = next(
        requirement
        for requirement in project["dependencies"]
        if requirement.startswith("chalk-remote-call-python")
    )
    image = _local_dev.apply_local_dev_mounts(
        Image.debian_slim("3.14"), remote_call_runtime_package=remote_call
    )
    packages = image.to_proto().steps[0].step.value.packages
    # The wheel overlay uses --no-deps, so its image must resolve every
    # runtime requirement against the same constraints as a normal install.
    assert set(packages) == set(project["dependencies"])


@pytest.mark.parametrize("setup", ["missing-executable", "missing-import", "installed"])
def test_materialized_image_uses_runtime_executable_without_python_on_path(
    tmp_path, monkeypatch, setup
):
    from chalkcompute import Image

    monkeypatch.setenv(_LOCAL_WHEEL_ENV_VAR, "/unused/local-wheel.whl")
    monkeypatch.setenv("CHALK_FUNCTION_STRIP_SOURCE", "0")
    binaries = tmp_path / "bin"
    binaries.mkdir()
    (binaries / "sh").symlink_to("/bin/sh")
    (tmp_path / "chalkcompute.py").write_text(
        "raise ImportError('chalkcompute missing')\n"
        if setup == "missing-import"
        else "version = '2.15.1'\n"
    )
    if setup != "missing-executable":
        runtime = binaries / "chalk-remote-call"
        runtime.write_text(
            f"#!{sys.executable}\n"
            "import chalkcompute; print('handler started', chalkcompute.version)\n"
        )
        runtime.chmod(0o755)
    entrypoint = _local_install_entrypoint(
        ["chalk-remote-call"],
        image=Image._from_built("registry/image:built", ()),
    )
    assert "pip install" not in entrypoint[2]
    result = subprocess.run(
        entrypoint,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env={**os.environ, "PATH": str(binaries), "PYTHONPATH": str(tmp_path)},
    )
    if setup == "installed":
        assert result.returncode == 0, result.stderr
        assert "handler started 2.15.1" in result.stdout
    else:
        assert result.returncode != 0
        assert (
            "Materialized Function/Class image is missing chalk-remote-call"
            if setup == "missing-executable"
            else "chalkcompute missing"
        ) in result.stderr
        assert "handler started" not in result.stdout


@pytest.mark.parametrize("override", [False, True])
def test_materialized_entrypoint_preserves_pythonpath_and_adds_handler_directory(
    tmp_path, override
):
    from chalkcompute import Image

    source = tmp_path / "function source"
    source.mkdir()
    (source / "handler_source.py").write_text("value = 'handler found'\n")
    libraries = {}
    for label in ("image", "user"):
        directory = tmp_path / f"{label} libraries"
        directory.mkdir()
        (directory / "chalkcompute.py").write_text(f"version = {label!r}\n")
        (directory / "chalk_remote_call.py").write_text("")
        libraries[label] = directory

    image = Image._from_built("registry/image:built", ())
    user_env = {"PYTHONPATH": str(libraries["user"])} if override else {}
    runtime_env = _remote_call_container_env(user_env, image=image)
    assert runtime_env.get("PYTHONPATH") == user_env.get("PYTHONPATH")
    entrypoint = _local_install_entrypoint(
        [
            sys.executable,
            "-c",
            "import chalkcompute, handler_source, os; "
            "print(chalkcompute.version, handler_source.value, os.environ['PYTHONPATH'])",
        ],
        image=image,
        pythonpath=str(source),
    )
    binaries = tmp_path / "bin"
    binaries.mkdir()
    (binaries / "sh").symlink_to("/bin/sh")
    runtime = binaries / "chalk-remote-call"
    runtime.write_text("#!/bin/sh\nexit 0\n")
    runtime.chmod(0o755)
    result = subprocess.run(
        entrypoint,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "PATH": str(binaries),
            "PYTHONPATH": str(libraries["image"]),
            **runtime_env,
        },
    )
    selected = "user" if override else "image"
    assert result.returncode == 0, result.stderr
    assert (
        result.stdout.strip()
        == f"{selected} handler found {source}:{libraries[selected]}"
    )
