from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest
from connectrpc.code import Code
from connectrpc.errors import ConnectError as RpcError
from protobuf import Oneof

import chalkcompute._function_deployment as deployment
import chalkcompute._function as function_module
from chalkcompute import ExecutionBackend
from chalkcompute._gen.chalk.container.v1 import service_pb as container_pb
from chalkcompute._function import RemoteFunction
from chalkcompute._gen.chalk.externalfunctioncatalog.v1 import service_pb as pb
from chalkcompute._gen.chalk.scalinggroup.v1 import service_pb as sg
from chalkcompute._gen.chalk.sandbox.v1 import service_pb as sandbox
from chalkcompute._image import Image
from chalkcompute._volume import VolumeMount
from tests._fakes import StubbedConnectClient


class Client(StubbedConnectClient):
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    def call(self, method, request, **kwargs):
        assert method.name == "ensure_external_function"
        self.requests.append(
            pb.EnsureExternalFunctionRequest.from_binary(request.to_binary())
        )
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


def complete():
    return pb.EnsureExternalFunctionResponse(
        result=Oneof(
            "complete",
            pb.EnsuredExternalFunction(
                external_function=pb.ExternalFunction(
                    id="fn",
                    name="test",
                    current_version=pb.ExternalFunctionVersion(
                        id="v1", function_name="test", scaling_group_name="test"
                    ),
                ),
                scaling_group=sg.ScalingGroupResponse(
                    status="Running", ready_replicas=1, available_replicas=1
                ),
                reused_version=True,
            ),
        )
    )


def run(client, image):
    return deployment.ensure_external_function(
        client,
        function_name="test",
        image=image,
        version_spec=pb.ExternalFunctionVersionSpec(),
        local_secrets={},
        force_new_version=False,
        poll_interval=0,
        timeout=5,
    )


def test_warm_deployment_is_one_ensure_call(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("warm deployment attempted preparation")

    monkeypatch.setattr(deployment, "wait_for_image_build", unexpected)
    client = Client([complete()])
    result = run(client, Image("python:3.11"))
    assert result.reused_version
    assert len(client.requests) == 1


def test_deployment_conflict_preserves_recovery_message_without_retrying():
    error = RpcError(
        Code.FAILED_PRECONDITION,
        "scaling group is already bound to an existing function\n"
        "To replace it: chalk function delete --name='old-function' --environment='env'",
    )
    client = Client([error])
    with pytest.raises(RpcError) as raised:
        run(client, Image("python:3.11"))
    assert raised.value is error
    assert len(client.requests) == 1


def test_expired_build_returns_to_ensure(monkeypatch):
    def expired(*args, **kwargs):
        raise RpcError(Code.NOT_FOUND, "workflow expired")

    monkeypatch.setattr(deployment, "wait_for_image_build", expired)
    client = Client(
        [
            pb.EnsureExternalFunctionResponse(
                result=Oneof(
                    "pending_image_build",
                    sandbox.GetOrBuildCustomImageResponse(
                        build_id="expired", status="building"
                    ),
                )
            ),
            complete(),
        ]
    )
    assert run(client, Image("python:3.11")).reused_version
    assert client.requests[0].request_id == client.requests[1].request_id


def test_image_wait_propagates_expired_workflow():
    from chalkcompute._connect import wait_for_image_build

    class ExpiredClient(StubbedConnectClient):
        def call(self, method, request, **kwargs):
            raise RpcError(Code.NOT_FOUND, "workflow expired")

    with pytest.raises(RpcError) as error:
        wait_for_image_build(ExpiredClient(), "expired", poll_interval=0, timeout=1)
    assert error.value.code == Code.NOT_FOUND


def test_source_mount_rejects_user_volume_at_same_path(tmp_path):
    source = tmp_path / "source.py"
    source.write_text("answer = 42\n")
    image = Image("python").add_local_file(str(source), "/app/source.py")

    with pytest.raises(ValueError, match="overlaps.*'/app'"):
        deployment.resolve_function_volumes(
            image=image,
            referenced=[VolumeMount("user", "/app")],
        )


@pytest.mark.parametrize("with_source", [False, True])
def test_source_resolution_preserves_nested_and_duplicate_mounts(
    tmp_path, monkeypatch, with_source
):
    from unittest.mock import MagicMock

    image = Image("python")
    sources = []
    if with_source:
        source = tmp_path / "source.py"
        source.write_text("answer = 42\n")
        image = image.add_local_file(str(source), "/app/source.py")
        sources = [VolumeMount("function", "/app", version_id=7)]
    mount = VolumeMount("data", "/app/data")
    referenced = [mount, mount]
    driver = MagicMock()
    driver._resolve_lazy_files.return_value = sources
    factory = MagicMock(return_value=driver)
    monkeypatch.setattr(deployment.VolumeClient, "from_connect", factory)

    mounts = deployment.resolve_function_volumes(
        image=image,
        referenced=referenced,
    )

    assert mounts == referenced
    factory.assert_not_called()


def test_generated_function_sources_are_stable_between_runs(monkeypatch):
    monkeypatch.setenv("CHALK_FUNCTION_STRIP_SOURCE", "0")
    monkeypatch.delenv("CHALK_FUNCTION_LOCAL_COPY", raising=False)

    def add(x: int) -> int:
        return x + 1

    fn = RemoteFunction(add)
    images, sources, temporary = [], [], []
    try:
        for _ in range(2):
            image = fn._build_deploy_image()
            images.append(image)
            sources.append(
                {
                    file.dest: Path(file.src).read_text()
                    for file in image.lazy_local_files
                }
            )
            temporary.extend(fn._temp_files)
        assert sources[0] == sources[1]
        assert images[0].to_proto() == images[1].to_proto()
    finally:
        for file in temporary:
            os.unlink(file)


def test_ready_reused_function_does_not_poll(monkeypatch):
    def add(x: int) -> int:
        return x

    fn = RemoteFunction(add, name="test")
    client = Client([complete(), complete()])
    client._env_id = None
    fn._client = client
    monkeypatch.setattr(
        RemoteFunction, "_build_deploy_image", lambda _: Image("python:3.11")
    )
    monkeypatch.setattr(
        RemoteFunction,
        "_poll_until_ready",
        lambda *a, **kw: pytest.fail("polled a ready version"),
    )
    fn.deploy()
    fn.deploy()
    assert fn.version_info.id == "v1"
    assert len(client.requests) == 2
    assert client.requests[0].request_id != client.requests[1].request_id
    assert client.requests[0].spec == client.requests[1].spec


@pytest.mark.parametrize("name", [None, "remote-add", "renamed"])
@pytest.mark.parametrize("strip_source", ["0", "1"])
@pytest.mark.parametrize("background", [False, True])
def test_redeploy_preserves_callable_and_desired_spec(
    monkeypatch, tmp_path, name, strip_source, background
):
    monkeypatch.setenv("CHALK_FUNCTION_STRIP_SOURCE", strip_source)
    monkeypatch.delenv("CHALK_FUNCTION_LOCAL_SDK_COPY", raising=False)
    source = tmp_path / "reuse_example.py"
    source.write_text(
        "# Deployment source\n\ndef add_values(x: int = 41) -> int:\n    return x + 1\n"
    )
    spec = importlib.util.spec_from_file_location("reuse_example", source)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    registered_name = name or "add_values"

    class EchoClient(Client):
        def call(self, method, request, **kwargs):
            response = super().call(method, request, **kwargs)
            version = response.result.value.external_function.current_version
            version.function_name = registered_name
            version.input_arrow_schema = request.spec.version_spec.input_arrow_schema
            version.output_arrow_schema = request.spec.version_spec.output_arrow_schema
            return response

    client = EchoClient([complete(), complete()])
    client._env_id = None
    monkeypatch.setattr(function_module, "ConnectClient", lambda **kwargs: client)
    prepared_sources = []

    def resolve(*, image, referenced):
        prepared_sources.append(
            {file.dest: Path(file.src).read_text() for file in image.lazy_local_files}
        )
        return [*referenced, VolumeMount("source", "/app", version_id=1)]

    monkeypatch.setattr(function_module, "resolve_function_volumes", resolve)
    monkeypatch.setattr(
        RemoteFunction,
        "_poll_until_ready",
        lambda *a, **kw: pytest.fail("polled a ready version"),
    )
    if background:
        fn = function_module.function(module.add_values, name=name)
        fn.version_info
    else:
        fn = RemoteFunction(module.add_values, name=name)
        fn.deploy()
    fn.deploy()

    assert len(client.requests) == 2
    assert client.requests[0].request_id != client.requests[1].request_id
    assert [r.function_name for r in client.requests] == [registered_name] * 2
    assert client.requests[0].spec == client.requests[1].spec
    assert prepared_sources[0] == prepared_sources[1]
    location = client.requests[0].spec.version_spec.config.source_location
    assert location is not None
    captured = prepared_sources[0][location.path]
    assert captured.splitlines()[location.line_number - 1].startswith("def add_values(")
    assert location.column_number == 1
    for path, text in prepared_sources[1].items():
        compile(text, path, "exec")
    assert fn._func_name == "add_values"
    assert fn._queue_function_name() == registered_name
    assert fn._bind_call_arguments((), {}) == (41,)


def test_function_startup_snapshot_requires_explicit_opt_in(monkeypatch):
    def add(x: int) -> int:
        return x

    client = Client([complete() for _ in range(4)])
    client._env_id = None
    monkeypatch.setattr(function_module, "ConnectClient", lambda **kwargs: client)
    monkeypatch.setattr(RemoteFunction, "_start_background_deploy", lambda _: None)
    monkeypatch.setattr(
        RemoteFunction, "_build_deploy_image", lambda _: Image("python:3.11")
    )

    tags = {"team": "inference"}
    function_module.function(add, tags=tags).deploy()
    function_module.function(add, tags=tags, enable_snapshots=False).deploy()
    opted_in = function_module.function(tags=tags, enable_snapshots=True)(add)
    opted_in.deploy()
    opted_in.with_options().deploy()

    default, disabled, enabled, redeployed = (
        request.spec.version_spec for request in client.requests
    )
    assert default == disabled
    assert enabled == redeployed
    assert dict(default.spec.container_spec.tags) == {"team": "inference"}
    assert dict(enabled.spec.container_spec.tags) == {
        "team": "inference",
        "chalk.ai/tag-function-startup-snapshot-request": "true",
    }
    assert tags == {"team": "inference"}
    del enabled.spec.container_spec.tags[
        "chalk.ai/tag-function-startup-snapshot-request"
    ]
    assert enabled == default


def test_function_rejects_snapshot_intent_in_user_tags():
    def add(x: int) -> int:
        return x

    with pytest.raises(ValueError, match="Use enable_snapshots=True"):
        function_module.function(
            add,
            tags={"chalk.ai/tag-function-startup-snapshot-request": "true"},
        )


@pytest.mark.parametrize("entry_point", ["constructor", "decorator"])
@pytest.mark.parametrize("enable_snapshots", [None, False, True])
def test_class_startup_snapshot_opt_in(monkeypatch, entry_point, enable_snapshots):
    import chalkcompute as cc
    import chalkcompute._cls as cls_module

    class Arithmetic:
        @cc.method
        def add(self, x: int) -> int:
            return x + 1

        @cc.method
        def subtract(self, x: int) -> int:
            return x - 1

    client = Client([complete() for _ in range(4)])
    client._env_id = None
    monkeypatch.delenv("CHALK_REMOTE_FUNCTION", raising=False)
    monkeypatch.setattr(cls_module, "ConnectClient", lambda **kwargs: client)
    monkeypatch.setattr(
        cc.RemoteClass, "_build_deploy_image", lambda _: (Image("python:3.11"), [])
    )

    tags = {"team": "inference"}
    options = {} if enable_snapshots is None else {"enable_snapshots": enable_snapshots}
    if entry_point == "decorator":
        remote_class = cc.cls(tags=tags, **options)(Arithmetic)
    else:
        remote_class = cc.RemoteClass(Arithmetic, tags=tags, **options)
        remote_class.deploy()
    remote_class.deploy(force_new_version=True)

    expected_tags = dict(tags)
    if enable_snapshots:
        expected_tags["chalk.ai/tag-function-startup-snapshot-request"] = "true"
    assert [request.function_name for request in client.requests] == [
        "Arithmetic.add",
        "Arithmetic.subtract",
    ] * 2
    for index, request in enumerate(client.requests):
        assert dict(request.spec.version_spec.spec.container_spec.tags) == expected_tags
        assert request.force_new_version is (index >= 2)
    assert tags == {"team": "inference"}


def test_class_rejects_snapshot_intent_in_user_tags():
    import chalkcompute as cc

    class Arithmetic:
        @cc.method
        def add(self, x: int) -> int:
            return x + 1

    with pytest.raises(ValueError, match="Use enable_snapshots=True"):
        cc.RemoteClass(
            Arithmetic,
            tags={"chalk.ai/tag-function-startup-snapshot-request": "true"},
        )

    with pytest.raises(TypeError, match="enable_snapshots must be a bool"):
        cc.RemoteClass(Arithmetic, enable_snapshots="true")


@pytest.mark.parametrize(
    "target", [None, ExecutionBackend.ENVIRONMENT, ExecutionBackend.SERVERLESS]
)
def test_function_deploy_forwards_execution_target(monkeypatch, target):
    def add(x: int) -> int:
        return x

    fn = RemoteFunction(add, name="test", execution_target=target)
    client = Client([complete(), complete()])
    client._env_id = None
    fn._client = client
    monkeypatch.setattr(
        RemoteFunction, "_build_deploy_image", lambda _: Image("python:3.11")
    )
    fn.deploy()
    fn.deploy()

    assert len(client.requests) == 2
    for request in client.requests:
        spec = request.spec.version_spec.spec.container_spec
        assert spec.has_field("execution_target") == (target is not None)
        if target is not None:
            assert (
                spec.execution_target.backend
                == container_pb.ExecutionBackend[target.name]
            )


def test_missing_source_tree_is_committed_to_server_volume(tmp_path, monkeypatch):
    from unittest.mock import MagicMock
    from chalkcompute._gen.chalk.volume.v2 import volume_pb as volume

    path = tmp_path / "main.py"
    path.write_bytes(b"hello")
    image = Image("python:3.11").add_local_file(str(path), "/app/main.py")
    mounts, prepared = deployment._source_trees(image)
    digest = mounts[0].tree_digest
    assert prepared[digest].commit_id == digest
    target = volume.VolumeRef(name="server-owned", volume_id="env/immutable")
    driver = MagicMock()
    monkeypatch.setattr(deployment.VolumeClient, "from_connect", lambda client: driver)
    client = Client(
        [
            pb.EnsureExternalFunctionResponse(
                result=Oneof(
                    "missing_inputs",
                    pb.MissingFunctionDeploymentInputs(
                        tree_digests=[digest], upload_volume=target
                    ),
                )
            ),
            complete(),
        ]
    )
    run(client, image)
    assert client.requests[0].spec.sources == mounts
    assert client.requests[0].spec.version_spec.volume_commits == []
    assert not client.requests[1].supplied_inputs
    driver._resolve_prepared.assert_called_once()
    assert driver._resolve_prepared.call_args.args[0] == "server-owned"
    assert driver._resolve_prepared.call_args.args[1].commit_id == digest
    driver.create.assert_not_called()
    driver._resolve_lazy_files.assert_not_called()


def test_old_server_falls_back_to_manifest_upload(tmp_path, monkeypatch):
    from unittest.mock import MagicMock
    from chalkcompute._gen.chalk.volume.v2 import volume_pb as volume

    path = tmp_path / "main.py"
    path.write_bytes(b"hello")
    image = Image("python:3.11").add_local_file(str(path), "/app/main.py")
    mounts, prepared = deployment._source_trees(image)
    manifest_mounts, manifests, _ = deployment._source_manifests(mounts, prepared)
    manifest = manifests[manifest_mounts[0].tree_digest]
    digest = manifest.files[0].content_digest
    target = volume.VolumeRef(name="server-owned", volume_id="env/immutable")
    intent = volume.CommitIntent(
        uploaded_object_references=[],
        deltas=Oneof(
            "path_deltas",
            volume.PathDeltaList(upserts=[volume.PathFileDelta(path=digest)]),
        ),
    )
    driver = MagicMock()
    driver._stage_source_inputs.return_value = intent
    monkeypatch.setattr(deployment.VolumeClient, "from_connect", lambda client: driver)

    def missing(**inputs):
        return pb.EnsureExternalFunctionResponse(
            result=Oneof("missing_inputs", pb.MissingFunctionDeploymentInputs(**inputs))
        )

    client = Client(
        [
            missing(tree_digests=[mounts[0].tree_digest]),
            missing(tree_digests=[manifest.tree_digest]),
            missing(file_digests=[digest], upload_volume=target),
            complete(),
        ]
    )
    run(client, image)
    first, retry, manifest_request, files_request = client.requests
    assert first.spec.sources == mounts
    assert retry.spec.sources == manifest_mounts
    assert retry.request_id != first.request_id
    assert not retry.supplied_inputs
    assert manifest_request.supplied_inputs.manifests == [manifest]
    assert files_request.supplied_inputs.upload_volume == target
    assert files_request.supplied_inputs.files[0].path == digest
    assert len({r.request_id for r in client.requests[1:]}) == 1
    driver._stage_source_inputs.assert_called_once()
    driver._resolve_prepared.assert_not_called()


def test_function_source_identity_is_independent_of_local_path(tmp_path):
    left = tmp_path / "left.py"
    right = tmp_path / "right.py"
    left.write_text("print(42)")
    right.write_bytes(left.read_bytes())
    left.chmod(0o644)
    right.chmod(0o644)
    first, _ = deployment._source_trees(
        Image("python").add_local_file(str(left), "/app/main.py")
    )
    second, _ = deployment._source_trees(
        Image("python").add_local_file(str(right), "/app/main.py")
    )
    assert first == second


@pytest.mark.parametrize(
    "code", ["unavailable", "deadline_exceeded", "permission_denied"]
)
def test_source_upload_retries_only_transient_native_failures(
    tmp_path, monkeypatch, code
):
    from unittest.mock import MagicMock
    import chalkcompute._volume as volume_module
    from chalkcompute._gen.chalk.volume.v2 import volume_pb as volume

    path = tmp_path / "main.py"
    path.write_bytes(b"hello")
    image = Image("python").add_local_file(str(path), "/app/main.py")
    mounts, _ = deployment._source_trees(image)
    driver = volume_module.VolumeClient.__new__(volume_module.VolumeClient)
    driver._closed = False
    driver._owns_connect = False
    driver._inner = MagicMock()
    native_error = volume_module._NativeVolumeRpcError(code, "injected upload failure")
    driver._inner.resolve_prepared_files.side_effect = [
        native_error,
        {"version_id": 3},
    ]
    monkeypatch.setattr(deployment.VolumeClient, "from_connect", lambda _: driver)
    missing = pb.EnsureExternalFunctionResponse(
        result=Oneof(
            "missing_inputs",
            pb.MissingFunctionDeploymentInputs(
                tree_digests=[mounts[0].tree_digest],
                upload_volume=volume.VolumeRef(name="owned"),
            ),
        )
    )
    client = Client([missing, missing, complete()])
    if code == "permission_denied":
        with pytest.raises(volume_module.VolumeError) as raised:
            run(client, image)
        assert raised.value.code == code
        assert driver._inner.resolve_prepared_files.call_count == 1
    else:
        assert run(client, image).reused_version
        assert driver._inner.resolve_prepared_files.call_count == 2
        assert len({request.request_id for request in client.requests}) == 1


def test_source_tree_identity_does_not_reopen_prepared_files(tmp_path):
    path = tmp_path / "main.py"
    path.write_bytes(b"hello")
    image = Image("python").add_local_file(str(path), "/app/main.py")
    mounts, prepared = deployment._source_trees(image)
    digest = mounts[0].tree_digest
    path.unlink()
    assert prepared[digest].commit_id == digest


@pytest.mark.parametrize("kind", ["function", "class"])
@pytest.mark.parametrize("materialized", [False, True])
def test_deploy_preserves_materialized_image_or_names_final_runtime(
    kind, materialized, monkeypatch, tmp_path
):
    from chalkcompute._cls import RemoteClass, method
    from chalkcompute._function import _make_base_image

    def add(x: int) -> int:
        return x + 1

    class Adder:
        @method
        def add(self, x: int) -> int:
            return x + 1

    original = (
        Image._from_built("registry/input:built", [VolumeMount("assets", "/assets", 7)])
        if materialized
        else Image.debian_slim()
    )
    if materialized:
        source = tmp_path / "config.py"
        source.write_text("value = 1\n")
        original = original.add_local_file(str(source), "/config/config.py")
    image = original.with_name("function")
    deployable = (
        RemoteFunction(add, image=image)
        if kind == "function"
        else RemoteClass(Adder, image=image)
    )
    response = complete()
    response.result.value.scaling_group.spec = sg.ScalingGroupSpec(
        container_spec=container_pb.ChalkContainerSpec(
            image="registry/input:built" if materialized else "registry/runtime:built"
        )
    )

    class PublishClient(Client):
        def call(self, rpc, request, **kwargs):
            if rpc.name == "publish_image_tags":
                self.publication = request
                return sandbox.PublishImageTagsResponse()
            return super().call(rpc, request, **kwargs)

    client = PublishClient([response])
    client._env_id = None
    deployable._client = client
    deployable.deploy()
    request = client.requests[0]
    if materialized:
        assert _make_base_image(image) is image
        assert request.spec.image == Image.base("registry/input:built").to_proto()
        assert (
            "PYTHONPATH" not in request.spec.version_spec.spec.container_spec.env_vars
        )
    else:
        assert request.spec.image.steps
        assert request.spec.image.env["CHALK_REMOTE_FUNCTION"] == "1"
    assert request.spec.sources
    assert (
        request.spec.version_spec.spec.container_spec.env_vars["CHALK_REMOTE_FUNCTION"]
        == "1"
    )
    assert client.publication.names == ["function:latest"]
    assert (
        client.publication.image.value
        == response.result.value.scaling_group.spec.container_spec.image
    )
    assert not original._publish_names


def test_name_publish_failure_reports_registered_function_and_can_retry():
    response = complete()
    response.result.value.scaling_group.spec = sg.ScalingGroupSpec(
        container_spec=container_pb.ChalkContainerSpec(image="registry/runtime:built")
    )
    error = RpcError(Code.PERMISSION_DENIED, "image publishing denied")

    class PublishClient(Client):
        publications = 0

        def call(self, rpc, request, **kwargs):
            if rpc.name == "publish_image_tags":
                self.publications += 1
                if self.publications == 1:
                    raise error
                return sandbox.PublishImageTagsResponse()
            return super().call(rpc, request, **kwargs)

    client = PublishClient([response, response])
    image = Image("python").with_name("function")
    with pytest.raises(
        deployment.ConnectError, match="Function 'test' was registered"
    ) as raised:
        run(client, image)
    assert raised.value.__cause__ is error
    message = str(raised.value)
    assert "not rolled back" in message and "Retry deployment" in message
    assert "function:latest" in message and "registry/runtime:built" in message
    assert len(client.requests) == 1
    assert run(client, image).reused_version
    assert len(client.requests) == client.publications == 2
