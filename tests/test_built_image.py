from functools import partial
import json
import re
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from chalkcompute import Image, VolumeMount, VolumeMountType
from chalkcompute import _connect
from chalkcompute import _image_build
from chalkcompute._cls import RemoteClass, method
from chalkcompute._container import Container
from chalkcompute._function import RemoteFunction
from chalkcompute._gen.chalk.container.v1 import service_pb as container_pb
from chalkcompute._gen.chalk.sandbox.v1 import service_pb as image_pb
from chalkcompute._gen.chalk.sandbox.v2 import service_pb as sandbox_pb
from chalkcompute._gen.chalk.scalinggroup.v1 import service_pb as sg_pb
from chalkcompute._sandbox import Sandbox, SandboxClient
from chalkcompute._scaling_group import ScalingGroup
from tests._fakes import FakeConnectClient, ScalingGroupClient


@pytest.mark.parametrize("inspection_fails", [False, True])
@pytest.mark.parametrize("volume_type", ["", VolumeMountType.CHALKFS.value])
def test_scaling_group_delete_cleans_up_lazy_volumes(inspection_fails, volume_type):
    current = VolumeMount("chalkcompute-sg-files-current", "/app", 7)
    historical = "chalkcompute-sg-files-old"
    revisions = sg_pb.ListScalingGroupRevisionsResponse(
        revisions=[
            sg_pb.ScalingGroupRevisionResponse(
                spec=sg_pb.ScalingGroupSpec(
                    container_spec=container_pb.ChalkContainerSpec(
                        volumes=[
                            container_pb.VolumeMount(
                                name=historical,
                                mount_path="/app",
                                version_id=7,
                                type=volume_type,
                            ),
                            container_pb.VolumeMount(
                                name="user-data", mount_path="/data"
                            ),
                            container_pb.VolumeMount(
                                name="chalkcompute-sg-files-scratch",
                                mount_path="/tmp",
                                type="empty_dir",
                            ),
                            container_pb.VolumeMount(
                                name="chalkcompute-sg-files-other",
                                mount_path="/other",
                                type="unknown",
                            ),
                        ]
                    )
                )
            )
        ]
    )
    sg = ScalingGroup(image="nginx:alpine")
    sg._scaling_group_id = "sg-1"
    sg._owned_volumes = [current]
    driver = MagicMock()
    sg._volume_driver = driver
    sg._client = MagicMock()
    sg._client.call.side_effect = [
        ValueError("invalid revision") if inspection_fails else revisions,
        sg_pb.DeleteScalingGroupResponse(),
    ]

    sg.delete()

    assert (
        sg._client.call.call_args.args[0]
        == sg._client.stub.return_value.delete_scaling_group
    )
    assert sg._client.call.call_args.args[1].id == "sg-1"
    deleted = [args.args[0] for args in driver.delete_volume.call_args_list]
    assert deleted == (
        [current.name] if inspection_fails else [current.name, historical]
    )
    assert sg._scaling_group_id is None
    assert sg._owned_volumes == []


def built_image(uri, volumes=()):
    return Image.from_json(
        json.dumps(
            {
                "schema_version": 1,
                "image_uri": uri,
                "volumes": [
                    {
                        "name": m.name,
                        "mount_path": m.mount_path,
                        "version_id": m.version_id,
                    }
                    for m in volumes
                ],
            }
        )
    )


def identity(value: int) -> int:
    return value


class Worker:
    @method
    def identity(self, value: int) -> int:
        return value


@pytest.mark.parametrize("materialized", [False, True])
@pytest.mark.parametrize("size_limit", [None, "64Mi"])
@pytest.mark.parametrize(
    "volume_type", [VolumeMountType.EMPTY_DIR, VolumeMountType.SHARED_MEMORY]
)
def test_round_trip_without_services(size_limit, volume_type, materialized):
    legacy = built_image("engine:1", (VolumeMount("assets", "/assets", 7),))
    assert json.loads(legacy.to_json())["volumes"] == [
        {"name": "assets", "mount_path": "/assets", "version_id": 7}
    ]
    scratch = VolumeMount("scratch", "/tmp", type=volume_type, size_limit=size_limit)
    spec = Image._from_built(
        "engine:1", [*legacy.volumes, scratch], materialized=materialized
    ).with_name("analytics", "analytics:v1")
    restored = Image.from_json(spec.to_json())
    assert restored.to_json() == spec.to_json()
    assert restored._publish_names == ("analytics:latest", "analytics:v1")
    assert restored._materialized == materialized
    assert Sandbox(image=Image.from_json(spec.to_json()))._referenced_volumes == list(
        spec.volumes
    )


@pytest.mark.parametrize(
    "change",
    [
        {"schema_version": 2},
        {"materialized": "false"},
        {"publish_names": "analytics"},
        {"publish_names": [123]},
        {"publish_names": [":v1"]},
        {"image_uri": ""},
        {"image_name": 7},
        {"image_name": ":v1"},
        {"volumes": {}},
        {"volumes": [None]},
        {"volumes": [{"name": "scratch", "mount_path": "/tmp", "type": "unknown"}]},
        {
            "volumes": [
                {
                    "name": "scratch",
                    "mount_path": "/tmp",
                    "type": "empty_dir",
                    "version_id": 7,
                }
            ]
        },
        {"volumes": [{"name": "assets", "mount_path": "/assets", "version_id": None}]},
        {"volumes": [{"name": "assets", "mount_path": "/assets", "version_id": -1}]},
        {"volumes": [{"name": "assets", "mount_path": "assets", "version_id": 7}]},
        {
            "volumes": [
                {
                    "name": "shm",
                    "mount_path": "/dev/shm",
                    "type": "shared_memory",
                    "version_id": 7,
                }
            ]
        },
    ],
)
def test_invalid_serialized_spec(change):
    data = json.loads(built_image("engine:1").to_json())
    data.update(change)
    with pytest.raises(ValueError):
        Image.from_json(json.dumps(data))


@pytest.mark.parametrize(
    "factory",
    [
        Sandbox,
        Container,
        ScalingGroup,
        partial(RemoteFunction, identity),
        partial(RemoteClass, Worker),
    ],
)
def test_image_build_across_surfaces(factory):
    asset = VolumeMount("assets", "/assets", 7)
    spec = built_image("engine:1", (asset,))
    scratch = VolumeMount(
        "scratch", "/tmp", type=VolumeMountType.EMPTY_DIR, size_limit="64Mi"
    )
    resource = factory(image=spec, volumes=[asset, ("saves", "/saves"), scratch])
    assert resource._image.as_image_uri_if_possible() == "engine:1"
    assert resource._referenced_volumes == [
        asset,
        VolumeMount("saves", "/saves"),
        scratch,
    ]
    with pytest.raises(ValueError, match="Conflicting"):
        factory(image=spec, volumes=[("other", "/assets")])

    nested = VolumeMount("nested", "/assets/subdir", 8)
    plain = factory(image=Image.base("engine:1"), volumes=[asset, nested])
    pinned = factory(image=spec, volumes=[nested])
    restored = factory(image=built_image("engine:1", (asset, nested)))
    assert (
        plain._referenced_volumes
        == pinned._referenced_volumes
        == restored._referenced_volumes
    )


@pytest.mark.parametrize("commands", [False, True])
def test_uri_builder_rejects_lazy_files_before_client_creation(
    tmp_path, monkeypatch, commands
):
    source = tmp_path / "bridge.py"
    source.write_text("pass")
    image = Image.base("engine:1").add_local_file(str(source), "/assets/bridge.py")
    if commands:
        image = image.run_commands("true")
    client = MagicMock()
    monkeypatch.setattr(_connect, "ConnectClient", client)
    with pytest.raises(ValueError, match=r"Image.build"):
        _connect.build_image_from_spec(image)
    client.assert_not_called()


def test_resolve_pins_ref_and_uploads(tmp_path, monkeypatch):
    source = tmp_path / "bridge.py"
    source.write_text("pass")
    image = Image.base("engine:1").add_local_file(str(source), "/assets/bridge.py")
    driver = MagicMock()
    driver._get_volume.return_value.version.version_id = 9
    driver._resolve_lazy_files.return_value = [
        VolumeMount("bridge-assets", "/assets", 11)
    ]
    context = MagicMock()
    context.__enter__.return_value = driver
    from_env = MagicMock(return_value=context)
    monkeypatch.setattr(_image_build.VolumeClient, "from_env", from_env)
    build_image = MagicMock(return_value="engine:1")
    monkeypatch.setattr(_image_build, "build_image", build_image)
    spec = image.build(
        name="bridge",
        volumes=[
            VolumeMount("models", "/models", ref_name="released"),
            VolumeMount(
                "scratch", "/tmp", type=VolumeMountType.EMPTY_DIR, size_limit="64Mi"
            ),
        ],
    )
    assert spec.volumes == (
        VolumeMount("models", "/models", 9),
        VolumeMount(
            "scratch", "/tmp", type=VolumeMountType.EMPTY_DIR, size_limit="64Mi"
        ),
        VolumeMount("bridge-assets", "/assets", 11),
    )
    from_env.assert_called_once_with(chalk_client=None)
    build_image.assert_called_once_with(
        driver._connect,
        image,
        poll_interval=0.5,
        timeout=600.0,
        materialize=False,
    )
    driver._get_volume.assert_called_once_with(
        "models", version_id=None, ref_name="released"
    )
    driver._resolve_lazy_files.assert_called_once_with(
        image,
        volume_name="bridge",
        poll_interval=0.5,
        timeout=600.0,
    )


def test_resolve_lazy_files_defaults_name(tmp_path, monkeypatch):
    source = tmp_path / "bridge.py"
    source.write_text("pass")
    image = Image.base("engine:1").add_local_file(str(source), "/assets/bridge.py")
    name = _image_build.default_source_volume_name(image)
    driver = MagicMock()
    driver._resolve_lazy_files.return_value = [VolumeMount(name, "/assets", 11)]
    context = MagicMock()
    context.__enter__.return_value = driver
    from_env = MagicMock(return_value=context)
    monkeypatch.setattr(_image_build.VolumeClient, "from_env", from_env)
    monkeypatch.setattr(_image_build, "build_image", MagicMock(return_value="engine:1"))

    spec = image.build()

    assert spec.volumes == (VolumeMount(name, "/assets", 11),)
    driver._resolve_lazy_files.assert_called_once_with(
        image, volume_name=name, poll_interval=0.5, timeout=600.0
    )


def test_default_source_volume_name_is_stable(tmp_path):
    source = tmp_path / "bridge.py"
    other = tmp_path / "other.py"
    source.write_text("old bridge")
    other.write_text("different bridge")
    recipe = Image.base("engine:1").env({"A": "1", "B": "2"})
    image = recipe.add_local_file(str(source), "/app/bridge.py")
    default_name = _image_build.default_source_volume_name
    name = default_name(image)

    assert re.fullmatch(r"chalkcompute-image-[0-9a-f]{12}", name)
    source.write_text("new bridge")
    assert default_name(image) == name
    assert default_name(recipe.add_local_file(str(other), "/app/bridge.py")) == name
    assert (
        default_name(
            Image.base("engine:1")
            .env({"B": "2", "A": "1"})
            .add_local_file(str(other), "/app/bridge.py")
        )
        == name
    )
    assert default_name(recipe.add_local_file(str(source), "/app/other.py")) != name
    for mode in (0, 0o644, 0o755):
        assert (
            default_name(
                recipe.add_local_file(str(source), "/app/bridge.py", mode=mode)
            )
            != name
        )
    assert default_name(image.run_commands("true")) != name

    first = image.add_local_file(str(other), "/app/other.py")
    second = recipe.add_local_file(str(other), "/app/other.py").add_local_file(
        str(source), "/app/bridge.py"
    )
    assert default_name(first) == default_name(second)
    assert default_name(first) != name


def test_resolve_invalid_mount_before_side_effects(tmp_path, monkeypatch):
    source = tmp_path / "bridge.py"
    source.write_text("pass")
    image = Image.base("engine:1").add_local_file(str(source), "/assets/bridge.py")
    from_env = MagicMock()
    monkeypatch.setattr(_image_build.VolumeClient, "from_env", from_env)
    with pytest.raises(ValueError, match="Conflicting"):
        image.build(
            name="bridge",
            volumes=[VolumeMount("other", "/assets")],
        )
    from_env.assert_not_called()


@pytest.mark.parametrize(
    "factory",
    [
        Sandbox,
        Container,
        ScalingGroup,
        partial(RemoteFunction, identity),
        partial(RemoteClass, Worker),
        lambda image: image.build(),
        lambda image: _connect.build_image_with_volumes(MagicMock(), image),
    ],
)
@pytest.mark.parametrize("mount_path", ["/assets", "/assets/./"])
def test_chained_files_reject_pinned_mount_conflicts(
    tmp_path, monkeypatch, factory, mount_path
):
    source = tmp_path / "new.txt"
    source.write_text("new content")
    original = built_image("engine:1", (VolumeMount("assets", mount_path, 7),))
    image = original.add_local_file(str(source), "/assets/new.txt")
    client = MagicMock(side_effect=AssertionError("unexpected volume client"))
    monkeypatch.setattr(_image_build.VolumeClient, "from_env", client)
    monkeypatch.setattr(_image_build.VolumeClient, "from_connect", client)

    with pytest.raises(
        ValueError, match="Conflicting volume mount destination: /assets"
    ):
        factory(image=image)
    client.assert_not_called()
    assert original.volumes == image.volumes


def test_local_files_cannot_share_mount_with_volume_named_source(tmp_path, monkeypatch):
    source = tmp_path / "new.txt"
    source.write_text("new content")
    image = Image.base("engine:1").add_local_file(str(source), "/assets/new.txt")
    client = MagicMock(side_effect=AssertionError("unexpected volume client"))
    monkeypatch.setattr(_image_build.VolumeClient, "from_env", client)

    with pytest.raises(
        ValueError, match="Conflicting volume mount destination: /assets"
    ):
        image.build(volumes=[("source", "/assets")])
    client.assert_not_called()


def test_resolved_assets_are_not_worker_owned():
    from chalkcompute._volume import cleanup_owned_volumes

    spec = built_image("engine:1", (VolumeMount("assets", "/assets", 7),))
    sandbox = Sandbox(image=spec)
    client = MagicMock()
    cleanup_owned_volumes(client, spec.volumes, sandbox._referenced_volumes)
    client.delete_volume.assert_not_called()


def test_scaling_group_cleanup_preserves_referenced_resolved_assets():
    asset = VolumeMount("scaling-group-files-shared", "/assets", 7)
    group = ScalingGroup(image=built_image("engine:1", (asset,)))
    driver = MagicMock()
    group._volume_driver = driver
    group._owned_volumes = [asset]
    group.delete()
    driver.delete_volume.assert_not_called()


def test_build_returns_new_image_and_chaining_requires_rebuild(monkeypatch):
    recipe = Image.base("engine:1")
    build = MagicMock(return_value=built_image("engine:built"))
    monkeypatch.setattr(_image_build, "build_image_snapshot", build)
    with pytest.raises(ValueError, match="build"):
        recipe.to_json()
    built = recipe.build()
    assert isinstance(built, Image)
    assert recipe.as_image_uri_if_possible() == "engine:1"
    assert built.as_image_uri_if_possible() == "engine:built"
    assert built.build().to_json() == built.to_json()
    build.assert_called_once()
    with pytest.raises(ValueError, match="build"):
        built.env({"MODE": "test"}).to_json()


@pytest.mark.parametrize("volumes", [None, [], iter(())])
def test_repeated_build_needs_no_services(monkeypatch, volumes):
    image = built_image("engine:1", (VolumeMount("assets", "/assets", 0),))
    build = MagicMock(side_effect=AssertionError("unexpected build"))
    monkeypatch.setattr(_image_build, "build_image_snapshot", build)

    repeated = image.build(
        volumes=volumes, chalk_client=object(), poll_interval=2, timeout=15
    )

    assert repeated is not image
    assert repeated.to_json() == image.to_json()
    build.assert_not_called()


@pytest.mark.parametrize("built", [False, True])
def test_source_name_requires_local_volume_files(monkeypatch, built):
    image = built_image("engine:1") if built else Image.base("engine:1")
    build = MagicMock(side_effect=AssertionError("unexpected build"))
    monkeypatch.setattr(_image_build, "build_image_snapshot", build)

    with pytest.raises(ValueError, match="requires local volume files"):
        image.build(name="renamed")
    build.assert_not_called()


def test_built_image_repr_distinguishes_pins_and_build_state():
    image = built_image("engine:1", (VolumeMount("assets", "/assets", 0),))
    assert repr(image) == "Image(base='engine:1', built=True, volumes=1)"
    assert repr(Image.base("engine:1")) == "Image(base='engine:1')"
    assert "volumes=1" in repr(image.run_commands("true"))
    assert "built=True" not in repr(image.run_commands("true"))


def test_chaining_preserves_pins_and_legacy_helpers_do_not_drop_them(monkeypatch):
    image = built_image("engine:1", (VolumeMount("assets", "/assets", 7),))
    extended = image.run_commands("true")
    assert extended.volumes == image.volumes
    assert Sandbox(image=extended)._referenced_volumes == list(image.volumes)
    with pytest.raises(ValueError, match="cannot preserve"):
        extended.to_proto()
    with pytest.raises(ValueError, match="Image.build"):
        _connect.build_image_from_spec(image)
    for pinned in (image, extended):
        with pytest.raises(ValueError, match="cannot preserve"):
            _connect.build_image(MagicMock(), pinned)
    assert _connect.build_image_with_volumes(MagicMock(), image) == (
        "engine:1",
        list(image.volumes),
    )
    recipe = Image.base("engine:1").env({"MODE": "test"})
    assert (
        Image.from_proto_bytes(recipe.to_proto().SerializeToString()).to_proto()
        == recipe.to_proto()
    )


@pytest.mark.parametrize("helper", ["snapshot", "legacy"])
def test_build_extended_image_preserves_existing_and_nested_content(
    tmp_path, monkeypatch, helper
):
    parent = VolumeMount("assets", "/assets", 7)
    child = VolumeMount("new-files", "/assets/subdir", 9)
    source = tmp_path / "extra.txt"
    source.write_text("extra")
    original = built_image("engine:1", (parent,))
    extended = original.run_commands("true").add_local_file(
        str(source), "/assets/subdir/extra.txt"
    )
    driver = MagicMock()
    driver._connect.call.return_value = SimpleNamespace(
        status="exists", image="engine:2"
    )
    driver._get_volume.return_value.version.version_id = 7
    driver._resolve_lazy_files.return_value = [child]
    driver.upload_lazy_files.return_value = [child]
    driver.__enter__.return_value = driver
    monkeypatch.setattr(_image_build.VolumeClient, "from_env", lambda **kwargs: driver)
    monkeypatch.setattr(
        _image_build.VolumeClient, "from_connect", lambda client: driver
    )

    if helper == "snapshot":
        result = extended.build(name="new-files")
        assert isinstance(result, Image)
        assert result.as_image_uri_if_possible() == "engine:2"
        mounts = list(result.volumes)
        assert Image.from_json(result.to_json()).volumes == result.volumes
    else:
        uri, mounts = _connect.build_image_with_volumes(driver._connect, extended)
        assert uri == "engine:2"

    assert mounts == [parent, child]
    request = driver._connect.call.call_args.args[1]
    assert request.image_spec.base_image == "engine:1"
    assert len(request.image_spec.steps) == 1
    assert original.volumes == extended.volumes == (parent,)
    with pytest.raises(ValueError, match="cannot preserve"):
        extended.to_proto()


@pytest.mark.parametrize(
    "factory", [partial(RemoteFunction, identity), partial(RemoteClass, Worker)]
)
@pytest.mark.parametrize("mount_path", ["/app", "/assets", "/app/data", "/app/tests"])
def test_deploy_with_pinned_content(factory, monkeypatch, mount_path):
    from pathlib import Path
    from protobuf import Oneof
    from chalkcompute import _function_deployment as deployment
    from chalkcompute._gen.chalk.externalfunctioncatalog.v1 import service_pb as pb
    from chalkcompute._gen.chalk.volume.v2 import volume_pb as volume_pb
    from tests.test_function_deployment import Client, complete

    monkeypatch.setenv("CHALK_FUNCTION_STRIP_SOURCE", "0")
    image = built_image("engine:1", (VolumeMount("content", mount_path, 7),))
    resource = factory(image=image, env={"PYTHONPATH": "/custom"})
    target = volume_pb.VolumeRef(name="server-owned", volume_id="env/immutable")

    def responses():
        yield pb.EnsureExternalFunctionResponse(
            result=Oneof(
                "missing_inputs",
                pb.MissingFunctionDeploymentInputs(
                    tree_digests=[
                        s.tree_digest for s in client.requests[-1].spec.sources
                    ],
                    upload_volume=target,
                ),
            )
        )
        yield complete()

    client = Client(responses())
    client._env_id = None
    resource._client = client
    sources = {}
    source_mount_paths = set()
    prepare = deployment._source_trees

    def prepare_sources(image):
        source_mount_paths.update(image.lazy_local_files_grouped_for_volume_mounts())
        sources.update(
            {file.dest: Path(file.src).read_bytes() for file in image.lazy_local_files}
        )
        return prepare(image)

    driver = MagicMock()
    monkeypatch.setattr(deployment, "_source_trees", prepare_sources)
    monkeypatch.setattr(deployment.VolumeClient, "from_connect", lambda client: driver)
    resource.deploy()
    request = client.requests[0]
    container = request.spec.version_spec.spec.container_spec
    mounts = {m.mount_path: (m.name, m.version_id) for m in container.volumes}
    relocated = mount_path == "/app" or (
        mount_path == "/app/tests" and isinstance(resource, RemoteFunction)
    )
    root = "/__chalk_source" if relocated else "/app"
    assert mounts == {mount_path: ("content", 7)}
    assert {s.mount_path for s in request.spec.sources} == source_mount_paths
    assert root in source_mount_paths
    assert all(
        path == root or path.startswith(root + "/") for path in source_mount_paths
    )
    resolved = {
        call.args[1].commit_id for call in driver._resolve_prepared.call_args_list
    }
    assert resolved == {s.tree_digest for s in request.spec.sources}
    assert all(
        call.args[0] == target.name for call in driver._resolve_prepared.call_args_list
    )
    assert not client.requests[1].supplied_inputs
    driver._resolve_lazy_files.assert_not_called()
    assert container.env_vars["PYTHONPATH"] == "/custom"
    assert f"export PYTHONPATH={root}" in " ".join(container.entrypoint)
    assert sources and all(path.startswith(root + "/") for path in sources)
    for path, source in sources.items():
        if path.endswith(".py"):
            compile(source, path, "exec")


@pytest.fixture
def image_client(monkeypatch):
    client = MagicMock()
    monkeypatch.setattr(_connect, "ConnectClient", MagicMock(return_value=client))
    return client


@pytest.mark.parametrize(
    "names,expected",
    [
        (("analytics",), ["analytics:latest"]),
        (("analytics:v1", "analytics"), ["analytics:v1", "analytics:latest"]),
    ],
)
def test_publish_built_image(names, expected, image_client):
    assert built_image("registry/image:pinned").publish(*names) is None
    method, request = image_client.call.call_args.args
    assert method == image_client.stub.return_value.publish_image_tags
    assert request.names == expected
    assert request.image.field == "image_ref"
    assert request.image.value == "registry/image:pinned"
    image_client.call.assert_called_once()
    image_client.close.assert_called_once()


@pytest.mark.parametrize(
    "image",
    [
        Image.debian_slim(),
        built_image("registry/image:pinned", (VolumeMount("assets", "/assets", 7),)),
    ],
)
def test_publish_rejects_unbuilt_or_volume_backed_image_before_auth(image, monkeypatch):
    factory = MagicMock()
    monkeypatch.setattr(_connect, "ConnectClient", factory)
    with pytest.raises(ValueError):
        image.publish("analytics")
    factory.assert_not_called()


@pytest.mark.parametrize("name", ["analytics", "analytics:v1"])
def test_from_name_returns_pinned_image(name, image_client, image_build_driver):
    image_client.call.return_value = image_pb.GetCustomImageBuildResponse(
        build=image_pb.CustomImageBuildSummary(
            content_hash="hash", image_ref="registry/image:pinned"
        )
    )
    image = Image.from_name(name)
    canonical = name if ":" in name else f"{name}:latest"
    assert image._built
    assert image.as_image_uri_if_possible() == "registry/image:pinned"
    method, request = image_client.call.call_args.args
    assert method == image_client.stub.return_value.get_custom_image_build
    assert request.identifier.field == "published_name"
    assert request.identifier.value == canonical
    image_client.close.assert_called_once()
    renamed = image.with_name("copy:v1")
    assert renamed._publish_names == ("copy:v1",)
    assert not image._publish_names
    for retained in [
        renamed,
        Image.from_json(renamed.to_json()),
        image.build(),
        Image.from_json(image.to_json()),
        image.build(volumes=[VolumeMount("assets", "/assets", 7)]),
    ]:
        normalized, _ = _image_build.normalize_image_volumes(retained, None)
        assert _image_build.selected_image_name(normalized) == canonical
        assert retained.as_image_uri_if_possible() == "registry/image:pinned"
    assert _image_build.selected_image_name(image.run_commands("echo derived")) is None


@pytest.mark.parametrize("moved", [False, True])
def test_remove_tags_is_one_conditional_batch(moved, image_client):
    image_client.call.side_effect = [
        image_pb.GetCustomImageBuildResponse(
            build=image_pb.CustomImageBuildSummary(content_hash="first-hash")
        ),
        image_pb.GetCustomImageBuildResponse(
            build=image_pb.CustomImageBuildSummary(content_hash="second-hash")
        ),
        _connect.ConnectError("reference changed")
        if moved
        else image_pb.RemoveImageTagsResponse(),
    ]
    if moved:
        with pytest.raises(_connect.ConnectError, match="reference changed"):
            Image.remove_tags("analytics:v1", "analytics:stable")
    else:
        Image.remove_tags("analytics:v1", "analytics:stable")
    first, second, removal = image_client.call.call_args_list
    assert first.args[1].identifier.value == "analytics:v1"
    assert second.args[1].identifier.value == "analytics:stable"
    assert removal.args[0] == image_client.stub.return_value.remove_image_tags
    assert removal.args[1].selector.field == "tags"
    assert [
        (tag.name, tag.expected_content_hash)
        for tag in removal.args[1].selector.value.tags
    ] == [
        ("analytics:v1", "first-hash"),
        ("analytics:stable", "second-hash"),
    ]
    image_client.close.assert_called_once()


def test_remove_name_sends_bare_selector_without_lookup(image_client):
    Image.remove_name("analytics")
    method, request = image_client.call.call_args.args
    assert method == image_client.stub.return_value.remove_image_tags
    assert request.selector.field == "name"
    assert request.selector.value == "analytics"
    image_client.call.assert_called_once()
    image_client.close.assert_called_once()


@pytest.mark.parametrize(
    "operation",
    [
        lambda: built_image("registry/image:pinned").publish(":v1"),
        lambda: Image.from_name("analytics:"),
        lambda: Image.remove_tags("analytics:v1:extra"),
        lambda: Image.remove_tags("analytics"),
        lambda: Image.remove_name("analytics:v1"),
        lambda: built_image("registry/image:pinned").publish("analytics", ":bad"),
        lambda: Image.debian_slim().build(publish_as=[":bad"]),
    ],
)
def test_image_name_validation_happens_before_auth(operation, monkeypatch):
    factory = MagicMock()
    monkeypatch.setattr(_connect, "ConnectClient", factory)
    with pytest.raises(ValueError):
        operation()
    factory.assert_not_called()


def test_runtime_plain_image_keeps_direct_reference():
    client = MagicMock()
    assert _connect.build_image(client, Image.base("python:3.12")) == "python:3.12"
    client.call.assert_not_called()


def test_notebook_image_uses_server_selected_runtime_and_preserves_layers():
    base = Image.notebook()
    image = base.pip_install(["pandas"]).run_commands("echo notebook")
    assert base.as_image_uri_if_possible() is None
    assert image.as_image_uri_if_possible() is None
    client = MagicMock()
    client.call.return_value = image_pb.GetOrBuildCustomImageResponse(
        status="exists", image="registry/custom:notebook"
    )
    assert (
        _connect.build_image(client, image, materialize=True)
        == "registry/custom:notebook"
    )
    request = client.call.call_args.args[1]
    assert (
        request.base_image_source
        == image_pb.CustomImageBaseImageSource.NOTEBOOK_RUNTIME
    )
    assert request.image_spec.base_image == ""
    assert len(request.image_spec.steps) == 2
    assert len(base.to_proto().steps) == 0


def test_function_and_class_images_reject_notebook_recipes():
    from chalkcompute._function import _make_base_image

    with pytest.raises(ValueError, match=r"Image.notebook\(\).*Functions or Classes"):
        _make_base_image(Image.notebook().pip_install(["pandas"]))


@pytest.fixture
def image_build_driver(monkeypatch):
    driver = MagicMock()
    driver._get_volume.return_value.version.version_id = 7
    driver._connect.call.return_value = image_pb.GetOrBuildCustomImageResponse(
        status="exists", image="registry/custom:materialized"
    )
    context = MagicMock()
    context.__enter__.return_value = driver
    monkeypatch.setattr(
        _image_build.VolumeClient, "from_env", MagicMock(return_value=context)
    )
    return driver


@pytest.mark.parametrize("volumes", [[], [VolumeMount("models", "/models", 7)]])
def test_plain_build_skips_builder_and_explains_publish_requirement(
    volumes, image_build_driver, monkeypatch
):
    auth = MagicMock()
    monkeypatch.setattr(_connect, "ConnectClient", auth)
    image = Image.base("python:3.12").build(volumes=volumes, publish_as=[])
    restored = Image.from_json(image.build().to_json())
    assert restored.as_image_uri_if_possible() == "python:3.12"
    assert restored.volumes == tuple(volumes)
    image_build_driver._connect.call.assert_not_called()
    with pytest.raises(ValueError, match=r"build\(materialize=True\)"):
        restored.publish("analytics")
    auth.assert_not_called()


@pytest.mark.parametrize(
    "already_built,publish_as",
    [
        (True, None),
        (False, ["analytics:v1", "analytics"]),
        (True, ["analytics:v1", "analytics"]),
    ],
)
def test_materialize_promotes_plain_build_and_remains_publishable(
    already_built, publish_as, image_build_driver, image_client
):
    recipe = Image.base("python:3.12")
    if already_built:
        recipe = recipe.build()
    built = recipe.build(materialize=publish_as is None, publish_as=publish_as)
    restored = Image.from_json(built.build().to_json())
    if publish_as is None:
        restored.publish("analytics")
    image_build_driver._connect.call.assert_called_once()
    assert (
        image_build_driver._connect.call.call_args.args[1].image_spec.base_image
        == "python:3.12"
    )
    request = image_client.call.call_args.args[1]
    assert request.image.value == "registry/custom:materialized"
    assert request.names == (
        ["analytics:v1", "analytics:latest"] if publish_as else ["analytics:latest"]
    )
    image_client.call.assert_called_once()
    assert not recipe._materialized


@pytest.mark.parametrize(
    "recipe",
    [
        Image.base("python:3.12").pip_install(["pandas"]),
        Image.notebook(),
    ],
)
def test_layered_and_notebook_builds_are_publishable_without_materialize(
    recipe, image_build_driver, image_client
):
    image = recipe.build()
    image.publish("analytics")
    image_build_driver._connect.call.assert_called_once()
    image_client.call.assert_called_once()


@pytest.mark.parametrize("source", ["explicit", "pinned", "file", "directory"])
def test_build_publish_rejects_volume_inputs_before_remote_work(
    source, tmp_path, monkeypatch
):
    build = MagicMock(side_effect=AssertionError("unexpected remote build"))
    monkeypatch.setattr(_image_build, "build_image_snapshot", build)
    image = Image.debian_slim()
    volumes = None
    if source == "explicit":
        volumes = iter([VolumeMount("assets", "/assets")])
    elif source == "pinned":
        image = Image._from_built(
            "python:3.12", [VolumeMount("assets", "/assets", 7)], materialized=False
        )
    else:
        path = tmp_path / "asset.txt"
        path.write_text("asset")
        image = (
            image.add_local_file(path, "/assets/asset.txt")
            if source == "file"
            else image.add_local_dir(tmp_path, "/assets")
        )
    with pytest.raises(ValueError, match='strategy="copy"'):
        image.build(volumes=volumes, publish_as=["analytics"])
    build.assert_not_called()


@pytest.mark.parametrize("directory", [False, True])
def test_build_publish_accepts_copied_local_files(
    directory, tmp_path, image_build_driver, image_client
):
    path = tmp_path / "asset.txt"
    path.write_text("asset")
    image = Image.debian_slim()
    image = (
        image.add_local_dir(tmp_path, "/assets", strategy="copy")
        if directory
        else image.add_local_file(path, "/assets/asset.txt", strategy="copy")
    )
    image.build(publish_as=["analytics"])
    image_build_driver._connect.call.assert_called_once()
    image_client.call.assert_called_once()


def test_build_publish_failure_can_retry_completed_artifact(image_client, monkeypatch):
    build = MagicMock()
    monkeypatch.setattr(_image_build, "build_image_snapshot", build)
    image_client.call.side_effect = [
        _connect.ConnectError("retry publication"),
        image_pb.PublishImageTagsResponse(),
    ]
    completed = built_image("registry/image:built")
    with pytest.raises(_connect.ConnectError, match="retry publication"):
        completed.build(publish_as=["analytics"])
    retried = completed.build(publish_as=["analytics"])
    assert retried.as_image_uri_if_possible() == "registry/image:built"
    build.assert_not_called()
    assert image_client.call.call_count == image_client.close.call_count == 2


@pytest.mark.parametrize("factory", [Sandbox, Container, ScalingGroup])
def test_workload_creation_retains_selected_name_and_pinned_ref(factory, image_client):
    image_client.call.return_value = image_pb.GetCustomImageBuildResponse(
        build=image_pb.CustomImageBuildSummary(image_ref="registry/image:pinned")
    )
    image = Image.from_json(Image.from_name("analytics").build().to_json())
    # Moving the alias after resolution must not change the launch or trigger a lookup.
    image_client.call.return_value = image_pb.GetCustomImageBuildResponse(
        build=image_pb.CustomImageBuildSummary(image_ref="registry/image:moved")
    )
    if factory is Sandbox:
        with SandboxClient() as client:
            stub = MagicMock()
            stub.create_sandbox.return_value = sandbox_pb.CreateSandboxResponse(
                sandbox=sandbox_pb.SandboxInfo(id="sandbox-1")
            )
            client._stub = stub
            client.create(image=image, wait=False)
        spec = stub.create_sandbox.call_args.args[0].source.value
    else:
        resource = factory(image=image, name="named-image-test")
        if factory is ScalingGroup:
            client = ScalingGroupClient()
            resource._client = client
            resource.deploy()
            spec = client.requests[0].spec.container_spec
        else:
            client = FakeConnectClient()
            resource._client = client
            resource.run()
            spec = client.calls[0].request.container.spec
    decoded = container_pb.ChalkContainerSpec.from_binary(spec.to_binary())
    assert decoded.image == "registry/image:pinned"
    assert decoded.image_name == "analytics:latest"
    image_client.call.assert_called_once()


@pytest.mark.parametrize("materialized", [False, True])
def test_with_name_is_local_immutable_metadata(materialized, monkeypatch):
    monkeypatch.setattr(
        _connect,
        "ConnectClient",
        MagicMock(side_effect=AssertionError("unexpected auth")),
    )
    original = (
        built_image("registry/image:pinned") if materialized else Image.debian_slim()
    )
    named = original.with_name("analytics", "analytics:v1", "analytics")
    assert not original._publish_names
    assert named._publish_names == ("analytics:latest", "analytics:v1")
    assert named.to_proto() == original.to_proto()
    assert named._materialized == original._materialized
    assert named._built == original._built
    assert named.pip_install(["pandas"])._publish_names == named._publish_names
    with pytest.raises(ValueError):
        original.with_name(":bad")


def test_build_publishes_pending_and_explicit_names_in_one_batch(
    image_build_driver, image_client
):
    recipe = Image.debian_slim().with_name("analytics")
    built = recipe.build(publish_as=["analytics:v1"])
    image_build_driver._connect.call.assert_called_once()
    image_client.call.assert_called_once()
    request = image_client.call.call_args.args[1]
    assert request.image.value == built._base_image == "registry/custom:materialized"
    assert request.names == ["analytics:latest", "analytics:v1"]
    assert not built._publish_names


@pytest.mark.parametrize("status", ["exists", "building", "failed"])
def test_workload_build_publishes_pending_names_only_after_success(status, monkeypatch):
    client = MagicMock()
    client.call.return_value = image_pb.GetOrBuildCustomImageResponse(
        status=status, image="registry/image:built", build_id="build", error="failed"
    )
    wait = MagicMock(return_value="registry/image:built")
    monkeypatch.setattr(_connect, "wait_for_image_build", wait)
    image = Image.debian_slim().with_name("analytics")
    if status == "failed":
        with pytest.raises(_connect.ConnectError, match="Image build failed"):
            _connect.build_image(client, image)
        assert client.call.call_count == 1
    else:
        assert _connect.build_image(client, image) == "registry/image:built"
        assert client.call.call_count == 2
        request = client.call.call_args.args[1]
        assert request.image.value == "registry/image:built"
        assert request.names == ["analytics:latest"]
    assert wait.call_count == (status == "building")
