"""Local preparation and the shared function/class ensure protocol."""

from __future__ import annotations

import os
import posixpath
import time
import uuid
from collections.abc import Generator, Iterable, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING

from connectrpc.code import Code
from connectrpc.errors import ConnectError as ConnectRpcError

from chalkcompute._connect import (
    ConnectClient,
    ConnectError,
    publish_image_names,
    wait_for_image_build,
)
from chalkcompute._gen.chalk.externalfunctioncatalog.v1 import (
    service_connect,
    service_pb,
)
from chalkcompute._image import Image
from chalkcompute._naming import (
    distinct_function_label,
    sanitize_dns_label,
    validate_dns_label,
)
from chalkcompute._quota_error import QuotaExceededError, _translate_quota_error
from chalkcompute._volume import (
    VolumeClient,
    VolumeMount,
    VolumeError,
    _prepare_source_files,
)


if TYPE_CHECKING:
    from chalkcompute._native import PreparedFiles


def _paths_overlap(left: str, right: str) -> bool:
    left, right = posixpath.normpath(left), posixpath.normpath(right)
    return (
        left == right
        or left.startswith(right.rstrip("/") + "/")
        or right.startswith(left.rstrip("/") + "/")
    )


def function_source_root(
    image: Image | None,
    referenced: Sequence[VolumeMount],
    *,
    package: str | None = None,
) -> str:
    """Select a source directory without covering mounted application content."""
    occupied = {posixpath.normpath(mount.mount_path) for mount in referenced}
    if "/" in occupied:
        raise ValueError("A root volume mount leaves no location for function sources")
    generated_paths = {"/app"}
    if package is not None:
        generated_paths.add(f"/app/{package}")
    if not occupied & generated_paths:
        return "/app"
    occupied.update(image.lazy_local_files_grouped_for_volume_mounts() if image else ())
    return _unoccupied_source_root(occupied)


def _unoccupied_source_root(occupied: Iterable[str]) -> str:
    """A source directory that neither contains nor sits inside an occupied path."""
    occupied = set(occupied)
    root = "/__chalk_source"
    suffix = 0
    while any(_paths_overlap(root, path) for path in occupied):
        suffix += 1
        root = f"/__chalk_source_{suffix}"
    return root


def resolve_function_volumes(
    *,
    image: Image,
    referenced: Sequence[VolumeMount],
) -> list[VolumeMount]:
    """Validate explicit mounts without allocating function storage."""
    source_paths = set(image.lazy_local_files_grouped_for_volume_mounts())
    overlap = source_paths & {mount.mount_path for mount in referenced}
    if overlap:
        raise ValueError(f"Source mount overlaps a user volume at {min(overlap)!r}")
    return list(referenced)


def _source_trees(
    image: Image,
) -> tuple[list[service_pb.FunctionSourceMount], dict[str, PreparedFiles]]:
    """Identify each source root by the commit ID of its file tree."""
    mounts = []
    prepared_by_digest = {}
    for mount_path, prepared in _prepare_source_files(image):
        prepared_by_digest[prepared.commit_id] = prepared
        mounts.append(
            service_pb.FunctionSourceMount(
                tree_digest=prepared.commit_id, mount_path=mount_path
            )
        )
    return mounts, prepared_by_digest


def _source_manifests(
    mounts: list[service_pb.FunctionSourceMount],
    prepared_by_digest: dict[str, PreparedFiles],
) -> tuple[
    list[service_pb.FunctionSourceMount],
    dict[str, service_pb.FunctionSourceManifest],
    dict[str, PreparedFiles],
]:
    """Describe the same sources for servers that only accept manifests."""
    manifest_mounts = []
    manifests = {}
    prepared_by_content = {}
    for mount in mounts:
        prepared = prepared_by_digest[mount.tree_digest]
        data = prepared.source_manifest()
        manifest = service_pb.FunctionSourceManifest(
            tree_digest=data["tree_digest"],
            files=[service_pb.FunctionSourceFile(**file) for file in data["files"]],
        )
        manifests[manifest.tree_digest] = manifest
        for file in manifest.files:
            prepared_by_content[file.content_digest] = prepared
        manifest_mounts.append(
            service_pb.FunctionSourceMount(
                tree_digest=manifest.tree_digest, mount_path=mount.mount_path
            )
        )
    return manifest_mounts, manifests, prepared_by_content


def _manifest_inputs(
    volume_client: VolumeClient,
    missing: service_pb.MissingFunctionDeploymentInputs,
    manifests: dict[str, service_pb.FunctionSourceManifest],
    prepared_by_content: dict[str, PreparedFiles],
) -> service_pb.FunctionDeploymentInputs:
    """Supply the manifests and digest-staged files an old server asked for."""
    supplied = service_pb.FunctionDeploymentInputs(
        manifests=[manifests[digest] for digest in missing.tree_digests],
    )
    if missing.file_digests:
        if missing.upload_volume is None:
            raise ConnectError("Source upload response omitted its volume")
        groups: dict[PreparedFiles, list[str]] = {}
        for digest in missing.file_digests:
            groups.setdefault(prepared_by_content[digest], []).append(digest)
        intent = volume_client._stage_source_inputs(missing.upload_volume.name, groups)
        if intent.deltas is None or intent.deltas.field != "path_deltas":
            raise ConnectError("Source upload did not produce file deltas")
        supplied.files = intent.deltas.value.upserts
        supplied.uploaded_objects = intent.uploaded_object_references
        supplied.upload_volume = missing.upload_volume
    return supplied


@contextmanager
def _retrying_volume_errors(poll_interval: float) -> Generator[None, None, None]:
    """Swallow a transient upload failure; the next ensure call asks again."""
    try:
        yield
    except VolumeError as exc:
        if exc.code not in ("unavailable", "deadline_exceeded", "resource_exhausted"):
            raise
        time.sleep(poll_interval)


def _upload_source_trees(
    volume_client: VolumeClient,
    missing: service_pb.MissingFunctionDeploymentInputs,
    prepared_by_digest: dict[str, PreparedFiles],
    *,
    deadline: float,
    poll_interval: float,
) -> None:
    """Commit the trees the server asked for to the volume it allocated.

    Each tree is committed under its digest. The next ensure call finds it.
    """
    if missing.upload_volume is None:
        raise ConnectError("Source upload response omitted its volume")
    for digest in missing.tree_digests:
        volume_client._resolve_prepared(
            missing.upload_volume.name,
            prepared_by_digest[digest],
            timeout=max(0.1, deadline - time.monotonic()),
            poll_interval=poll_interval,
        )


def _wait_for_pending_build(
    client: ConnectClient,
    build_id: str,
    *,
    deadline: float,
    poll_interval: float,
    progress_parent: str | None = None,
) -> None:
    try:
        wait_for_image_build(
            client,
            build_id,
            poll_interval=poll_interval,
            timeout=max(0.0, deadline - time.monotonic()),
            progress_parent=progress_parent,
        )
    except ConnectRpcError as exc:
        if exc.code != Code.NOT_FOUND:
            raise
        # Workflow retention is independent of image retention. Ensure
        # can resolve the finished image or submit a replacement build.


def use_catalog_group_names(client: ConnectClient) -> bool:
    """Opt in only authenticated environments verified by the operator."""
    supported = os.environ.get("CHALK_FUNCTION_GROUP_ALLOCATION_ENVIRONMENTS", "")
    if not supported:
        return False
    client._ensure_auth()
    return bool(client._env_id) and client._env_id in {
        env.strip() for env in supported.split(",")
    }


def function_group_name(
    name: str, environment_id: str | None, *, automatic: bool
) -> str | None:
    if automatic:
        return None
    try:
        label = sanitize_dns_label(name)
    except ValueError:
        return distinct_function_label(name, environment_id)
    if len(label) < 3:
        return distinct_function_label(name, environment_id)
    validate_dns_label(label, environment_id)
    return label


def _resolve_group_conflict(
    client: ConnectClient, function_name: str, proposed: str
) -> str | None:
    stub = client.stub(service_connect.ExternalFunctionCatalogServiceClientSync)
    try:
        response = client.call(
            stub.get_external_function,
            service_pb.GetExternalFunctionRequest(function_name=function_name),
        )
    except ConnectRpcError as exc:
        if exc.code not in (Code.NOT_FOUND, Code.FAILED_PRECONDITION):
            raise
        return distinct_function_label(function_name, client._env_id)
    parent = response.external_function
    if parent is None or parent.current_version is None:
        return None
    stored = parent.current_version.scaling_group_name
    return stored if stored and stored != proposed else None


def ensure_external_function(
    client: ConnectClient,
    *,
    function_name: str,
    image: Image,
    version_spec: service_pb.ExternalFunctionVersionSpec,
    local_secrets: dict[str, str],
    force_new_version: bool,
    poll_interval: float,
    timeout: float,
    progress_parent: str | None = None,
    image_ref: str | None = None,
) -> service_pb.EnsuredExternalFunction:
    stub = client.stub(service_connect.ExternalFunctionCatalogServiceClientSync)
    deadline = time.monotonic() + timeout
    sources, prepared_by_digest = _source_trees(image)
    manifests: dict[str, service_pb.FunctionSourceManifest] | None = None
    prepared_by_content: dict[str, PreparedFiles] = {}
    spec = service_pb.DesiredFunctionSpec(
        version_spec=version_spec,
        image=Image.base(image_ref).to_proto() if image_ref else image.to_proto(),
        local_secrets=local_secrets,
        sources=sources,
    )
    request = service_pb.EnsureExternalFunctionRequest(
        request_id=str(uuid.uuid4()),
        function_name=function_name,
        spec=spec,
        force_new_version=force_new_version,
    )
    container = (
        version_spec.spec.container_spec if version_spec.spec is not None else None
    )
    can_retry_name = container is not None and bool(container.name)
    while time.monotonic() < deadline:
        try:
            with _translate_quota_error(QuotaExceededError):
                response = client.call(
                    stub.ensure_external_function,
                    request,
                    # A cold request can verify a large upload and publish it. A
                    # fixed short RPC timeout would repeatedly discard that work.
                    timeout=max(0.1, deadline - time.monotonic()),
                )
        except ConnectRpcError as exc:
            if (
                can_retry_name
                and container is not None
                and exc.code == Code.FAILED_PRECONDITION
                and (
                    "is already bound to external function" in str(exc)
                    or "is standalone and cannot be adopted" in str(exc)
                    or "is bound to scaling group" in str(exc)
                )
            ):
                can_retry_name = False
                alternate = _resolve_group_conflict(
                    client, function_name, container.name
                )
                if alternate and alternate != container.name:
                    # A new explicit group changes legacy request identity.
                    spec = service_pb.DesiredFunctionSpec.from_binary(spec.to_binary())
                    assert (
                        spec.version_spec
                        and spec.version_spec.spec
                        and spec.version_spec.spec.container_spec
                    )
                    spec.version_spec.spec.container_spec.name = alternate
                    request.spec = spec
                    request.request_id = str(uuid.uuid4())
                    request.supplied_inputs = None
                    continue
            if exc.code not in (Code.UNAVAILABLE, Code.DEADLINE_EXCEEDED):
                raise
            time.sleep(poll_interval)
            continue
        if response.result is None:
            raise ConnectError("Ensure response omitted its result")
        if response.result.field == "complete":
            result = response.result.value
            if image._publish_names:
                group = result.scaling_group
                published_ref = (
                    group.spec.container_spec.image
                    if group is not None
                    and group.spec is not None
                    and group.spec.container_spec is not None
                    else ""
                )
                try:
                    if not published_ref:
                        raise ConnectError(
                            "Deployment response omitted the image reference"
                        )
                    publish_image_names(client, published_ref, image._publish_names)
                except Exception as exc:
                    raise ConnectError(
                        f"Function {function_name!r} was registered, but publishing image "
                        f"names {', '.join(image._publish_names)} failed. "
                        "The registered version was not rolled back; readiness has not "
                        "been checked. Retry deployment to reuse completed artifacts "
                        "and retry publishing. "
                        f"Image reference: {published_ref or 'missing from response'}. {exc}"
                    ) from exc
            return result
        if response.result.field == "missing_inputs":
            missing = response.result.value
            if manifests is None and missing.upload_volume is None:
                # Old servers need source_manifest and select_by_digest, so keep the chalk_volume_client pin before chalk-private#52666 until this fallback is removed.
                manifest_sources, manifests, prepared_by_content = _source_manifests(
                    sources, prepared_by_digest
                )
                spec.sources = manifest_sources
                # The server rejects a changed spec under the same request ID.
                request.request_id = str(uuid.uuid4())
                request.supplied_inputs = None
                continue
            volume_client = VolumeClient.from_connect(client)
            with _retrying_volume_errors(poll_interval):
                if manifests is not None:
                    request.supplied_inputs = _manifest_inputs(
                        volume_client, missing, manifests, prepared_by_content
                    )
                    continue
                _upload_source_trees(
                    volume_client,
                    missing,
                    prepared_by_digest,
                    deadline=deadline,
                    poll_interval=poll_interval,
                )
            continue
        if response.result.field == "pending_image_build":
            _wait_for_pending_build(
                client,
                response.result.value.build_id,
                deadline=deadline,
                poll_interval=poll_interval,
                progress_parent=progress_parent,
            )
        else:
            raise ConnectError("Ensure response omitted its result")
    raise ConnectError(f"Function deployment timed out after {timeout}s")
