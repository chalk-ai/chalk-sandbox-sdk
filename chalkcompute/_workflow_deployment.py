"""Group a workflow's tasks by hardware and deploy it through GetOrCreateWorkflow."""

from __future__ import annotations

import email
import importlib.metadata
import inspect
import os
import posixpath
import re
import shlex
import sys
import time
import uuid
import warnings
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import ROUND_CEILING, Decimal
from typing import TYPE_CHECKING, Any, cast

from protobuf.wkt import Duration
from protobuf.wkt.google.protobuf.struct_pb import Struct

from chalkcompute._connect import ConnectClient, ConnectError
from chalkcompute._chalk_identity import ChalkIdentity, validate_chalk_identity
from chalkcompute._containerspec import ContainerSpec
from chalkcompute._deployment_proto import scaling_spec
from chalkcompute._function import (
    _check_direct_run_from_package,
    _deploy_module_name,
    _package_dir_for_module,
)
from chalkcompute._function_deployment import (
    _retrying_volume_errors,
    _source_trees,
    _unoccupied_source_root,
    _upload_source_trees,
    _wait_for_pending_build,
)
from chalkcompute._gen.chalk.externalfunctioncatalog.v1 import service_pb as function_pb
from chalkcompute._gen.chalk.scalinggroup.v1 import service_pb as sg_pb
from chalkcompute._gen.chalk.workflowcatalog.v1 import service_connect, service_pb
from chalkcompute._image import Image
from chalkcompute._local_dev import _LOCAL_WHEEL_ENV_VAR
from chalkcompute._quota_error import QuotaExceededError, _translate_quota_error
from chalkcompute._remote_workflow import _is_transient
from chalkcompute._volume import VolumeClient
from chalkcompute._workflow import WorkflowError
from chalkcompute.workflows._manifest import (
    MANIFEST_PATH,
    RUNTIME_DIR,
    Manifest,
    write_manifest,
)

if TYPE_CHECKING:
    from datetime import timedelta

    from chalkcompute._native import PreparedFiles
    from chalkcompute._workflow_definition import Schedule
    from chalkcompute.workflows._definitions import TaskDefinition, WorkflowDefinition

_QUANTITY_RE = re.compile(r"(\d+(?:\.\d*)?|\.\d+)(m|[kMGTPE]|[KMGTPE]i)?")
_SUFFIXES = {
    **{f"{unit}i": 1024**power for power, unit in enumerate("KMGTPE", start=1)},
    **{unit: 1000**power for power, unit in enumerate("kMGTPE", start=1)},
}


def _parse_quantity(name: str, value: object) -> Decimal:
    match = None
    if isinstance(value, (str, int, float)) and not isinstance(value, bool):
        match = _QUANTITY_RE.fullmatch(str(value).strip())
    # "512m" of memory is half a byte; whoever wrote it meant "512Mi".
    if match is None or (name == "memory" and match[2] == "m"):
        example = "'2' or '500m'" if name == "cpu" else "'2Gi' or '512Mi'"
        raise ValueError(f"{name} must be a quantity such as {example}, got {value!r}")
    number, suffix = match.groups()
    scale = Decimal("0.001") if suffix == "m" else _SUFFIXES.get(suffix, 1)
    quantity = Decimal(number) * scale
    if quantity <= 0:
        raise ValueError(f"{name} must be greater than 0, got {value!r}")
    return quantity


def normalize_cpu(value: str | int | float) -> str:
    """Spell equal CPU amounts the same: ``1``, ``"1"`` and ``"1000m"`` are ``"1"``."""
    millis = int(
        (_parse_quantity("cpu", value) * 1000).to_integral_value(ROUND_CEILING)
    )
    return str(millis // 1000) if millis % 1000 == 0 else f"{millis}m"


def normalize_memory(value: str) -> str:
    """Spell equal memory amounts the same: ``"1024Mi"`` and ``"1Gi"`` are ``"1Gi"``."""
    if not isinstance(value, str):
        # A bare number is a count of bytes, which is never what was meant.
        raise TypeError(f"memory must be a string such as '2Gi', got {value!r}")
    size = int(_parse_quantity("memory", value).to_integral_value(ROUND_CEILING))
    spellings = [str(size)] + [
        f"{size // scale}{suffix}"
        for suffix, scale in _SUFFIXES.items()
        if size % scale == 0
    ]
    return min(spellings, key=len)


@dataclass(frozen=True)
class Resources:
    """The hardware, image and identity a decorator asked for. None means not set."""

    image: Image | None = None
    cpu: str | None = None
    memory: str | None = None
    gpu: str | None = None
    # False asks for no Chalk credentials, which None would inherit.
    chalk_identity: bool | ChalkIdentity | None = None

    @classmethod
    def create(
        cls,
        *,
        image: Image | None,
        cpu: str | int | float | None,
        memory: str | None,
        gpu: str | None,
        chalk_identity: bool | ChalkIdentity | None = None,
    ) -> Resources:
        ContainerSpec.validate_fields(gpu=gpu)
        # Workers run as the principal that deployed them, as functions do.
        validate_chalk_identity(chalk_identity, allow_sandbox=False)
        if image is not None:
            if not isinstance(image, Image):
                raise TypeError(f"image must be an Image, got {image!r}")
            if image._base_image_source is not None:
                raise ValueError(
                    "Image.notebook() recipes cannot be used to deploy workflows. "
                    + "Use Image.debian_slim() or another concrete base image instead."
                )
            if image._publish_names:
                raise ValueError(
                    "Workflow deploys don't publish image names. Remove .with_name() "
                    + "here, and publish the image from a separate script if needed."
                )
        return cls(
            image=image,
            cpu=None if cpu is None else normalize_cpu(cpu),
            memory=None if memory is None else normalize_memory(memory),
            gpu=gpu,
            chalk_identity=chalk_identity,
        )

    def inherit(self, parent: Resources) -> Resources:
        """Fill the options left unset from the workflow's own."""
        return Resources(
            image=self.image if self.image is not None else parent.image,
            cpu=self.cpu if self.cpu is not None else parent.cpu,
            memory=self.memory if self.memory is not None else parent.memory,
            gpu=self.gpu if self.gpu is not None else parent.gpu,
            chalk_identity=self.chalk_identity
            if self.chalk_identity is not None
            else parent.chalk_identity,
        )


@dataclass
class WorkflowDeployment:
    """One GetOrCreateWorkflow request and the local files it refers to."""

    request: service_pb.GetOrCreateWorkflowRequest
    prepared_by_digest: dict[str, PreparedFiles]


def _duration(value: timedelta | None) -> Duration | None:
    return None if value is None else Duration.from_timedelta(value)


def _package_dir(fn: Callable[..., Any]) -> str | None:
    """Directory of the top-level package ``fn`` is in, or None in a loose script."""
    module_name = _deploy_module_name(fn)
    if "." not in module_name and hasattr(sys.modules.get(module_name), "__path__"):
        # Defined in a top-level package's own __init__.py.
        return os.path.dirname(os.path.abspath(inspect.getfile(inspect.unwrap(fn))))
    return _package_dir_for_module(module_name)


def _may_install_modules(image: Image) -> bool:
    """Whether ``image`` could hold modules other than the local files added to it."""
    return (
        not image._base_image.startswith("python:")
        or bool(image._env)
        or any(step.step and step.step.field != "add_file" for step in image._steps)
    )


def _check_task_imports(
    fn: Callable[..., Any],
    name: str,
    tasks: Sequence[TaskDefinition[Any, Any]],
    images: Sequence[Image],
) -> None:
    """Raise when the workflow's module imports a task from a file that won't ship.

    Only its package, or the script itself, ships, so every worker would fail on
    the import. Warn instead when the image might have the module installed.
    """
    script = os.path.abspath(inspect.getfile(inspect.unwrap(fn)))
    shipped = _package_dir(fn) or script
    imported = {id(value) for value in inspect.unwrap(fn).__globals__.values()}
    for task in tasks:
        module_name = task.fn.__module__
        parts = module_name.split(".")
        # "import pkg.tasks" puts only pkg in the script's globals.
        modules = [sys.modules.get(".".join(parts[: i + 1])) for i in range(len(parts))]
        path = os.path.abspath(task.filename)
        if (
            path == shipped
            or path.startswith(os.path.join(shipped, ""))
            or "site-packages" in path.split(os.sep)
            or not {id(value) for value in (task, *modules) if value} & imported
        ):
            continue
        without = [i for i in images if parts[0] not in i._app_module_names()]
        if not without:
            continue
        message = (
            f"Workflow {name!r} uses task {task.name!r} from {path}, but only "
            + f"{shipped} is deployed, so workers can't import it unless their image "
            + "has it installed. Move both into one package, or add "
            + f".add_local_python_source({parts[0]!r}) to the image= of the workflow "
            + "and of every task that sets one."
        )
        if not all(_may_install_modules(image) for image in without):
            raise WorkflowError(message)
        warnings.warn(message, stacklevel=2)


def _workflow_source(
    fn: Callable[..., Any], name: str, occupied: Sequence[str]
) -> tuple[Image, Manifest]:
    """Collect the files the workflow's module needs, as functions do.

    A workflow in a package ships its whole top-level package, so imports of
    sibling modules work. A loose script ships as a single file. The manifest
    says what the worker imports, and from where.
    """
    module_name = _deploy_module_name(fn)
    package_dir = _package_dir(fn)
    source_file = inspect.getfile(inspect.unwrap(fn))
    if not os.path.isfile(source_file):
        raise WorkflowError(
            f"Workflow {name!r} has no source file to deploy: {source_file!r} isn't a "
            + "file. Define workflows in a .py file, not in a notebook or a REPL."
        )
    package = "" if package_dir is None else module_name.split(".")[0]
    root = "/app"
    if posixpath.join(root, package).rstrip("/") in occupied:
        # An image already puts files there, and one path can't hold two mounts.
        root = _unoccupied_source_root(occupied)
    # Only a holder for the files: each group sends its own image.
    files = Image("scratch")
    if package_dir is not None:
        files = files.add_local_dir(
            package_dir,
            posixpath.join(root, package),
            exclude=["**/__pycache__/**", "**/*.pyc"],
        )
        return files, Manifest(module=module_name, path=root)
    _check_direct_run_from_package(fn, name, kind="Workflow")
    files = files.add_local_file(
        os.path.abspath(source_file),
        posixpath.join(root, os.path.basename(source_file)),
    )
    stem, extension = os.path.splitext(os.path.basename(source_file))
    if extension != ".py" or not stem.isidentifier() or stem in sys.stdlib_module_names:
        # Workers import the script by its name, which must be a module name
        # that the standard library doesn't already use.
        raise WorkflowError(
            f"Workflow {name!r} is in {source_file}, which workers can't import by "
            + "name. Rename it to a .py file whose name uses letters, digits and "
            + "underscores, doesn't start with a digit, and isn't the name of a "
            + "standard library module."
        )
    return files, Manifest(module=stem, path=root)


def _sdk_version() -> str:
    return importlib.metadata.version("chalkcompute")


def _wheel_requirements(wheel: str) -> list[str]:
    """What the wheel and its ``temporal_worker`` extra depend on, from its metadata."""
    with zipfile.ZipFile(wheel) as archive:
        name = next(
            (n for n in archive.namelist() if n.endswith(".dist-info/METADATA")), None
        )
        if name is None:
            raise WorkflowError(f"{wheel} has no METADATA, so it isn't a wheel")
        metadata = email.message_from_bytes(archive.read(name))
    requirements = []
    for requirement in metadata.get_all("Requires-Dist") or []:
        spec, _, marker = requirement.partition(";")
        if "extra" not in marker:
            requirements.append(requirement.strip())
        # Metadata spells extras normalized (PEP 685): "temporal-worker".
        elif re.search(r"""extra\s*==\s*['"]temporal[-_.]worker['"]""", marker):
            requirements.append(spec.strip())
    return requirements


# A Python startup hook (a .pth file runs its `import` lines when the interpreter
# starts) that puts a mounted dev wheel ahead of any installed chalkcompute. The
# wheel is mounted only when the container starts, after the image is built, so
# it can't be pip-installed. Unpacked, its compiled module can be imported. The
# first process unpacks it, under a name of its own and renamed into place, so a
# process starting later never rewrites files a running one has loaded.
_DEV_WHEEL_HOOK = f"""\
import glob, os, sys, tempfile, zipfile

wheels = sorted(glob.glob({RUNTIME_DIR + "/*.whl"!r}))
if wheels:
    name = os.path.basename(wheels[-1])[: -len(".whl")]
    target = os.path.join(tempfile.gettempdir(), "chalkcompute-sdk-" + name)
    if not os.path.isdir(target):
        unpacked = tempfile.mkdtemp()
        zipfile.ZipFile(wheels[-1]).extractall(unpacked)
        try:
            os.rename(unpacked, target)
        except OSError:
            pass  # Another process unpacked it first.
    sys.path.insert(0, target)
"""
_INSTALL_DEV_WHEEL_HOOK = "python -c " + shlex.quote(
    "import pathlib, sysconfig; "
    + "site = pathlib.Path(sysconfig.get_paths()['purelib']); "
    + f"(site / '_chalkcompute_dev_wheel.py').write_text({_DEV_WHEEL_HOOK!r}); "
    + "(site / '_chalkcompute_dev_wheel.pth').write_text('import _chalkcompute_dev_wheel\\n')"
)


def _with_runtime(image: Image, wheel: str | None) -> Image:
    """``image`` with the workflow runtime added: this client's chalkcompute
    release, or with ``CHALK_FUNCTION_LOCAL_SDK_WHEEL`` set, that wheel's code."""
    if wheel is not None:
        return image.pip_install(_wheel_requirements(wheel)).run_commands(
            _INSTALL_DEV_WHEEL_HOOK
        )
    version = _sdk_version()
    if version == "0.0.0":
        raise WorkflowError(
            "This chalkcompute is a dev build (version 0.0.0), which isn't on PyPI, "
            + "so workers can't install it. Build a Linux wheel for the image's "
            + f"Python and set {_LOCAL_WHEEL_ENV_VAR} to its path, or install a "
            + "released chalkcompute."
        )
    return image.pip_install([f"chalkcompute[temporal_worker]=={version}"])


# The name of a workflow's schedule given without one.
DEFAULT_SCHEDULE_NAME = "default"

_OVERLAP_POLICIES = {
    None: service_pb.WorkflowScheduleOverlapPolicy.UNSPECIFIED,
    "skip": service_pb.WorkflowScheduleOverlapPolicy.SKIP,
    "allow_all": service_pb.WorkflowScheduleOverlapPolicy.ALLOW_ALL,
}


def _schedule_configs(
    schedules: Sequence[Schedule],
) -> list[service_pb.WorkflowScheduleConfig]:
    """The version's schedules. Each has its name by now; see ``_resolve_schedules``."""
    return [
        service_pb.WorkflowScheduleConfig(
            # _resolve_schedules names every schedule.
            name=DEFAULT_SCHEDULE_NAME if schedule.name is None else schedule.name,
            schedule=schedule.schedule,
            # Explicit empty inputs are inputs, so only None leaves them unset.
            inputs=Struct.from_python(dict(schedule.inputs))
            if schedule.inputs is not None
            else None,
            # Schedule parses its timeout into a timedelta.
            execution_timeout=_duration(cast("timedelta | None", schedule.timeout)),
            overlap_policy=_OVERLAP_POLICIES[schedule.overlap],
        )
        for schedule in schedules
    ]


def prepare_workflow_deployment(
    definition: WorkflowDefinition[Any, Any],
    resources: Resources,
    tasks: Sequence[tuple[TaskDefinition[Any, Any], Resources]],
    *,
    schedules: Sequence[Schedule] = (),
    timeout: timedelta | None = None,
) -> WorkflowDeployment:
    """Build the request that deploys ``definition`` with ``tasks``."""
    resources = resources.inherit(Resources(image=Image.debian_slim()))
    specs = [resources] + [spec.inherit(resources) for _, spec in tasks]
    _check_task_imports(
        definition.fn,
        definition.name,
        [task for task, _ in tasks],
        [spec.image for spec in specs if spec.image is not None],
    )
    wheel = os.environ.get(_LOCAL_WHEEL_ENV_VAR) or None
    prepared_by_digest: dict[str, PreparedFiles] = {}
    # Tasks usually share Image objects; add the runtime and hash each one's
    # local files once.
    image_sources: dict[int, tuple[Image, list[function_pb.FunctionSourceMount]]] = {}

    def desired_group(
        kind: service_pb.WorkflowGroupKind, spec: Resources
    ) -> service_pb.DesiredWorkflowGroup:
        assert spec.image is not None
        if id(spec.image) not in image_sources:
            # The runtime adds no local files, so sources come from the original.
            mounts, prepared = _source_trees(spec.image)
            prepared_by_digest.update(prepared)
            image_sources[id(spec.image)] = (_with_runtime(spec.image, wheel), mounts)
        image, mounts = image_sources[id(spec.image)]
        return service_pb.DesiredWorkflowGroup(
            kind=kind,
            image=image.to_proto(),
            sources=mounts,
            spec=sg_pb.ScalingGroupSpec(
                # The identity is part of the spec, so a group's workers have
                # credentials only when its tasks ask for them.
                container_spec=ContainerSpec(
                    image="",
                    cpu=spec.cpu,
                    memory=spec.memory,
                    gpu=spec.gpu,
                    chalk_identity=spec.chalk_identity or False,
                ).to_proto(),
                # Workers start when a run is open on their queue.
                scaling_spec=scaling_spec(
                    min_replicas=0,
                    max_replicas=1,
                    shutdown_delay_seconds=None,
                    window_seconds=None,
                    target_cpu_utilization_percentage=None,
                    target_gpu_utilization_percentage=None,
                ),
            ),
        )

    kinds = service_pb.WorkflowGroupKind
    groups = [desired_group(kinds.WORKFLOW, resources)]
    # Sorted, so the order tasks were imported in doesn't change the request.
    tasks = sorted(tasks, key=lambda task: task[0].name)
    for task, task_resources in tasks:
        wanted = desired_group(kinds.TASK, task_resources.inherit(resources))
        for group in groups:
            if (group.image, group.sources, group.spec) == (
                wanted.image,
                wanted.sources,
                wanted.spec,
            ):
                break
        else:
            group = wanted
            groups.append(group)
        # The workflow's group runs every task no other group lists.
        if group.kind == kinds.TASK:
            group.task_names.append(task.name)

    occupied = [
        posixpath.normpath(mount.mount_path)
        for group in groups
        for mount in group.sources
    ]
    files, manifest = _workflow_source(definition.fn, definition.name, occupied)
    # Every group mounts the workflow's sources, so every worker finds these.
    files = files.add_local_file(write_manifest(manifest), MANIFEST_PATH)
    if wheel is not None:
        files = files.add_local_file(
            wheel, posixpath.join(RUNTIME_DIR, os.path.basename(wheel))
        )
    sources, prepared = _source_trees(files)
    prepared_by_digest.update(prepared)
    return WorkflowDeployment(
        request=service_pb.GetOrCreateWorkflowRequest(
            request_id=str(uuid.uuid4()),
            workflow_name=definition.name,
            config=service_pb.WorkflowConfig(
                description=definition.description,
                execution_timeout=_duration(timeout),
                schedules=_schedule_configs(schedules),
            ),
            tasks=[
                service_pb.WorkflowTaskConfig(
                    name=task.name,
                    description=task.description,
                    timeout=_duration(task.timeout),
                    max_retries=task.retries,
                    retry_delay=_duration(task.retry_delay),
                )
                for task, _ in tasks
            ],
            groups=groups,
            sources=sources,
        ),
        prepared_by_digest=prepared_by_digest,
    )


def get_or_create_workflow(
    client: ConnectClient,
    deployment: WorkflowDeployment,
    *,
    poll_interval: float,
    timeout: float,
) -> service_pb.GetOrCreateWorkflowResult:
    """Repeat one GetOrCreateWorkflow request until the server reports it complete."""
    stub = client.stub(service_connect.WorkflowCatalogServiceClientSync)
    deadline = time.monotonic() + timeout
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with _translate_quota_error(QuotaExceededError):
                response = client.call(
                    stub.get_or_create_workflow,
                    deployment.request,
                    # A call can verify a large upload; a short fixed timeout
                    # would repeatedly discard that work.
                    timeout=max(0.1, deadline - time.monotonic()),
                )
        except Exception as exc:
            if not _is_transient(exc):
                raise
            last_error = exc
            time.sleep(poll_interval)
            continue
        result = response.result
        if result is None:
            raise ConnectError("GetOrCreateWorkflow response omitted its result")
        if result.field == "complete":
            return result.value
        if result.field == "missing_inputs":
            missing = result.value
            unknown = set(missing.tree_digests) - set(deployment.prepared_by_digest)
            if unknown or not missing.tree_digests:
                raise ConnectError(
                    "GetOrCreateWorkflow asked for source files this deploy doesn't have: "
                    + (", ".join(sorted(unknown)) or "it named no source tree")
                )
            with _retrying_volume_errors(poll_interval):
                _upload_source_trees(
                    VolumeClient.from_connect(client),
                    missing,
                    deployment.prepared_by_digest,
                    deadline=deadline,
                    poll_interval=poll_interval,
                )
        else:
            for pending in result.value.builds:
                if pending.build is None:
                    raise ConnectError(
                        "GetOrCreateWorkflow listed a build without its id"
                    )
                _wait_for_pending_build(
                    client,
                    pending.build.build_id,
                    deadline=deadline,
                    poll_interval=poll_interval,
                )
    raise ConnectError(
        f"Workflow deployment timed out after {timeout}s"
    ) from last_error
