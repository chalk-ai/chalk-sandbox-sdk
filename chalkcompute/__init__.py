"""Chalkbox — SDK for Chalk sandboxes, containers, and volumes."""

import importlib

# Keep top-level imports lazy so `import chalkcompute` does not eagerly import
# the grpc/protobuf/client modules. Update `__init__.pyi` when adding exports.
_LAZY_MAP: dict[str, tuple[str, str]] = {
    "Dashboard": ("chalkcompute.dashboard", "Dashboard"),
    "WeightStream": ("chalkcompute._weights", "WeightStream"),
    "WeightPublisher": ("chalkcompute._weights", "WeightPublisher"),
    "WeightStreamError": ("chalkcompute._weights_format", "WeightStreamError"),
    # _app.py
    "App": ("chalkcompute._app", "App"),
    "AppError": ("chalkcompute._app", "AppError"),
    "AppInfo": ("chalkcompute._app", "AppInfo"),
    # _router.py
    "Router": ("chalkcompute._router", "Router"),
    "RouterClient": ("chalkcompute._router", "RouterClient"),
    "RouterError": ("chalkcompute._router", "RouterError"),
    "RouterInfo": ("chalkcompute._router", "RouterInfo"),
    "RouterNotFoundError": ("chalkcompute._router", "RouterNotFoundError"),
    "configure_logging": ("chalkcompute._logging", "configure_logging"),
    "UsagePool": ("chalkcompute._usage_pool", "UsagePool"),
    # _artifact.py
    "Artifact": ("chalkcompute._artifact", "Artifact"),
    "ArtifactClient": ("chalkcompute._artifact", "ArtifactClient"),
    "ArtifactError": ("chalkcompute._artifact", "ArtifactError"),
    "ArtifactNotFoundError": ("chalkcompute._artifact", "ArtifactNotFoundError"),
    "UsageBudget": ("chalkcompute._usage_budget", "UsageBudget"),
    "ExecStreamError": ("chalkcompute._exec", "ExecStreamError"),
    # _container.py
    "Container": ("chalkcompute._container", "Container"),
    "ContainerError": ("chalkcompute._container", "ContainerError"),
    "ContainerInfo": ("chalkcompute._container", "ContainerInfo"),
    "ContainerSession": ("chalkcompute._container", "ContainerSession"),
    "ContainerSecurityPolicy": (
        "chalkcompute._containerspec",
        "ContainerSecurityPolicy",
    ),
    "ContainerExecResult": ("chalkcompute._container", "ExecResult"),
    "ImageBuildError": ("chalkcompute._container", "ImageBuildError"),
    "KernelPolicy": ("chalkcompute._containerspec", "KernelPolicy"),
    "ComputeClass": ("chalkcompute._containerspec", "ComputeClass"),
    "Runtime": ("chalkcompute._containerspec", "Runtime"),
    "ExecutionBackend": ("chalkcompute._containerspec", "ExecutionBackend"),
    "SSHDest": ("chalkcompute._containerspec", "SSHDest"),
    "SshDest": ("chalkcompute._containerspec", "SshDest"),
    "NetworkPolicy": ("chalkcompute._containerspec", "NetworkPolicy"),
    # _cls.py
    "RemoteClass": ("chalkcompute._cls", "RemoteClass"),
    "ClassError": ("chalkcompute._cls", "ClassError"),
    "ClassBuildError": ("chalkcompute._cls", "ClassBuildError"),
    "cls": ("chalkcompute._cls", "cls"),
    "method": ("chalkcompute._cls", "method"),
    "before": ("chalkcompute._cls", "before"),
    "after": ("chalkcompute._cls", "after"),
    # _function.py
    "RemoteFunction": ("chalkcompute._function", "RemoteFunction"),
    "DeployedFunction": ("chalkcompute._function", "DeployedFunction"),
    "RemoteExecutionError": ("chalkcompute._function_error", "RemoteExecutionError"),
    "FunctionError": ("chalkcompute._function", "FunctionError"),
    "CallCancelledError": ("chalkcompute._function_error", "CallCancelledError"),
    "RemoteCallCancelResult": (
        "chalkcompute._remote_call_client",
        "RemoteCallCancelResult",
    ),
    "FunctionBuildError": ("chalkcompute._function", "FunctionBuildError"),
    "FunctionSignatureError": ("chalkcompute._function", "FunctionSignatureError"),
    "FunctionCallHandle": ("chalkcompute._function", "FunctionCallHandle"),
    "FunctionVersionInfo": ("chalkcompute._function", "FunctionVersionInfo"),
    "gather": ("chalkcompute._function", "gather"),
    "gather_handles": ("chalkcompute._gather", "gather_handles"),
    # _sql.py
    "SQLClient": ("chalkcompute._sql", "SQLClient"),
    "SQLResult": ("chalkcompute._sql", "SQLResult"),
    "SQLJob": ("chalkcompute._sql", "SQLJob"),
    "SQLJobStatus": ("chalkcompute._sql", "SQLJobStatus"),
    "SQLError": ("chalkcompute._sql", "SQLError"),
    # _dataset.py
    "DatasetClient": ("chalkcompute._dataset", "DatasetClient"),
    "DatasetError": ("chalkcompute._dataset", "DatasetError"),
    # _call_context.py
    "get_call_context": ("chalkcompute._call_context", "get_call_context"),
    "get_row_metadata": ("chalkcompute._call_context", "get_row_metadata"),
    "RetryPolicy": ("chalkcompute._retry", "RetryPolicy"),
    "RateLimit": ("chalkcompute._router_rate_limit", "RateLimit"),
    "RateLimitPolicy": ("chalkcompute._rate_limit", "RateLimitPolicy"),
    "ConcurrencyPolicy": ("chalkcompute._concurrency", "ConcurrencyPolicy"),
    "QueuePolicy": ("chalkcompute._quota", "QueuePolicy"),
    "QuotaExceededError": ("chalkcompute._quota_error", "QuotaExceededError"),
    "TracingPolicy": (
        "chalkcompute._remote_function_tracing",
        "TracingPolicy",
    ),
    "function": ("chalkcompute._function", "function"),
    # _evaluation.py
    "DatasetNameLike": ("chalkcompute._evaluation", "DatasetNameLike"),
    "DatasetRevisionLike": ("chalkcompute._evaluation", "DatasetRevisionLike"),
    "DatasetRevisionRef": ("chalkcompute._evaluation", "DatasetRevisionRef"),
    "Evaluation": ("chalkcompute._evaluation", "Evaluation"),
    "EvaluationClient": ("chalkcompute._evaluation", "EvaluationClient"),
    "EvaluationError": ("chalkcompute._evaluation", "EvaluationError"),
    "EvaluationNotFoundError": (
        "chalkcompute._evaluation",
        "EvaluationNotFoundError",
    ),
    "EvaluationRun": ("chalkcompute._evaluation", "EvaluationRun"),
    "EvaluationRunFailedError": (
        "chalkcompute._evaluation",
        "EvaluationRunFailedError",
    ),
    "EvaluationRunExecutionMode": (
        "chalkcompute._evaluation",
        "EvaluationRunExecutionMode",
    ),
    "EvaluationRunStatus": ("chalkcompute._evaluation", "EvaluationRunStatus"),
    "EvaluationScorer": ("chalkcompute._evaluation", "EvaluationScorer"),
    "EvaluationScorerResult": (
        "chalkcompute._evaluation",
        "EvaluationScorerResult",
    ),
    "EvaluationSuite": ("chalkcompute._evaluation", "EvaluationSuite"),
    "EvaluatorScope": (
        "chalkcompute._gen.chalk.evaluation.v1.service_pb",
        "EvaluatorScope",
    ),
    "OnlineEvaluation": ("chalkcompute._evaluation", "OnlineEvaluation"),
    "OnlineEvaluationLookup": ("chalkcompute._evaluation", "OnlineEvaluationLookup"),
    # _experiment.py
    "Experiment": ("chalkcompute._experiment", "Experiment"),
    "ExperimentClient": ("chalkcompute._experiment", "ExperimentClient"),
    "ExperimentError": ("chalkcompute._experiment", "ExperimentError"),
    "ExperimentFailedError": ("chalkcompute._experiment", "ExperimentFailedError"),
    "ExperimentNotFoundError": (
        "chalkcompute._experiment",
        "ExperimentNotFoundError",
    ),
    "ExperimentPhase": ("chalkcompute._experiment", "ExperimentPhase"),
    "ExperimentResult": ("chalkcompute._experiment", "ExperimentResult"),
    "ExperimentScorerResult": (
        "chalkcompute._experiment",
        "ExperimentScorerResult",
    ),
    "ExperimentStatus": ("chalkcompute._experiment", "ExperimentStatus"),
    "ExperimentStep": ("chalkcompute._experiment", "ExperimentStep"),
    # _experiment_context.py
    "ExperimentContext": ("chalkcompute._experiment_context", "ExperimentContext"),
    "ExperimentContextError": (
        "chalkcompute._experiment_context",
        "ExperimentContextError",
    ),
    "experiment_context": ("chalkcompute._experiment_context", "experiment_context"),
    # _trace.py
    "SessionSummary": ("chalkcompute._trace", "SessionSummary"),
    "Span": ("chalkcompute._trace", "Span"),
    "SpanKind": ("chalkcompute._trace", "SpanKind"),
    "SpanStatusCode": ("chalkcompute._trace", "SpanStatusCode"),
    "Trace": ("chalkcompute._trace", "Trace"),
    "TraceClient": ("chalkcompute._trace", "TraceClient"),
    "TraceError": ("chalkcompute._trace", "TraceError"),
    "TraceNotFoundError": ("chalkcompute._trace", "TraceNotFoundError"),
    "TraceSummary": ("chalkcompute._trace", "TraceSummary"),
    # _remote_call_client.py
    "RemoteCallClient": ("chalkcompute._remote_call_client", "RemoteCallClient"),
    "RemoteCallClientUnavailable": (
        "chalkcompute._remote_call_client",
        "RemoteCallClientUnavailable",
    ),
    # _model.py
    "bind_model": ("chalkcompute._model", "bind_model"),
    "ModelError": ("chalkcompute._model", "ModelError"),
    "ModelNotFoundError": ("chalkcompute._model", "ModelNotFoundError"),
    "ModelNotDeployedError": ("chalkcompute._model", "ModelNotDeployedError"),
    # _connect.py
    "ConnectClient": ("chalkcompute._connect", "ConnectClient"),
    "build_image": ("chalkcompute._connect", "build_image_from_spec"),
    "build_image_with_volumes": (
        "chalkcompute._connect",
        "build_image_with_volumes_from_spec",
    ),
    # _chalk_identity.py
    "ChalkIdentity": ("chalkcompute._chalk_identity", "ChalkIdentity"),
    "OIDCAudiencePolicy": ("chalkcompute._chalk_identity", "OIDCAudiencePolicy"),
    "Permission": ("chalkcompute._gen.chalk.auth.v1.permissions_pb", "Permission"),
    "SandboxGroupLimits": ("chalkcompute._chalk_identity", "SandboxGroupLimits"),
    "OIDCTokenFile": ("chalkcompute._chalk_identity", "OIDCTokenFile"),
    # _workload_identity.py
    "OIDCToken": ("chalkcompute._workload_identity", "OIDCToken"),
    "WorkloadIdentityTokenError": (
        "chalkcompute._workload_identity",
        "WorkloadIdentityTokenError",
    ),
    "WorkloadIdentityTokenSource": (
        "chalkcompute._workload_identity",
        "WorkloadIdentityTokenSource",
    ),
    # _http.py
    "HTTPHeaders": ("chalkcompute._http", "HTTPHeaders"),
    "HTTPResponse": ("chalkcompute._http", "HTTPResponse"),
    # _tracing.py
    "span": ("chalkcompute._tracing", "span"),
    "trace_headers": ("chalkcompute._tracing", "trace_headers"),
    "traced": ("chalkcompute._tracing", "traced"),
    # _image.py
    "Image": ("chalkcompute._image", "Image"),
    "LazyLocalFile": ("chalkcompute._image", "LazyLocalFile"),
    # _secret.py
    "Secret": ("chalkcompute._secret", "Secret"),
    "SqlExpression": ("chalkcompute._evaluation", "SqlExpression"),
    "SecretScope": ("chalkcompute._secret", "SecretScope"),
    "resolve_lazy_secrets": ("chalkcompute._secret", "resolve_lazy_secrets"),
    "SandboxGit": ("chalkcompute._sandbox_git", "SandboxGit"),
    "GitFileStatus": ("chalkcompute._sandbox_git", "GitFileStatus"),
    "GitStatus": ("chalkcompute._sandbox_git", "GitStatus"),
    "GitRemote": ("chalkcompute._sandbox_git", "GitRemote"),
    "GitConfig": ("chalkcompute._git", "GitConfig"),
    "GitError": ("chalkcompute._git", "GitError"),
    # _sandbox.py
    "ExecError": ("chalkcompute._sandbox", "ExecError"),
    "ExecEvent": ("chalkcompute._sandbox", "ExecEvent"),
    "ExecProcess": ("chalkcompute._sandbox", "ExecProcess"),
    "ExecResult": ("chalkcompute._sandbox", "ExecResult"),
    "PythonExecution": ("chalkcompute._sandbox", "PythonExecution"),
    "PythonSkippedArtifact": ("chalkcompute._sandbox", "PythonSkippedArtifact"),
    "ResourceDetector": ("chalkcompute._containerspec", "ResourceDetector"),
    "RestartPolicy": ("chalkcompute._containerspec", "RestartPolicy"),
    "Sandbox": ("chalkcompute._sandbox", "Sandbox"),
    "SandboxBuildError": ("chalkcompute._sandbox", "SandboxBuildError"),
    "SandboxCreationError": ("chalkcompute._sandbox", "SandboxCreationError"),
    "SandboxClient": ("chalkcompute._sandbox", "SandboxClient"),
    "SandboxError": ("chalkcompute._sandbox", "SandboxError"),
    "VolumeCommitPolicy": ("chalkcompute._sandbox", "VolumeCommitPolicy"),
    "SandboxInfo": ("chalkcompute._sandbox", "SandboxInfo"),
    "SandboxNotFoundError": ("chalkcompute._sandbox", "SandboxNotFoundError"),
    "SandboxSnapshot": ("chalkcompute._sandbox", "SandboxSnapshot"),
    "SandboxSnapshotError": ("chalkcompute._sandbox", "SandboxSnapshotError"),
    "SandboxSnapshotTimeoutError": (
        "chalkcompute._sandbox",
        "SandboxSnapshotTimeoutError",
    ),
    "SandboxTerminatedError": ("chalkcompute._sandbox", "SandboxTerminatedError"),
    # _sandbox_fs.py
    "FileDownload": ("chalkcompute._sandbox_fs", "FileDownload"),
    "FileMatch": ("chalkcompute._sandbox_fs", "FileMatch"),
    "FileUpload": ("chalkcompute._sandbox_fs", "FileUpload"),
    "FilesystemError": ("chalkcompute._sandbox_fs", "FilesystemError"),
    "ReplaceResult": ("chalkcompute._sandbox_fs", "ReplaceResult"),
    "SandboxFileInfo": ("chalkcompute._sandbox_fs", "SandboxFileInfo"),
    "SandboxFileSystem": ("chalkcompute._sandbox_fs", "SandboxFileSystem"),
    "SandboxFileSystemError": (
        "chalkcompute._sandbox_fs",
        "SandboxFileSystemError",
    ),
    # _scaling_group.py
    "ScalingGroup": ("chalkcompute._scaling_group", "ScalingGroup"),
    "ScalingGroupBuildError": ("chalkcompute._scaling_group", "ScalingGroupBuildError"),
    "ScalingGroupError": ("chalkcompute._scaling_group", "ScalingGroupError"),
    "ScalingGroupInfo": ("chalkcompute._scaling_group", "ScalingGroupInfo"),
    "ScalingGroupRevisionInfo": (
        "chalkcompute._scaling_group",
        "ScalingGroupRevisionInfo",
    ),
    "ScaleFromZeroRequestPolicy": (
        "chalkcompute._scaling_group",
        "ScaleFromZeroRequestPolicy",
    ),
    "ReadinessProbe": ("chalkcompute._scaling_group", "ReadinessProbe"),
    "StartupProbe": ("chalkcompute._scaling_group", "StartupProbe"),
    "CronScalingTrigger": ("chalkcompute._scaling_group", "CronScalingTrigger"),
    "CronScalingWindow": ("chalkcompute._scaling_group", "CronScalingWindow"),
    "WorkflowSchedule": ("chalkcompute._workflow_schedule", "WorkflowSchedule"),
    "WorkflowScheduleInfo": ("chalkcompute._workflow_schedule", "WorkflowScheduleInfo"),
    "list_workflow_schedules": (
        "chalkcompute._workflow_schedule",
        "list_workflow_schedules",
    ),
    # _workflow_worker.py
    "WorkflowWorker": ("chalkcompute._workflow_worker", "WorkflowWorker"),
    "deploy_workflow_worker": (
        "chalkcompute._workflow_worker",
        "deploy_workflow_worker",
    ),
    "run_workflow": ("chalkcompute._workflow_worker", "run_workflow"),
    # _virtual_machine.py
    "VirtualMachine": ("chalkcompute._virtual_machine", "VirtualMachine"),
    "VirtualMachineClient": ("chalkcompute._virtual_machine", "VirtualMachineClient"),
    "VirtualMachineCustomImage": (
        "chalkcompute._virtual_machine",
        "VirtualMachineCustomImage",
    ),
    "VirtualMachineError": ("chalkcompute._virtual_machine", "VirtualMachineError"),
    "VirtualMachineFailedError": (
        "chalkcompute._virtual_machine",
        "VirtualMachineFailedError",
    ),
    "VirtualMachineInfo": ("chalkcompute._virtual_machine", "VirtualMachineInfo"),
    "VirtualMachineNotFoundError": (
        "chalkcompute._virtual_machine",
        "VirtualMachineNotFoundError",
    ),
    "VirtualMachinePort": ("chalkcompute._virtual_machine", "VirtualMachinePort"),
    "VirtualMachinePortError": (
        "chalkcompute._virtual_machine",
        "VirtualMachinePortError",
    ),
    "VirtualMachinePortStatus": (
        "chalkcompute._virtual_machine",
        "VirtualMachinePortStatus",
    ),
    "VirtualMachineStage": ("chalkcompute._virtual_machine", "VirtualMachineStage"),
    "VirtualMachineStatus": ("chalkcompute._virtual_machine", "VirtualMachineStatus"),
    # _volume.py
    "FileInfo": ("chalkcompute._volume", "FileInfo"),
    "ForkInfo": ("chalkcompute._volume", "ForkInfo"),
    "VersionInfo": ("chalkcompute._volume", "VersionInfo"),
    "Volume": ("chalkcompute._volume", "Volume"),
    "VolumeClient": ("chalkcompute._volume", "VolumeClient"),
    "VolumeClosedError": ("chalkcompute._volume", "VolumeClosedError"),
    "VolumeError": ("chalkcompute._volume", "VolumeError"),
    "VolumeFileNotFoundError": ("chalkcompute._volume", "VolumeFileNotFoundError"),
    "VolumeInfo": ("chalkcompute._volume", "VolumeInfo"),
    "VolumeMount": ("chalkcompute._volume", "VolumeMount"),
    "VolumeMountType": ("chalkcompute._volume", "VolumeMountType"),
    "VolumeNotFoundError": ("chalkcompute._volume", "VolumeNotFoundError"),
    # Imported by chalkpy's model-deploy path; persistent volumes use ChalkFS,
    # so this only validates existence now.
    "resolve_referenced_volume_type": (
        "chalkcompute._volume",
        "resolve_referenced_volume_type",
    ),
    "VersionedVolume": ("chalkcompute._volume", "Volume"),
    "VersionedVolumeClient": ("chalkcompute._volume", "VolumeClient"),
    # _training.py
    "TrainingFunction": ("chalkcompute._training", "TrainingFunction"),
    "TrainingRunHandle": ("chalkcompute._training", "TrainingRunHandle"),
    "TrainingError": ("chalkcompute._training", "TrainingError"),
    "training": ("chalkcompute._training", "training"),
    # _remote_workflow.py
    "RemoteWorkflow": ("chalkcompute._remote_workflow", "RemoteWorkflow"),
    "WorkflowRunHandle": ("chalkcompute._remote_workflow", "WorkflowRunHandle"),
    "WorkflowRunStatus": ("chalkcompute._remote_workflow", "WorkflowRunStatus"),
    "WorkflowRunError": ("chalkcompute._remote_workflow", "WorkflowRunError"),
    "WorkflowFailedError": ("chalkcompute._remote_workflow", "WorkflowFailedError"),
    "WorkflowCanceledError": ("chalkcompute._remote_workflow", "WorkflowCanceledError"),
    "WorkflowTerminatedError": (
        "chalkcompute._remote_workflow",
        "WorkflowTerminatedError",
    ),
    "WorkflowTimeoutError": ("chalkcompute._remote_workflow", "WorkflowTimeoutError"),
    "WorkflowAlreadyStartedError": (
        "chalkcompute._remote_workflow",
        "WorkflowAlreadyStartedError",
    ),
    # _workflow_definition.py
    "Schedule": ("chalkcompute._workflow_definition", "Schedule"),
    "Workflow": ("chalkcompute._workflow_definition", "Workflow"),
    "WorkflowVersionInfo": ("chalkcompute._workflow_definition", "WorkflowVersionInfo"),
    "task": ("chalkcompute._workflow_definition", "task"),
    "workflow": ("chalkcompute._workflow_definition", "workflow"),
    # _workflow.py
    "WorkflowError": ("chalkcompute._workflow", "WorkflowError"),
    "cancel_workflow": ("chalkcompute._workflow", "cancel_workflow"),
    "trigger_workflow": ("chalkcompute._workflow", "trigger_workflow"),
}


def __getattr__(name: str) -> object:
    if name == "scorers":
        return importlib.import_module("chalkcompute.scorers")
    if name in _LAZY_MAP:
        module_path, attr_name = _LAZY_MAP[name]
        mod = importlib.import_module(module_path)
        return getattr(mod, attr_name)
    raise AttributeError(f"module 'chalkcompute' has no attribute {name}")


__all__ = [*_LAZY_MAP.keys(), "scorers"]
