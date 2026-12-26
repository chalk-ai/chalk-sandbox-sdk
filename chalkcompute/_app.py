"""
High-level App abstraction backed by the Chalk AppService.

An app is a website Chalk hosts for an environment. Visitors sign in with
Chalk. You supply a name and the directory your site builds into.

Usage:
    from chalkcompute import App

    app = App("fraud-explorer", local_source="./dist").run().wait_ready()
    print(app.url)
"""

from __future__ import annotations

import logging
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from connectrpc.code import Code
from connectrpc.errors import ConnectError as ConnectRpcError
from protobuf import Oneof
from protobuf.wkt import FieldMask

from chalkcompute._connect import ConnectClient
from chalkcompute._gen.chalk.apps.v1 import service_connect as apps_connect
from chalkcompute._gen.chalk.apps.v1 import service_pb as apps_pb
from chalkcompute._naming import validate_dns_label
from chalkcompute._retry import RetryPolicy
from chalkcompute._tracing import _instrumented
from chalkcompute._volume import VolumeClient, VolumeError

logger = logging.getLogger(__name__)

# UpdateApp answers UNAVAILABLE when another update of the app holds its guard or
# the commit lost a race for the volume's head. Both clear within seconds.
_UPDATE_RETRIES = RetryPolicy.exponential(attempts=5, initial=0.5, max_wait=8.0)
_UPDATE_TIMEOUT_SECONDS = 120.0
# The service accepts names of 3 to 63 characters.
_MIN_NAME_LENGTH = 3

_STATUS_NAMES = {
    apps_pb.AppStatus.CREATED: "CREATED",
    apps_pb.AppStatus.DEPLOYING: "DEPLOYING",
    apps_pb.AppStatus.RUNNING: "RUNNING",
    apps_pb.AppStatus.ERROR: "ERROR",
}


class AppError(Exception):
    """An app operation failed."""


@dataclass
class AppInfo:
    """Metadata about an app."""

    id: str
    """Opaque app identifier assigned by the service."""

    name: str
    """App name, unique in the environment and part of the website's hostname."""

    status: str
    """``"CREATED"``, ``"DEPLOYING"``, ``"RUNNING"`` or ``"ERROR"``."""

    status_message: str | None = None
    """Why the app is in its status, when the service has more to say."""

    url: str | None = None
    """Where the website is served. ``None`` until the first deployment."""

    source_version_id: int | None = None
    """Version of the uploaded files being served. ``None`` until the first deployment."""

    spa_fallback: bool | None = None
    """Whether paths that match no file serve ``index.html``. ``None`` if never set."""


class App:
    """A website Chalk hosts for an environment, backed by ``AppService``.

    Visitors sign in with Chalk, and only members of the environment get in.
    Give the app a name and the directory holding the built site (the one with
    ``index.html`` at its top), then call :meth:`run`.

    Each ``run()`` makes the served files equal to the directory's: files that
    are no longer in it are removed from the site.

    Parameters
    ----------
    name
        App name: a DNS label of 3 to 63 characters (lowercase letters, digits
        and hyphens, starting with a letter). It is part of the website's
        hostname.
    local_source
        A local directory holding the built site. Every file in it is uploaded,
        including dotfiles; ``.gitignore`` is not consulted.
    spa_fallback
        Serve ``index.html`` for paths that match no file, for client-side
        routing. ``None`` leaves the app's current setting unchanged.
    chalk_client
        Chalk client supplying authentication. Defaults to environment auth.

    Examples
    --------
    >>> from chalkcompute import App
    >>> app = App("fraud-explorer", local_source="./dist").run().wait_ready()
    >>> app.url
    >>> app.delete()
    """

    def __init__(
        self,
        name: str,
        *,
        local_source: str | os.PathLike[str],
        spa_fallback: bool | None = None,
        chalk_client: Any | None = None,
    ) -> None:
        if not isinstance(name, str):
            raise TypeError(f"name must be a str, got {type(name).__name__}")
        validate_dns_label(name)
        if len(name) < _MIN_NAME_LENGTH:
            raise ValueError(
                f"Invalid name {name!r}: an app name must have at least "
                + f"{_MIN_NAME_LENGTH} characters."
            )
        if spa_fallback is not None and not isinstance(spa_fallback, bool):
            raise TypeError(
                f"spa_fallback must be a bool, got {type(spa_fallback).__name__}"
            )
        # None only on a handle from from_name(), which has nothing to deploy.
        self._local_source: Path | None = Path(os.fspath(local_source))
        _require_directory(self._local_source)
        self._name = name
        self._spa_fallback = spa_fallback
        self._app_id: str | None = None
        self._app_info: AppInfo | None = None
        self._client = ConnectClient(chalk_client=chalk_client)

    # -- Alternate constructors ------------------------------------------------

    @classmethod
    def from_name(cls, name: str, *, chalk_client: Any | None = None) -> App:
        """Attach to an existing app by name.

        The handle has no source, so it can read status and delete the app but
        cannot :meth:`run`.

        Parameters
        ----------
        name
            App name.

        Returns
        -------
        App
            An ``App`` handle bound to the existing app.

        Raises
        ------
        AppError
            If the app cannot be found.
        """
        app = cls.__new__(cls)
        app._name = name
        app._local_source = None
        app._spa_fallback = None
        app._app_id = None
        app._app_info = None
        app._client = ConnectClient(chalk_client=chalk_client)
        try:
            data = app._get(name=name)
        except ConnectRpcError as exc:
            raise AppError(f"GetApp failed: {exc}") from exc
        app._apply_response(data)
        return app

    # -- Lifecycle -------------------------------------------------------------

    @_instrumented("chalkcompute.app.run")
    def run(self) -> App:
        """Create the app if needed, upload the directory and deploy it.

        The app's files become equal to the directory's: files from an earlier
        run that it no longer has are removed. Returns once the service has
        accepted the deployment; use :meth:`wait_ready` to wait for it to serve.

        Returns
        -------
        App
            ``self``, to allow chaining.

        Raises
        ------
        ValueError
            If the directory has no files, or holds symlinks or special files.
        AppError
            If the app has no source, the upload fails, or the service rejects
            the deployment.
        """
        if self._local_source is None:
            raise AppError(
                f"App {self._name!r} has no source, so there is nothing to deploy. "
                + "Construct it with App(name, local_source=...)."
            )
        files = _site_files(self._local_source)
        data = self._get_or_create()
        self._apply_response(data)
        if data.source_volume is None or not data.source_volume.name:
            raise AppError(
                f"The service didn't say where to upload the files of app {self._name!r}"
            )
        logger.info("Uploading %d files for app '%s'", len(files), self._name)
        try:
            intent = VolumeClient.from_connect(self._client)._stage_tree_replacement(
                data.source_volume.name, files
            )
        except VolumeError as exc:
            raise AppError(
                f"Uploading the files of app {self._name!r} failed: {exc}"
            ) from exc
        paths = ["source"]
        spec = None
        if self._spa_fallback is not None:
            paths.append("spec")
            spec = apps_pb.AppSpec(spa_fallback=self._spa_fallback)
        request = apps_pb.UpdateAppRequest(
            id=data.id,
            update=apps_pb.UpdateAppOperation(spec=spec, source=intent),
            update_mask=FieldMask(paths=paths),
        )
        logger.info("Deploying app '%s'...", self._name)
        self._apply_response(self._update(request))
        return self

    def _update(self, request: apps_pb.UpdateAppRequest) -> apps_pb.App:
        """Send one update, repeating it unchanged while the service asks for that.

        The request keeps its commit ID across attempts, so a commit that did
        publish before an UNAVAILABLE answer is recognized, not repeated.
        """
        stub = self._client.stub(apps_connect.AppServiceClientSync)
        wait = _UPDATE_RETRIES.initial_wait_seconds
        for attempt in range(_UPDATE_RETRIES.max_retries + 1):
            try:
                response = self._client.call(
                    stub.update_app, request, timeout=_UPDATE_TIMEOUT_SECONDS
                )
            except ConnectRpcError as exc:
                if (
                    exc.code != Code.UNAVAILABLE
                    or attempt == _UPDATE_RETRIES.max_retries
                ):
                    raise AppError(f"UpdateApp failed: {exc}") from exc
                logger.info("App '%s' is busy; sending the update again", self._name)
                time.sleep(random.uniform(0, wait) if _UPDATE_RETRIES.jitter else wait)
                wait = min(
                    wait * _UPDATE_RETRIES.backoff_multiplier,
                    _UPDATE_RETRIES.max_wait_seconds,
                )
                continue
            if response.app is None:
                raise AppError("UpdateApp returned no app")
            return response.app
        raise AssertionError("unreachable")

    def _get(self, *, id: str | None = None, name: str | None = None) -> apps_pb.App:
        stub = self._client.stub(apps_connect.AppServiceClientSync)
        identifier = Oneof("id", id) if id is not None else Oneof("name", name or "")
        response = self._client.call(
            stub.get_app, apps_pb.GetAppRequest(identifier=identifier)
        )
        if response.app is None:
            raise AppError("GetApp returned no app")
        return response.app

    def _get_or_create(self) -> apps_pb.App:
        try:
            return self._get(name=self._name)
        except ConnectRpcError as exc:
            if exc.code != Code.NOT_FOUND:
                raise AppError(f"GetApp failed: {exc}") from exc
        stub = self._client.stub(apps_connect.AppServiceClientSync)
        spec = None
        if self._spa_fallback is not None:
            spec = apps_pb.AppSpec(spa_fallback=self._spa_fallback)
        try:
            response = self._client.call(
                stub.create_app,
                apps_pb.CreateAppRequest(name=self._name, spec=spec),
                timeout=60,
            )
        except ConnectRpcError as exc:
            if exc.code != Code.ALREADY_EXISTS:
                raise AppError(f"CreateApp failed: {exc}") from exc
            # Another caller created the app after our lookup.
            try:
                return self._get(name=self._name)
            except ConnectRpcError as get_exc:
                raise AppError(f"GetApp failed: {get_exc}") from get_exc
        if response.app is None:
            raise AppError("CreateApp returned no app")
        return response.app

    def wait_ready(
        self,
        *,
        timeout: float = 120.0,
        poll_interval: float = 2.0,
    ) -> App:
        """Wait until the app is running.

        Parameters
        ----------
        timeout
            Maximum seconds to wait before giving up.
        poll_interval
            Seconds between status polls.

        Returns
        -------
        App
            ``self``, to allow chaining.

        Raises
        ------
        AppError
            If the app enters the error state or isn't running before the
            timeout elapses.
        """
        if self._app_id is None:
            raise AppError("No app ID — call .run() first.")
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            info = self.refresh()
            if info.status == "ERROR":
                raise AppError(
                    f"App {info.name!r} failed to deploy: "
                    + (info.status_message or "the service gave no reason")
                )
            if info.status == "RUNNING":
                return self
            time.sleep(poll_interval)
        status = self._app_info.status if self._app_info else "unknown"
        raise AppError(
            f"App {self._name!r} not running after {timeout}s (status={status})"
        )

    @_instrumented("chalkcompute.app.delete")
    def delete(self) -> None:
        """Delete the app, its deployment and its uploaded files."""
        if self._app_id is None:
            return
        stub = self._client.stub(apps_connect.AppServiceClientSync)
        try:
            self._client.call(
                stub.delete_app, apps_pb.DeleteAppRequest(id=self._app_id), timeout=60
            )
        except ConnectRpcError as exc:
            raise AppError(f"DeleteApp failed: {exc}") from exc
        self._app_id = None
        self._app_info = None

    # -- Inspection ------------------------------------------------------------

    def _apply_response(self, data: apps_pb.App) -> AppInfo:
        self._app_id = data.id
        self._app_info = AppInfo(
            id=data.id,
            name=data.name,
            status=_STATUS_NAMES.get(data.status, "UNKNOWN"),
            status_message=data.status_message or None,
            url=data.url or None,
            source_version_id=(
                data.source_version_id if data.has_field("source_version_id") else None
            ),
            spa_fallback=(
                data.spec.spa_fallback
                if data.spec is not None and data.spec.has_field("spa_fallback")
                else None
            ),
        )
        return self._app_info

    def refresh(self) -> AppInfo:
        """Fetch the app's latest status from the server.

        Returns
        -------
        AppInfo
            The latest metadata for the app.

        Raises
        ------
        AppError
            If no app ID is set (``run()`` was never called).
        """
        if self._app_id is None:
            raise AppError("No app ID — call .run() first.")
        try:
            data = self._get(id=self._app_id)
        except ConnectRpcError as exc:
            raise AppError(f"GetApp failed: {exc}") from exc
        return self._apply_response(data)

    @property
    def id(self) -> str | None:
        return self._app_id

    @property
    def name(self) -> str:
        return self._name

    @property
    def info(self) -> AppInfo | None:
        return self._app_info

    @property
    def status(self) -> str | None:
        return None if self._app_info is None else self._app_info.status

    @property
    def status_message(self) -> str | None:
        return None if self._app_info is None else self._app_info.status_message

    @property
    def url(self) -> str | None:
        return None if self._app_info is None else self._app_info.url

    @property
    def source_version_id(self) -> int | None:
        return None if self._app_info is None else self._app_info.source_version_id

    def __repr__(self) -> str:
        return f"App(name={self._name!r}, status={self.status or 'not deployed'})"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _require_directory(path: Path) -> None:
    if not path.is_dir():
        raise ValueError(
            f"local_source {str(path)!r} is not a directory. Pass the directory "
            + "your site builds into, the one with index.html at its top."
        )


def _site_files(root: Path) -> list[tuple[str, bytes | Path]]:
    """Every file under ``root``, keyed by its path from the site's root.

    Nothing is ignored: a build directory is uploaded as it is, dotfiles
    included, so ``.gitignore`` can't drop build output.
    """
    _require_directory(root)
    files: list[tuple[str, bytes | Path]] = []

    def scan(directory: Path) -> None:
        for path in sorted(directory.iterdir()):
            if path.is_symlink():
                raise ValueError(f"Symlinks are not supported: {path}")
            if path.is_dir():
                scan(path)
            elif path.is_file():
                files.append((path.relative_to(root).as_posix(), path))
            else:
                raise ValueError(f"Special files are not supported: {path}")

    scan(root)
    if not files:
        raise ValueError(
            f"Directory {str(root)!r} has no files, so there is no site to deploy and the app "
            + "wasn't changed. Build the site there first."
        )
    return files
