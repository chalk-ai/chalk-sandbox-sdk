from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, cast

import pytest
from connectrpc.code import Code
from connectrpc.errors import ConnectError as ConnectRpcError
from protobuf import Oneof

import chalkcompute._app as app_mod
import chalkcompute._volume as volume_mod
from chalkcompute import App, AppError
from chalkcompute._gen.chalk.apps.v1 import service_pb as apps_pb
from chalkcompute._gen.chalk.volume.v2 import volume_pb
from tests._fakes import FakeConnectClient


class FakeNative:
    """Stands in for ``VolumeNativeClient``: records uploads, commits nothing."""

    def __init__(self) -> None:
        self.staged: list[tuple[str, dict[str, bytes]]] = []
        self.intents: list[volume_pb.CommitIntent] = []
        self.stage_error: BaseException | None = None

    def stage(self, volume: str, source: list[tuple[str, Path]]) -> list[str]:
        if self.stage_error is not None:
            raise self.stage_error
        self.staged.append(
            (volume, {path: local.read_bytes() for path, local in source})
        )
        return [path for path, _ in source]

    def staged_intent(
        self,
        volume: str,
        staged: list[str],
        ref_name: str | None = None,
        removes: list[tuple[str, bool]] | None = None,
    ) -> bytes:
        intent = volume_pb.CommitIntent(
            volume=volume_pb.VolumeRef(name=volume),
            commit_id=uuid.uuid4().hex,
            ref=ref_name,
            deltas=Oneof(
                "path_deltas",
                volume_pb.PathDeltaList(
                    upserts=[volume_pb.PathFileDelta(path=path) for path in staged],
                    removes=[
                        volume_pb.PathRemoveDelta(path=path, recursive=recursive)
                        for path, recursive in removes or []
                    ],
                ),
            ),
        )
        self.intents.append(intent)
        return intent.to_binary()


class FakeAppService:
    """An in-memory AppService and the volume the app's files are committed to."""

    def __init__(self) -> None:
        self.apps: dict[str, apps_pb.App] = {}
        # The app volume's files, updated as the volume service applies an intent.
        self.served: set[str] = set()
        self.errors: dict[str, list[ConnectRpcError]] = {}
        self.created_by_other_caller = False

    def fail(self, method: str, *codes: Code) -> None:
        self.errors[method] = [
            ConnectRpcError(code, f"{method} said no") for code in codes
        ]

    def __call__(self, method: str, request: Any) -> Any:
        if self.errors.get(method):
            raise self.errors[method].pop(0)
        return getattr(self, method)(request)

    def _new_app(self, name: str, spec: apps_pb.AppSpec | None) -> apps_pb.App:
        app = apps_pb.App(
            id=f"app-{name}",
            name=name,
            spec=spec,
            status=apps_pb.AppStatus.CREATED,
            source_volume=volume_pb.VolumeRef(
                volume_id=f"vol-{name}", name=f"app-files-{name}"
            ),
        )
        self.apps[app.id] = app
        return app

    def get_app(self, request: apps_pb.GetAppRequest) -> apps_pb.GetAppResponse:
        assert request.identifier is not None
        for app in self.apps.values():
            if getattr(app, request.identifier.field) == request.identifier.value:
                return apps_pb.GetAppResponse(app=app)
        if self.created_by_other_caller:
            # The lookup that precedes CreateApp missed an app another caller is creating.
            self.created_by_other_caller = False
            self._new_app("site", None)
        raise ConnectRpcError(Code.NOT_FOUND, "No app has that name.")

    def create_app(
        self, request: apps_pb.CreateAppRequest
    ) -> apps_pb.CreateAppResponse:
        if any(app.name == request.name for app in self.apps.values()):
            raise ConnectRpcError(Code.ALREADY_EXISTS, "An app has that name.")
        return apps_pb.CreateAppResponse(app=self._new_app(request.name, request.spec))

    def update_app(
        self, request: apps_pb.UpdateAppRequest
    ) -> apps_pb.UpdateAppResponse:
        app = self.apps[request.id]
        assert request.update is not None and request.update_mask is not None
        if "source" in request.update_mask.paths:
            intent = request.update.source
            assert intent is not None and intent.deltas is not None
            deltas = intent.deltas.value
            assert isinstance(deltas, volume_pb.PathDeltaList)
            # A recursive remove of the root starts the commit from an empty tree.
            for remove in deltas.removes:
                assert remove.recursive and remove.path.strip("/") == ""
                self.served.clear()
            self.served.update(upsert.path for upsert in deltas.upserts)
            app.source_version_id = app.source_version_id + 1
        if "spec" in request.update_mask.paths:
            app.spec = request.update.spec
        app.status = apps_pb.AppStatus.DEPLOYING
        app.url = f"https://{app.name}.apps.example"
        return apps_pb.UpdateAppResponse(app=app)

    def delete_app(
        self, request: apps_pb.DeleteAppRequest
    ) -> apps_pb.DeleteAppResponse:
        del self.apps[request.id]
        return apps_pb.DeleteAppResponse()


class Harness:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.service = FakeAppService()
        self.client = FakeConnectClient(handler=self.service)
        self.native = FakeNative()
        driver = volume_mod.VolumeClient.__new__(volume_mod.VolumeClient)
        driver._closed = False
        driver._owns_connect = False
        driver._extra_headers = []
        driver._chalk_server = "go-api"
        driver._connect = cast(Any, self.client)
        driver._inner = self.native
        self.driver = driver
        monkeypatch.setattr(app_mod, "ConnectClient", lambda **_: self.client)
        monkeypatch.setattr(app_mod.VolumeClient, "from_connect", lambda _: driver)
        monkeypatch.setattr(app_mod.time, "sleep", lambda _: None)

    def calls(self, method: str) -> list[Any]:
        return [call.request for call in self.client.calls if call.method == method]

    def methods(self) -> list[str]:
        return [call.method for call in self.client.calls]


@pytest.fixture
def harness(monkeypatch: pytest.MonkeyPatch) -> Harness:
    return Harness(monkeypatch)


@pytest.fixture
def site(tmp_path: Path) -> Path:
    root = tmp_path / "dist"
    (root / "assets").mkdir(parents=True)
    (root / "index.html").write_text("<h1>hi</h1>")
    (root / "assets" / "app.js").write_text("console.log(1)")
    (root / ".well-known").mkdir()
    (root / ".well-known" / "security.txt").write_text("contact")
    return root


# -- Constructor validation -----------------------------------------------------


def test_app_requires_local_source(harness: Harness) -> None:
    with pytest.raises(TypeError, match="local_source"):
        cast(Any, App)("site")


def test_app_rejects_local_source_that_is_not_a_directory(
    harness: Harness, site: Path
) -> None:
    with pytest.raises(ValueError, match="is not a directory"):
        App("site", local_source=site / "missing")
    with pytest.raises(ValueError, match="is not a directory"):
        App("site", local_source=site / "index.html")


@pytest.mark.parametrize("name", ["", "My_Site", "9lives", "trailing-", "a" * 64])
def test_app_rejects_names_that_are_not_dns_labels(
    harness: Harness, site: Path, name: str
) -> None:
    with pytest.raises(ValueError, match="must be a valid DNS label"):
        App(name, local_source=site)


@pytest.mark.parametrize("name", ["a", "ab"])
def test_app_rejects_names_shorter_than_the_server_allows(
    harness: Harness, site: Path, name: str
) -> None:
    with pytest.raises(ValueError, match="at least 3 characters"):
        App(name, local_source=site)
    assert App("abc", local_source=site).name == "abc"


def test_app_rejects_a_non_bool_spa_fallback(harness: Harness, site: Path) -> None:
    with pytest.raises(TypeError, match="spa_fallback must be a bool"):
        App("site", local_source=site, spa_fallback=cast(Any, "yes"))


def test_app_makes_no_request_until_run(harness: Harness, site: Path) -> None:
    app = App("site", local_source=str(site))

    assert harness.client.calls == []
    assert (app.id, app.url, app.status, app.source_version_id) == (None,) * 4
    assert repr(app) == "App(name='site', status=not deployed)"


# -- Get or create ----------------------------------------------------------------


def test_run_creates_a_missing_app(harness: Harness, site: Path) -> None:
    app = App("site", local_source=site)

    assert app.run() is app

    assert harness.methods() == ["get_app", "create_app", "update_app"]
    (create,) = harness.calls("create_app")
    assert create.name == "site"
    assert create.spec is None
    assert app.id == "app-site"


def test_run_reuses_an_existing_app(harness: Harness, site: Path) -> None:
    App("site", local_source=site).run()
    harness.client.calls.clear()

    App("site", local_source=site).run()

    assert harness.methods() == ["get_app", "update_app"]


def test_run_reads_the_app_another_caller_created_first(
    harness: Harness, site: Path
) -> None:
    harness.service.created_by_other_caller = True

    app = App("site", local_source=site).run()

    assert harness.methods() == ["get_app", "create_app", "get_app", "update_app"]
    assert app.id == "app-site"


def test_run_keeps_the_servers_message_when_create_is_refused(
    harness: Harness, site: Path
) -> None:
    harness.service.fail("create_app", Code.INVALID_ARGUMENT)

    with pytest.raises(AppError, match="CreateApp failed: create_app said no"):
        App("site", local_source=site).run()
    assert harness.native.staged == []


def test_run_keeps_the_servers_message_when_lookup_fails(
    harness: Harness, site: Path
) -> None:
    harness.service.fail("get_app", Code.PERMISSION_DENIED)

    with pytest.raises(AppError, match="GetApp failed: get_app said no"):
        App("site", local_source=site).run()
    assert harness.methods() == ["get_app"]


# -- The update sent for a local source -------------------------------------------


def test_run_uploads_a_local_directory_as_the_whole_site(
    harness: Harness, site: Path
) -> None:
    App("site", local_source=site).run()

    # Uploaded to the volume the server named, at the volume's root, as-is.
    assert harness.native.staged == [
        (
            "app-files-site",
            {
                ".well-known/security.txt": b"contact",
                "assets/app.js": b"console.log(1)",
                "index.html": b"<h1>hi</h1>",
            },
        )
    ]
    (update,) = harness.calls("update_app")
    assert update.id == "app-site"
    assert update.update_mask.paths == ["source"]
    assert update.update.spec is None
    assert update.update.source == harness.native.intents[0]
    assert update.update.source.ref == "main"
    assert update.update.source.deltas.value.removes == [
        volume_pb.PathRemoveDelta(path="/", recursive=True)
    ]


def test_run_does_not_filter_gitignored_build_output(
    harness: Harness, site: Path
) -> None:
    (site / ".gitignore").write_text("assets/\n*.html\n")

    App("site", local_source=site).run()

    assert set(harness.native.staged[0][1]) == {
        ".gitignore",
        ".well-known/security.txt",
        "assets/app.js",
        "index.html",
    }


@pytest.mark.parametrize("spa_fallback", [True, False])
def test_run_sends_spa_fallback_when_given(
    harness: Harness, site: Path, spa_fallback: bool
) -> None:
    app = App("site", local_source=site, spa_fallback=spa_fallback).run()

    (create,) = harness.calls("create_app")
    assert create.spec == apps_pb.AppSpec(spa_fallback=spa_fallback)
    (update,) = harness.calls("update_app")
    assert update.update_mask.paths == ["source", "spec"]
    assert update.update.spec == apps_pb.AppSpec(spa_fallback=spa_fallback)
    assert update.update.spec.has_field("spa_fallback")
    assert app.info is not None and app.info.spa_fallback is spa_fallback


def test_run_removes_files_the_source_no_longer_has(
    harness: Harness, site: Path
) -> None:
    app = App("site", local_source=site)
    app.run()
    assert harness.service.served == {
        ".well-known/security.txt",
        "assets/app.js",
        "index.html",
    }

    (site / "assets" / "app.js").unlink()
    (site / "assets" / "app.2.js").write_text("console.log(2)")
    app.run()

    assert harness.service.served == {
        ".well-known/security.txt",
        "assets/app.2.js",
        "index.html",
    }
    assert app.source_version_id == 2


def test_run_rejects_a_directory_without_files_before_creating_the_app(
    harness: Harness, tmp_path: Path
) -> None:
    (tmp_path / "empty" / "nested").mkdir(parents=True)

    with pytest.raises(ValueError, match="Directory .*empty' has no files"):
        App("site", local_source=tmp_path / "empty").run()
    assert harness.client.calls == []


def test_run_rejects_symlinks(harness: Harness, site: Path) -> None:
    (site / "link.html").symlink_to(site / "index.html")

    with pytest.raises(ValueError, match="Symlinks are not supported"):
        App("site", local_source=site).run()
    assert harness.client.calls == []


def test_run_reports_a_failed_upload(harness: Harness, site: Path) -> None:
    assert volume_mod._NativeVolumeRpcError is not None
    harness.native.stage_error = volume_mod._NativeVolumeRpcError(
        "permission_denied", "no write access"
    )

    with pytest.raises(AppError, match="Uploading the files.*no write access"):
        App("site", local_source=site).run()
    assert harness.calls("update_app") == []


# -- Retrying the update ---------------------------------------------------------


def test_run_sends_the_same_update_again_while_unavailable(
    harness: Harness, site: Path
) -> None:
    harness.service.fail("update_app", Code.UNAVAILABLE, Code.UNAVAILABLE)

    app = App("site", local_source=site).run()

    first, second, third = harness.calls("update_app")
    assert first is second is third
    assert first.update.source.commit_id == harness.native.intents[0].commit_id
    # One upload and one intent, however many times the update is sent.
    assert len(harness.native.staged) == len(harness.native.intents) == 1
    assert app.status == "DEPLOYING"


def test_run_gives_up_when_the_app_stays_unavailable(
    harness: Harness, site: Path
) -> None:
    harness.service.fail("update_app", *[Code.UNAVAILABLE] * 20)

    with pytest.raises(AppError, match="UpdateApp failed: update_app said no"):
        App("site", local_source=site).run()
    assert len(harness.calls("update_app")) == app_mod._UPDATE_RETRIES.max_retries + 1


def test_run_does_not_retry_other_update_errors(harness: Harness, site: Path) -> None:
    harness.service.fail("update_app", Code.FAILED_PRECONDITION)

    with pytest.raises(AppError, match="UpdateApp failed: update_app said no"):
        App("site", local_source=site).run()
    assert len(harness.calls("update_app")) == 1


# -- Status, lookup and delete ------------------------------------------------------


def test_properties_follow_the_server(harness: Harness, site: Path) -> None:
    app = App("site", local_source=site).run()

    assert app.name == "site"
    assert app.status == "DEPLOYING"
    assert app.url == "https://site.apps.example"
    assert app.source_version_id == 1
    assert app.status_message is None

    served = harness.service.apps["app-site"]
    served.status = apps_pb.AppStatus.RUNNING
    info = app.refresh()

    assert info is app.info
    assert app.status == "RUNNING"
    assert repr(app) == "App(name='site', status=RUNNING)"
    assert harness.calls("get_app")[-1].identifier == Oneof("id", "app-site")


def test_wait_ready_polls_until_running(
    harness: Harness, site: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = App("site", local_source=site).run()
    served = harness.service.apps["app-site"]
    polls = 0

    def sleep(_: float) -> None:
        nonlocal polls
        polls += 1
        served.status = apps_pb.AppStatus.RUNNING

    monkeypatch.setattr(app_mod.time, "sleep", sleep)

    assert app.wait_ready() is app
    assert polls == 1
    assert app.status == "RUNNING"


def test_wait_ready_raises_the_servers_reason_on_error(
    harness: Harness, site: Path
) -> None:
    app = App("site", local_source=site).run()
    served = harness.service.apps["app-site"]
    served.status = apps_pb.AppStatus.ERROR
    served.status_message = "The image could not be pulled."

    with pytest.raises(
        AppError, match="failed to deploy: The image could not be pulled"
    ):
        app.wait_ready()


def test_wait_ready_times_out(harness: Harness, site: Path) -> None:
    app = App("site", local_source=site).run()

    with pytest.raises(AppError, match=r"not running after 0s \(status=DEPLOYING\)"):
        app.wait_ready(timeout=0)


def test_status_methods_need_a_run_first(harness: Harness, site: Path) -> None:
    app = App("site", local_source=site)

    with pytest.raises(AppError, match="call .run\\(\\) first"):
        app.refresh()
    with pytest.raises(AppError, match="call .run\\(\\) first"):
        app.wait_ready()
    app.delete()
    assert harness.client.calls == []


def test_from_name_attaches_without_a_source(harness: Harness, site: Path) -> None:
    App("site", local_source=site).run()

    app = App.from_name("site")

    assert app.id == "app-site"
    assert app.url == "https://site.apps.example"
    with pytest.raises(AppError, match="has no source"):
        app.run()


def test_from_name_reports_a_missing_app(harness: Harness) -> None:
    with pytest.raises(AppError, match="GetApp failed: No app has that name."):
        App.from_name("nope")


def test_delete_removes_the_app(harness: Harness, site: Path) -> None:
    app = App("site", local_source=site).run()

    app.delete()

    assert harness.calls("delete_app") == [apps_pb.DeleteAppRequest(id="app-site")]
    assert harness.service.apps == {}
    assert (app.id, app.url, app.status) == (None, None, None)


def test_delete_keeps_the_servers_message(harness: Harness, site: Path) -> None:
    app = App("site", local_source=site).run()
    harness.service.fail("delete_app", Code.UNAVAILABLE)

    with pytest.raises(AppError, match="DeleteApp failed: delete_app said no"):
        app.delete()
    assert app.id == "app-site"
