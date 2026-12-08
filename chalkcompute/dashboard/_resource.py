"""Environment-scoped dashboard resources."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
import json
from typing import Any, Literal
from urllib.parse import quote

from chalkcompute._connect import ConnectClient
from chalkcompute._gen.chalk.artifacts.v1 import dashboard_pb
from chalkcompute._http import SYNC_HTTP_CLIENT
from ._layout import Place, Row, Widget, layout

Items = Sequence[Widget | Row | Place]


@dataclass(frozen=True)
class Controls:
    default_range: str = "24h"
    annotations: Sequence[
        Literal["deployments", "incident_markers", "incident_ranges"]
    ] = ()

    def fields(self):
        names = {
            "deployments": "DEPLOYMENT_MARKERS",
            "incident_markers": "INCIDENT_MARKERS",
            "incident_ranges": "INCIDENT_RANGES",
        }
        return dict(
            defaultRangePresetId=self.default_range,
            annotations=["DASHBOARD_ANNOTATION_" + names[a] for a in self.annotations],
        )


def _grants(grants: Mapping[str, Literal["viewer", "editor"]]) -> list[dict[str, str]]:
    return [
        dict(userId=user, role="CONTENT_ROLE_" + role.upper())
        for user, role in grants.items()
    ]


@dataclass(frozen=True)
class Sharing:
    visibility: Literal["environment", "restricted"]
    grants: Mapping[str, Literal["viewer", "editor"]] = field(default_factory=dict)

    def fields(self):
        return dict(
            visibility="CONTENT_VISIBILITY_" + self.visibility.upper(),
            grants=_grants(self.grants),
        )


class DashboardClient:
    def __init__(
        self,
        *,
        client: ConnectClient | None = None,
        frontend_url: str = "https://chalk.ai",
    ):
        self.connection = client or ConnectClient()
        self.frontend_url = frontend_url.rstrip("/")

    def _call(self, method: str, **request: Any) -> dict[str, Any]:
        # The service retains its original Connect path. Only the artifact schema is public.
        headers = dict(self.connection._rpc_metadata())
        headers.update(
            {"content-type": "application/json", "connect-protocol-version": "1"}
        )
        host = self.connection._api_server
        assert host is not None
        response = SYNC_HTTP_CLIENT.post(
            f"{host.rstrip('/')}/chalk.server.v1.DashboardService/{method}",
            headers=headers,
            content=json.dumps(request).encode(),
            timeout=30,
        )
        if response.status != 200:
            try:
                reason = json.loads(response.content).get("message")
            except (ValueError, AttributeError):
                reason = None
            raise RuntimeError(
                reason or f"Dashboard request failed (HTTP {response.status})."
            )
        return json.loads(response.content)

    def _pages(
        self, method: str, field: str, **request: Any
    ) -> Iterator[dict[str, Any]]:
        while True:
            page = self._call(method, **request)
            yield from page.get(field, [])
            if not (cursor := page.get("nextCursor")):
                return
            request["cursor"] = cursor

    def list(self, *, search: str = "") -> Iterator[SavedDashboard]:
        for item in self._pages(
            "ListDashboards", "dashboards", filters={"search": search}
        ):
            yield SavedDashboard(self, item)

    def built_ins(self) -> Sequence[SavedDashboard]:
        return [
            SavedDashboard(self, item)
            for item in self._call("ListBuiltInDashboards").get("dashboards", [])
        ]

    def home(self) -> HomeDashboard:
        return HomeDashboard(self)

    def get(self, dashboard_id: str) -> SavedDashboard:
        response = self._call("GetDashboard", dashboardId=dashboard_id)
        return SavedDashboard(self, response["dashboard"])


@dataclass
class Dashboard:
    name: str
    widgets: Items = ()
    description: str | None = None
    controls: Controls | None = None

    sharing: Sharing | None = None

    def _initial(self):
        return dict(
            dashboard=_artifact(self.name, self.description, self.widgets),
            controls=self.controls.fields() if self.controls else None,
            sharing=self.sharing.fields() if self.sharing else None,
        )

    def get_or_create(self, *, client: DashboardClient | None = None) -> SavedDashboard:
        """Create once by exact visible name. Existing widgets and UI edits are preserved."""
        api = client or DashboardClient()
        result = api._call("GetOrCreateDashboard", initial=self._initial())
        return SavedDashboard(api, result["dashboard"])

    def create(self, *, client: DashboardClient | None = None) -> SavedDashboard:
        api = client or DashboardClient()
        return SavedDashboard(
            api, api._call("CreateDashboard", **self._initial())["dashboard"]
        )

    @staticmethod
    def get(
        dashboard_id: str, *, client: DashboardClient | None = None
    ) -> SavedDashboard:
        return (client or DashboardClient()).get(dashboard_id)


def _artifact(name: str, description: str | None, items: Items) -> dict[str, Any]:
    artifact = dashboard_pb.Dashboard.from_json(
        json.dumps(dict(name=name, description=description, widgets=layout(items)))
    )
    return json.loads(artifact.to_json())


@dataclass
class SavedDashboard:
    client: DashboardClient
    artifact: dict[str, Any]

    @property
    def id(self) -> str:
        return self.artifact["id"]

    @property
    def url(self) -> str:
        env_id = self.artifact.get("environmentId") or self.client.connection._env_id
        if not env_id:
            raise ValueError("Select an environment to open this dashboard.")
        env = quote(env_id, safe="")
        return f"{self.client.frontend_url}/environments/{env}/dashboards/{quote(self.id, safe='')}"

    def update(
        self,
        *,
        name: str | None = None,
        description: str | None = None,
        widgets: Items | None = None,
        controls: Controls | None = None,
    ) -> SavedDashboard:
        """Change supplied fields. An empty description clears it; widgets replace the complete grid."""
        changes: dict[str, Any] = {}
        if name is not None:
            changes["name"] = name
        if description is not None:
            changes["description"] = description
        if widgets is not None:
            changes["widgets"] = _artifact("", None, widgets).get("widgets", [])
        response = self.client._call(
            "UpdateDashboard",
            dashboard={"id": self.id, **changes},
            updateMask=",".join(changes),
            controls=controls.fields() if controls else None,
        )
        self.artifact = response["dashboard"]
        return self

    def delete(self) -> None:
        self.client._call("DeleteDashboard", dashboardIds=[self.id])

    def controls(self) -> dict:
        return self.client._call("GetDashboard", dashboardId=self.id).get(
            "controls", {}
        )

    def sharing(self) -> dict:
        return self.client._call("GetDashboard", dashboardId=self.id).get("sharing", {})

    def update_sharing(
        self,
        *,
        visibility: Literal["environment", "restricted"] | None = None,
        grants: Mapping[str, Literal["viewer", "editor"]] | None = None,
    ) -> dict:
        request: dict[str, Any] = {"dashboardId": self.id}
        if visibility is not None:
            request["visibility"] = "CONTENT_VISIBILITY_" + visibility.upper()
        if grants is not None:
            request["grants"] = {"grants": _grants(grants)}
        return self.client._call("UpdateDashboardSharing", **request)["sharing"]

    def revisions(self):
        return self.client._pages(
            "ListDashboardRevisions", "revisions", target={"dashboardId": self.id}
        )

    def revision(self, revision_id: str):
        return self.client._call(
            "GetDashboardRevision",
            target={"dashboardId": self.id},
            revisionId=revision_id,
        )["revision"]

    def restore(self, revision_id: str):
        return self.client._call(
            "RestoreDashboardRevision", dashboardId=self.id, revisionId=revision_id
        )["revisionId"]


@dataclass(frozen=True)
class HomeDashboard:
    client: DashboardClient

    def get(self) -> SavedDashboard | None:
        row = self.client._call(
            "GetContextualDashboard", location="CONTEXTUAL_DASHBOARD_LOCATION_HOME"
        ).get("dashboard")
        return SavedDashboard(self.client, row) if row else None

    def set(self, widgets: Items) -> SavedDashboard:
        result = self.client._call(
            "UpsertContextualDashboard",
            location="CONTEXTUAL_DASHBOARD_LOCATION_HOME",
            widgets=_artifact("", None, widgets).get("widgets", []),
        )
        return SavedDashboard(self.client, result["dashboard"])

    def reset(self):
        self.client._call(
            "ResetContextualDashboard", location="CONTEXTUAL_DASHBOARD_LOCATION_HOME"
        )

    def revisions(self):
        return self.client._pages(
            "ListDashboardRevisions",
            "revisions",
            target={"contextualLocation": "CONTEXTUAL_DASHBOARD_LOCATION_HOME"},
        )

    def revision(self, revision_id: str):
        return self.client._call(
            "GetDashboardRevision",
            target={"contextualLocation": "CONTEXTUAL_DASHBOARD_LOCATION_HOME"},
            revisionId=revision_id,
        )["revision"]

    def restore(self, revision_id: str):
        return self.client._call(
            "RestoreContextualDashboardRevision",
            location="CONTEXTUAL_DASHBOARD_LOCATION_HOME",
            revisionId=revision_id,
        )["revisionId"]
