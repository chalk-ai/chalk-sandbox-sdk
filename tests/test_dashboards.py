import json
from unittest.mock import Mock

import pytest

import chalkcompute as cc
from chalkcompute import dashboard as d
from chalkcompute.dashboard._resource import DashboardClient


def widgets(*items):
    return cc.Dashboard("example", items)._initial()["dashboard"]["widgets"]


def test_layout_sequence_and_explicit_placements():
    a, b = d.Markdown("a", width=8), d.Markdown("b")
    header, left, right, last = widgets(
        d.SectionTitle("Traffic"),
        d.Row([a, b], height=3),
        d.Place(d.LatestDeployment(), 0, 4, 12, 5),
    )
    assert header["position"] == {"w": 12, "h": 1}
    assert left["position"] == {"y": 1, "w": 8, "h": 3}
    assert right["position"] == {"x": 8, "y": 1, "w": 4, "h": 3}
    assert last["position"] == {"y": 4, "w": 12, "h": 5}

    with pytest.raises(ValueError, match="overlaps"):
        widgets(a, d.Place(b, 0, 0, 1, 1))
    with pytest.raises(ValueError, match="12 columns"):
        widgets(d.Row(a, d.Markdown("c", width=6)))


def test_metric_query_with_filters_grouping_and_formula():
    base = d.Metric.feature_latency().where(feature_name="user.score")
    a, b = base.p50().label("p50"), base.p95().label("p95")
    frame = d.Metrics([a, b], formulas=[d.Formula.ratio(b, a, label="ratio")])
    (widget,) = widgets(d.Timeseries("Latency", frame))
    query = widget["dataWidget"]["metricQuery"]
    assert query["series"][0]["windowFunction"] == "WINDOW_FUNCTION_KIND_PERCENTILE_50"
    assert query["series"][1]["filters"][0]["value"] == ["user.score"]
    assert query["formulas"][0]["multiSeriesOperands"] == ["1", "0"]


def test_widget_wire_contract():
    requests = d.AccessLogs().aggregate(d.Count(), group_by=["http_path"])
    cells = widgets(
        d.Timeseries("traffic", requests),
        d.Pie("Share", requests),
        d.TreeMap("Share", requests),
        d.Statistic(
            "Errors",
            d.Logs("severity:ERROR").aggregate(d.Count()),
            rate_per="1m",
            coloring=d.Coloring([d.ColorRule(">", 0, "warning")]),
        ),
        d.Table("Evictions", d.KubeEvents("reason:Evicted")),
        d.Table("Nodes", d.KubeState("nodes")),
        d.Monitor("m"),
        d.Incidents(status="open"),
        d.LatestDeployment(),
        d.ConnectionHealth(["c"]),
        d.Markdown("triage"),
        d.SectionTitle("Pods"),
        d.Filter(scope="section", targets=[d.Filter.kube_state("pods")]),
        d.NotebookCell("notebook", "cell"),
    )
    assert (
        cells[1]["dataWidget"]["sourceQuery"] == cells[2]["dataWidget"]["sourceQuery"]
    )
    assert cells[3]["dataWidget"]["statistic"]["rateOptions"]["interval"] == "60s"
    assert cells[5]["kubeState"]["kind"] == "KUBE_OBJECT_KIND_NODE"
    assert (
        cells[-2]["filterWidget"]["targets"][0]["kubeState"]["kind"]
        == "KUBE_OBJECT_KIND_POD"
    )
    assert cells[-1]["notebookCell"]["cellId"] == "cell"


def test_get_or_create_and_masked_update(monkeypatch):
    connection = Mock()
    connection._api_server = "https://example.test"
    connection._rpc_metadata.return_value = [("x-chalk-env-id", "env")]
    http = Mock()
    http.post.return_value = Mock(
        status=200, content=b'{"dashboard":{"id":"id","environmentId":"env"}}'
    )
    monkeypatch.setattr("chalkcompute.dashboard._resource.SYNC_HTTP_CLIENT", http)
    client = DashboardClient(client=connection)
    saved = cc.Dashboard("compute", widgets=[d.Markdown("hello")]).get_or_create(
        client=client
    )
    assert http.post.call_args.args == (
        "https://example.test/chalk.server.v1.DashboardService/GetOrCreateDashboard",
    )
    assert (
        json.loads(http.post.call_args.kwargs["content"])["initial"]["dashboard"][
            "name"
        ]
        == "compute"
    )
    assert saved.url == "https://chalk.ai/environments/env/dashboards/id"
    saved.update(description="new")
    body = json.loads(http.post.call_args.kwargs["content"])
    assert body["updateMask"] == "description"
    assert body["dashboard"] == {"id": "id", "description": "new"}
    saved.update(widgets=[])
    body = json.loads(http.post.call_args.kwargs["content"])
    assert body["updateMask"] == "widgets"
    assert body["dashboard"]["widgets"] == []


def test_search_pagination_and_controls_only_update():
    client = DashboardClient()
    client._call = Mock(
        side_effect=[
            {"dashboards": [{"id": "a"}], "nextCursor": "page-2"},
            {"dashboards": [{"id": "b"}]},
            {"dashboard": {"id": "a"}},
        ]
    )
    dashboards = list(client.list(search="Traffic"))
    assert [item.id for item in dashboards] == ["a", "b"]
    assert client._call.call_args_list[1].kwargs == {
        "filters": {"search": "Traffic"},
        "cursor": "page-2",
    }
    dashboards[0].update(controls=d.Controls("7d", ["deployments"]))
    assert client._call.call_args.kwargs["dashboard"] == {"id": "a"}
    assert client._call.call_args.kwargs["controls"]["annotations"] == [
        "DASHBOARD_ANNOTATION_DEPLOYMENT_MARKERS"
    ]


def test_initial_sharing_and_revision_management():
    client = DashboardClient()
    client._call = Mock(return_value={"dashboard": {"id": "a"}})
    spec = cc.Dashboard("Private", sharing=d.Sharing("restricted", {"user": "viewer"}))
    saved = spec.create(client=client)
    assert client._call.call_args.kwargs["sharing"] == {
        "visibility": "CONTENT_VISIBILITY_RESTRICTED",
        "grants": [{"userId": "user", "role": "CONTENT_ROLE_VIEWER"}],
    }
    client._call.return_value = {"revisionId": "restored"}
    assert saved.restore("revision") == "restored"
    assert client._call.call_args.kwargs == {
        "dashboardId": "a",
        "revisionId": "revision",
    }
    assert client.home().restore("revision") == "restored"
    assert client._call.call_args.kwargs == {
        "location": "CONTEXTUAL_DASHBOARD_LOCATION_HOME",
        "revisionId": "revision",
    }
