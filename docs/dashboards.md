# Dashboard authoring

Import `chalkcompute.dashboard as d`. Build a dashboard locally and call
`get_or_create()` to save it. Dashboard names are scoped to the active
environment. `create()` always creates a new dashboard.

## Queries and widgets

| Query | Views |
| --- | --- |
| `Metrics(series, window="5m", formulas=...)` | Timeseries, Statistic |
| `Logs(query)`, `AccessLogs(query)`, `KubeEvents(query)` | Timeseries, Table, Statistic, TreeMap, Pie |
| `KubeState("pods")`, `KubeState("nodes")` | Table, Statistic, TreeMap, Pie |

A source table can show raw records or grouped aggregates. Apply `aggregate()`
to derive a second query and reuse the original. For example:

```python
access = d.AccessLogs()
paths = access.aggregate(d.Count(), group_by=["http_path"], limit=10)
slow = access.aggregate(d.Percentile("duration", 95), group_by=["http_path"])
traffic = d.Row(
    d.Table("Slow paths", slow, columns=[d.Column("group:http_path", width_px=320)], width=8),
    d.Pie("Request share", paths),
)
```

Use `Measure("sum", field)` or another aggregation from the source catalog for
numeric fields. Pie and tree map require one additive measure. A statistic
has one ungrouped output. It supports number formatting, units, and threshold
colors. Search-backed counts and sums also support rates such as `rate_per="1m"`.

```python
feature = d.Metric.feature_latency().where(feature_name="user.risk_score")
median, tail = feature.p50().label("p50"), feature.p95().label("p95")
latency = d.Timeseries("Feature latency", d.Metrics([median, tail], window="1m"))
ratio = d.Statistic("Tail / median", d.Metrics(
    [median, tail], formulas=[d.Formula.ratio(tail, median, label="ratio")]
))
```

Use `Metric(kind)` for any catalog metric. Its filters, groups, window function
and label can be refined independently. Add `Filter(scope="section",
targets=[Filter.metrics()])` to give viewers adjustable filters inside one
section. A dashboard-scoped filter applies across sections. Search sources and
Kubernetes object types each support their own filter target.

Add Markdown, section titles, monitor status, incidents, latest deployment,
or connection health directly to a dashboard. A notebook cell widget can be
placed on its owning notebook's app layout.

## Placement

A flat list wraps within 12 columns. A row accepts positional widgets or a
sequence. Explicit widths reserve columns, then the remaining widgets share
the available columns. The row takes the tallest widget's default height.
For example, `Row(traffic_tiles, height=3)` makes every tile three grid units
tall. `Place(widget, x=0, y=0, width=4, height=6)` sets exact coordinates.

## Saved dashboards

Use `DashboardClient().list(search=...)` to iterate over visible dashboards.
`built_ins()` lists built-in dashboards. A saved dashboard exposes its ID,
browser URL and artifact. Pass `frontend_url` to the client for a self-hosted UI.

- Update individual fields with `saved.update(name=..., description=..., controls=...)`.
  Supplying `widgets` replaces the entire grid.
- Create restricted content with `Sharing("restricted", {user_id: "viewer"})`
  on the dashboard definition. The owner can update visibility and grants with
  `saved.update_sharing(...)`.
- Use `saved.revisions()`, `saved.revision(id)`, and `saved.restore(id)` for history.
- `saved.delete()` deletes the selected dashboard.
- Administrators can use `client.home().set(widgets)` to update the environment
  home layout or `reset()` to restore the built-in default.
