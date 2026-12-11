"""Dashboard widget constructors."""

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal
import re

from ._layout import Widget
from ._query import MetricFilter, Metrics, Source


def _data(
    name: str,
    query: Source | Metrics,
    viz: str,
    options: dict,
    size: tuple[int, int],
    width: int | None,
):
    fields = {"name": name, viz: options}
    if isinstance(query, Metrics):
        if viz not in ("timeseries", "statistic"):
            raise ValueError("Choose a timeseries or statistic for a metric query.")
        fields["metric_query"] = query.fields()
    elif query.source in ("POD", "NODE"):
        if viz == "timeseries":
            raise ValueError("Choose a current-state view for Kubernetes objects.")
        return Widget(
            {
                "kube_state": dict(
                    **fields,
                    kind="KUBE_OBJECT_KIND_" + query.source,
                    query=query.query,
                    aggregate_options=query.options,
                )
            },
            size,
            width,
        )
    else:
        fields["source_query"] = dict(
            data_source=query.source, query=query.query, aggregate_options=query.options
        )
    return Widget({"data_widget": fields}, size, width)


def Timeseries(
    name: str,
    query: Source | Metrics,
    *,
    style: str = "line",
    initially_hidden_series: Sequence[str] = (),
    y_axis_label: str | None = None,
    y_axis_soft_min: float | None = None,
    y_axis_soft_max: float | None = None,
    hide_falsy_in_tooltip: bool = False,
    width: int | None = None,
):
    return _data(
        name,
        query,
        "timeseries",
        dict(
            plot_style=style,
            initially_hidden_series=list(initially_hidden_series),
            y_axis_label=y_axis_label,
            y_axis_soft_min=y_axis_soft_min,
            y_axis_soft_max=y_axis_soft_max,
            hide_falsy_in_tooltip=hide_falsy_in_tooltip,
        ),
        (4, 4),
        width,
    )


@dataclass(frozen=True)
class Column:
    key: str
    width_px: int | None = None
    visible: bool | None = None


def Table(
    name: str,
    query: Source,
    *,
    columns: Sequence[Column] = (),
    column_order: Sequence[str] = (),
    width: int | None = None,
):
    return _data(
        name,
        query,
        "table",
        dict(columns=[asdict(c) for c in columns], column_order=list(column_order)),
        (8, 6) if query.options is None else (6, 4),
        width,
    )


def Pie(
    name: str,
    query: Source,
    *,
    show_legend: bool = True,
    show_labels: bool = True,
    multiple_rings: bool = False,
    width: int | None = None,
):
    return _data(
        name,
        query,
        "pie",
        dict(
            hide_legend=not show_legend,
            hide_labels=not show_labels,
            multiple_rings=multiple_rings,
        ),
        (4, 4),
        width,
    )


def TreeMap(name: str, query: Source, *, width: int | None = None):
    return _data(name, query, "tree_map", {}, (4, 4), width)


@dataclass(frozen=True)
class ColorRule:
    comparison: str
    value: float
    tone: str

    def fields(self):
        comparisons = {
            ">": "ABOVE",
            "<": "BELOW",
            ">=": "GREATER_EQUAL",
            "<=": "LESS_EQUAL",
            "==": "EQUAL",
            "!=": "NOT_EQUAL",
        }
        return dict(
            comparison="THRESHOLD_KIND_" + comparisons[self.comparison],
            value=self.value,
            tone="VALUE_TONE_"
            + ("YELLOW" if self.tone == "warning" else self.tone.upper()),
        )


@dataclass(frozen=True)
class Coloring:
    rules: Sequence[ColorRule]
    default_tone: str = "neutral"


def Statistic(
    name: str,
    query: Source | Metrics,
    *,
    compare_to_previous: bool = False,
    number_format: str | None = None,
    unit_label: str | None = None,
    coloring: Coloring | None = None,
    rate_per: str | None = None,
    rate_reduction: Literal["mean", "min", "max"] = "mean",
    width: int | None = None,
):
    options: dict[str, Any] = dict(
        compare_to_previous=compare_to_previous,
        number_format=number_format,
        unit_label=unit_label,
    )
    if coloring is not None:
        options["coloring"] = dict(
            rules=[r.fields() for r in coloring.rules],
            default_tone="VALUE_TONE_" + coloring.default_tone.upper(),
        )
    if rate_per is not None:
        match = re.fullmatch(r"([1-9][0-9]*)([smh])", rate_per)
        if not match:
            raise ValueError("Use a positive rate interval such as 30s, 1m, or 1h.")
        seconds = int(match[1]) * {"s": 1, "m": 60, "h": 3600}[match[2]]
        options["rate_options"] = dict(
            interval=f"{seconds}s", reduction="RATE_REDUCTION_" + rate_reduction.upper()
        )
    return _data(name, query, "statistic", options, (3, 1), width)


def SectionTitle(title: str):
    return Widget({"section_title": {"title": title}}, (12, 1), 12)


def Markdown(content: str, *, width: int | None = None):
    return Widget({"markdown": {"content": content}}, (6, 3), width)


def Monitor(monitor_id: str, *, width: int | None = None):
    return Widget({"monitor_widget": {"monitor_id": monitor_id}}, (4, 4), width)


def Incidents(
    *,
    status: Literal["open", "closed"] | None = None,
    linked_entity_kind: str | None = None,
    linked_entity_id: str | None = None,
    width: int | None = None,
):
    filters = dict(
        has_closed_filter=None if status is None else status == "closed",
        linked_entity_kind=linked_entity_kind,
        linked_entity_id_filter=linked_entity_id,
    )
    return Widget({"incident_widget": {"filters": filters}}, (6, 4), width)


def LatestDeployment(*, width: int | None = None):
    return Widget({"latest_deployment": {}}, (8, 5), width)


def ConnectionHealth(connection_ids: Sequence[str], *, width: int | None = None):
    return Widget(
        {"connection_health": {"connection_ids": list(connection_ids)}}, (4, 5), width
    )


class Filter(Widget):
    def __init__(
        self, *, scope: Literal["section", "dashboard"], targets: Sequence[dict]
    ):
        super().__init__(
            {
                "filter_widget": dict(
                    scope="DASHBOARD_FILTER_SCOPE_" + scope.upper(),
                    targets=list(targets),
                )
            },
            (12, 2),
            12,
        )

    @staticmethod
    def metrics(*defaults: MetricFilter):
        return {"metrics": {"default_filters": [f.fields() for f in defaults]}}

    @staticmethod
    def source(
        source: Literal["logs", "access_logs", "kube_events"], default_query: str = ""
    ):
        return {"source": {"data_source": source, "default_query": default_query}}

    @staticmethod
    def logs(default_query: str = ""):
        return Filter.source("logs", default_query)

    @staticmethod
    def kube_events(default_query: str = ""):
        return Filter.source("kube_events", default_query)

    @staticmethod
    def kube_state(kind: Literal["pods", "nodes"], default_query: str = ""):
        return {
            "kube_state": {
                "kind": "KUBE_OBJECT_KIND_" + {"pods": "POD", "nodes": "NODE"}[kind],
                "default_query": default_query,
            }
        }


def NotebookCell(
    notebook_id: str,
    cell_id: str,
    *,
    display: Literal["output", "source", "source_and_output"] = "output",
    width: int | None = None,
):
    """Render a cell on the owning notebook's app dashboard."""
    return Widget(
        {
            "notebook_cell": {
                "notebook_id": notebook_id,
                "cell_id": cell_id,
                "display": {"mode": "NOTEBOOK_CELL_DISPLAY_MODE_" + display.upper()},
            }
        },
        (6, 4),
        width,
    )
