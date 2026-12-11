"""Composable queries for dashboard widgets."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal
from datetime import timedelta


@dataclass(frozen=True)
class Measure:
    function: str
    field: str | None = None
    percentile: float | None = None

    def fields(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "function": "AGGREGATION_FUNCTION_" + self.function.upper()
        }
        if self.field is not None:
            result["field"] = self.field
        if self.percentile is not None:
            result["params"] = {"percentile": self.percentile}
        return result


def Count() -> Measure:
    return Measure("count")


def Percentile(field: str, percentile: float) -> Measure:
    return Measure("percentile", field, percentile)


@dataclass(frozen=True)
class Source:
    source: str
    query: str
    options: dict[str, Any] | None = None

    def aggregate(
        self,
        *measures: Measure,
        group_by: Sequence[str] = (),
        limit: int | None = None,
        order: Literal["asc", "desc"] = "desc",
        order_by: int = 0,
        other: Literal["unspecified", "omit", "fold"] = "unspecified",
        none: Literal["include", "exclude"] = "include",
    ) -> Source:
        if not measures:
            raise ValueError("Choose at least one aggregation.")
        options = dict(
            aggregations=[m.fields() for m in measures],
            group_by=list(group_by),
            order="SORT_ORDER_" + order.upper(),
            order_by=order_by,
            other_row_mode="OTHER_ROW_MODE_" + other.upper(),
            none_row_mode="NONE_ROW_MODE_" + none.upper(),
        )
        if limit is not None:
            options["limit"] = limit
        return replace(self, options=options)


def Logs(query: str = "") -> Source:
    return Source("logs", query)


def AccessLogs(query: str = "") -> Source:
    return Source("access_logs", query)


def KubeEvents(query: str = "") -> Source:
    return Source("kube_events", query)


def KubeState(kind: Literal["pods", "nodes"], query: str = "") -> Source:
    return Source({"pods": "POD", "nodes": "NODE"}[kind], query)


@dataclass(frozen=True)
class MetricFilter:
    kind: str
    values: Sequence[str]
    comparator: Literal["eq", "neq", "one_of"] = "eq"

    def fields(self):
        return dict(
            kind="FILTER_KIND_" + self.kind.upper(),
            value=list(self.values),
            comparator="COMPARATOR_KIND_" + self.comparator.upper(),
        )


@dataclass(frozen=True)
class Metric:
    """Select any catalog metric by name, then refine the series without mutating it."""

    kind: str
    function: str = "unspecified"
    name: str | None = None
    filters: tuple[MetricFilter, ...] = ()
    groups: tuple[str, ...] = ()
    time_shift: timedelta | None = None

    @classmethod
    def feature_latency(cls):
        return cls("feature_latency")

    @classmethod
    def feature_request_count(cls):
        return cls("feature_request_count")

    @classmethod
    def sandbox_startup_latency(cls):
        return cls("sandbox_startup_latency")

    @classmethod
    def function_call_queue_depth(cls):
        return cls("function_call_queue_depth")

    def where(self, *filters: MetricFilter, **equals: str) -> Metric:
        return replace(
            self,
            filters=(
                *self.filters,
                *filters,
                *(MetricFilter(k, (v,)) for k, v in equals.items()),
            ),
        )

    def shifted(self, delta: timedelta) -> Metric:
        if delta <= timedelta(0):
            raise ValueError("Choose a positive series time shift.")
        return replace(self, time_shift=delta)

    def group_by(self, *dimensions: str) -> Metric:
        return replace(self, groups=(*self.groups, *dimensions))

    def label(self, name: str) -> Metric:
        return replace(self, name=name)

    def aggregate(self, function: str) -> Metric:
        return replace(self, function=function)

    def p50(self):
        return self.aggregate("percentile_50")

    def p95(self):
        return self.aggregate("percentile_95")

    def count(self):
        return self.aggregate("count")

    def mean(self):
        return self.aggregate("mean")

    def fields(self):
        return dict(
            metric="METRIC_KIND_" + self.kind.upper(),
            time_shift=None
            if self.time_shift is None
            else f"{self.time_shift.total_seconds():.6f}s",
            name=self.name,
            filters=[f.fields() for f in self.filters],
            group_by=["GROUP_BY_KIND_" + g.upper() for g in self.groups],
            window_function="WINDOW_FUNCTION_KIND_" + self.function.upper(),
        )


@dataclass(frozen=True)
class Formula:
    kind: str
    operands: Sequence[Metric]
    label: str

    @classmethod
    def ratio(cls, numerator: Metric, denominator: Metric, *, label: str):
        return cls("ratio", (numerator, denominator), label)

    def fields(self, series: Sequence[Metric]):
        if not self.operands:
            raise ValueError(f"Choose series operands for formula {self.label!r}.")
        try:
            indices = [series.index(operand) for operand in self.operands]
        except ValueError as exc:
            raise ValueError(
                f"Include every operand of {self.label!r} in the metric query's series."
            ) from exc
        key = "single_series_operands" if len(indices) == 1 else "multi_series_operands"
        return {
            "kind": "METRIC_FORMULA_KIND_" + self.kind.upper(),
            "name": self.label,
            key: indices[0] if len(indices) == 1 else indices,
        }


@dataclass(frozen=True)
class DriftFormula:
    kind: Literal["ks_stat", "ks_test", "ks_threshold"]
    dataset: str
    feature: str
    label: str
    revision_id: str | None = None

    def fields(self, series: Sequence[Metric]):
        return dict(
            kind="METRIC_FORMULA_KIND_" + self.kind.upper(),
            name=self.label,
            dataset_feature_operands=dict(
                dataset=self.dataset, feature=self.feature, revision_id=self.revision_id
            ),
        )


@dataclass(frozen=True)
class Metrics:
    series: Sequence[Metric]
    window: str = "5m"
    display_window: str | None = None
    formulas: Sequence[Formula | DriftFormula] = ()

    def fields(self):
        return dict(
            series=[s.fields() for s in self.series],
            window_period=self.window,
            display_window_period=self.display_window,
            formulas=[f.fields(self.series) for f in self.formulas],
        )
