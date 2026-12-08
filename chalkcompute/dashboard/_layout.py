"""Resolve authoring rows into the dashboard service's 12-column grid."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4


@dataclass(frozen=True)
class Widget:
    definition: dict[str, Any]
    size: tuple[int, int]
    width: int | None = None
    id: str = field(default_factory=lambda: str(uuid4()))


class Row:
    def __init__(self, *widgets: Widget | Sequence[Widget], height: int | None = None):
        if len(widgets) == 1 and isinstance(widgets[0], Sequence):
            widgets = tuple(widgets[0])
        self.widgets: list[Widget] = []
        for widget in widgets:
            if not isinstance(widget, Widget):
                raise TypeError("Pass widgets or one sequence of widgets to Row.")
            self.widgets.append(widget)
        if not self.widgets:
            raise ValueError("Add at least one widget to the row.")
        self.height = height

    def widths(self) -> list[int]:
        remaining = 12 - sum(w.width for w in self.widgets if w.width is not None)
        flexible = sum(w.width is None for w in self.widgets)
        if remaining < flexible:
            raise ValueError(
                "Row exceeds 12 columns. Reduce widget widths or start another row."
            )
        base, extra = divmod(remaining, flexible or 1)
        result = []
        for widget in self.widgets:
            width = widget.width
            if width is None:
                width = base + int(extra > 0)
                extra = max(0, extra - 1)
            result.append(width)
        return result


@dataclass(frozen=True)
class Place:
    widget: Widget
    x: int
    y: int
    width: int
    height: int


def layout(items: Sequence[Widget | Row | Place]) -> list[dict[str, Any]]:
    placements: list[Place] = []
    x = y = bottom = 0
    for item in items:
        if isinstance(item, Place):
            placements.append(item)
            bottom = max(bottom, item.y + item.height)
            x, y = 0, bottom
        elif isinstance(item, Row):
            y, x = bottom, 0
            height = (
                item.height
                if item.height is not None
                else max(w.size[1] for w in item.widgets)
            )
            for widget, width in zip(item.widgets, item.widths(), strict=True):
                placements.append(Place(widget, x, y, width, height))
                x += width
            bottom = y + height
            x, y = 0, bottom
        else:
            width = item.size[0] if item.width is None else item.width
            if x + width > 12:
                x, y = 0, bottom
            placements.append(Place(item, x, y, width, item.size[1]))
            bottom = max(bottom, y + item.size[1])
            x += width

    result = []
    seen = set()
    if len(placements) > 200:
        raise ValueError("A dashboard supports up to 200 widgets.")
    for index, p in enumerate(placements):
        if not (
            0 <= p.x
            and 0 <= p.y
            and p.width >= 1
            and p.height >= 1
            and p.x + p.width <= 12
            and p.y + p.height <= 10000
        ):
            raise ValueError(
                f"Widget {index + 1} exceeds the dashboard grid or has a nonpositive size."
            )
        if p.widget.id in seen:
            raise ValueError(
                "A widget appears twice. Construct a new widget for each placement."
            )
        seen.add(p.widget.id)
        for q in placements[:index]:
            if (
                p.x < q.x + q.width
                and q.x < p.x + p.width
                and p.y < q.y + q.height
                and q.y < p.y + p.height
            ):
                raise ValueError(
                    f"Widget {index + 1} overlaps another widget. Move or resize it."
                )
        result.append(
            dict(
                id=p.widget.id,
                position=dict(x=p.x, y=p.y, w=p.width, h=p.height),
                **p.widget.definition,
            )
        )
    return result
