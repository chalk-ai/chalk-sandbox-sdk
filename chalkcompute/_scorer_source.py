"""Materialize source for SDK scorers with literal closure configuration."""

from __future__ import annotations

import ast
import inspect
import math
import textwrap
from collections.abc import Callable
from typing import Any

from chalkcompute._evaluation import EvaluationScorerResult


def scorer_compilation_source(
    wrapper_source: str, body: Callable[..., EvaluationScorerResult]
) -> str | None:
    """Copy the real body and its SDK helpers into a self-contained module.

    Only exact_match opts in. Unsupported captures keep the normal Python
    deployment without advertising a compilation source.
    """
    imports = {
        "Any": Any,
        "EvaluationScorerResult": EvaluationScorerResult,
        "__chalk_result__": EvaluationScorerResult,
    }
    bindings: dict[str, Any] = dict(imports)
    definitions: list[ast.stmt] = []

    def capture(name: str, value: Any) -> bool:
        if name in bindings:
            # Every lifted definition shares one module namespace. Conflicting
            # captures must fall back rather than silently rebind a helper.
            return bindings[name] is value
        bindings[name] = value
        if type(value) in (str, bool, int, float, type(None)):
            if type(value) is float and not math.isfinite(value):
                return False
            definitions.append(
                ast.Assign(
                    targets=[ast.Name(id=name, ctx=ast.Store())],
                    value=ast.Constant(value),
                )
            )
            return True
        if not inspect.isfunction(value) or value.__module__ != body.__module__:
            return False
        try:
            node = ast.parse(textwrap.dedent(inspect.getsource(value))).body[0]
            closure = inspect.getclosurevars(value)
        except (OSError, TypeError, SyntaxError):
            return False
        if not isinstance(node, ast.FunctionDef) or node.decorator_list:
            return False
        for dependency, captured in {**closure.globals, **closure.nonlocals}.items():
            if not capture(dependency, captured):
                return False
        node.name = name
        definitions.append(node)
        return True

    if not capture("__chalk_body__", body):
        return None
    module = ast.Module(
        body=definitions + ast.parse(wrapper_source).body, type_ignores=[]
    )
    return (
        "from typing import Any\n"
        "from chalkcompute import EvaluationScorerResult\n"
        "from chalkcompute import EvaluationScorerResult as __chalk_result__\n\n"
        + ast.unparse(ast.fix_missing_locations(module))
        + "\n"
    )
