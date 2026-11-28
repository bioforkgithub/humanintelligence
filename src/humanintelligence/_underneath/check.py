"""Run an underneath entry: the hi code and each library block, side by side, and compare the results.

Used by tests/test_underneath.py (every entry, on every change) and later by the reliability study. The code that
runs is the code written in the entries of this package, never code from outside.
"""

from __future__ import annotations

import ast
import contextlib
import io
import math
import re

from . import COMPARE_KINDS, Entry


def hi_names_in_library_code(entry: Entry) -> list[str]:
    """hi names found in the entry's library code (there should be none): an import of humanintelligence, or a
    name used as hi.something. A variable the code calls "model" is the library's own and is fine."""
    found = []
    for library, source in entry.blocks():
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                modules = [a.name for a in node.names] + ([node.module] if getattr(node, "module", None) else [])
                found += [f"{library}: imports {m}" for m in modules if m.split(".")[0] == "humanintelligence"]
            elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "hi":
                found.append(f"{library}: hi.{node.attr}")
            elif isinstance(node, ast.Name) and node.id == "humanintelligence":
                found.append(f"{library}: humanintelligence")
    return found


def ends_with_a_value(source: str) -> bool:
    """Does the code end with an expression (the line that gives the result)?"""
    tree = ast.parse(source)
    return bool(tree.body) and isinstance(tree.body[-1], ast.Expr)


def run_block(source: str, needs_value: bool = False) -> tuple[object, str]:
    """Run a block of code in a fresh namespace; give back the value of its last line and what it printed.

    needs_value: the last line must be an expression that gives the result (for compare="value" and "table"). Code
    that ends with an assignment would give None, and None == None would pass without comparing anything.
    """
    tree = ast.parse(source)
    last = None
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last = ast.Expression(tree.body.pop().value)
    elif needs_value:
        raise ValueError("the code must end with the line that gives the result (an expression, not an assignment)")
    namespace: dict = {"__name__": "__underneath__"}
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(compile(tree, "<underneath>", "exec"), namespace)
        value = eval(compile(last, "<underneath>", "eval"), namespace) if last is not None else None
    return value, printed.getvalue()


def _fail(message: str) -> None:
    """An explicit raise, so that the checks still work under python -O (which removes assert statements)."""
    raise AssertionError(message)


def _as_frame(value):
    import pandas as pd

    if hasattr(value, "as_pandas"):  # a simplydata table
        value = value.as_pandas()
    if not isinstance(value, pd.DataFrame):
        _fail(f"expected a table, got {type(value).__name__}")
    return value


def _same_values(ours, theirs, tolerance: float) -> None:
    import numpy as np

    if ours is None or theirs is None:
        _fail(f"hi gives {ours!r}, the library gives {theirs!r}: there is nothing to compare")
    if isinstance(ours, str) or isinstance(theirs, str):
        if ours != theirs:
            _fail(f"hi gives {ours!r}, the library gives {theirs!r}")
        return
    try:
        a, b = np.asarray(ours), np.asarray(theirs)
    except ValueError as error:  # a ragged list
        _fail(f"the results cannot be compared as numbers: {error}")
    if a.shape != b.shape:
        _fail(f"hi gives shape {a.shape}, the library gives shape {b.shape}")
    if (a.dtype.kind == "b") != (b.dtype.kind == "b"):
        _fail(f"one side gives yes/no values and the other numbers: hi {a.tolist()!r}, library {b.tolist()!r}")
    if a.dtype.kind in "biufc" and b.dtype.kind in "biufc":
        np.testing.assert_allclose(a, b, rtol=tolerance, atol=tolerance * 1e-3, equal_nan=True)
    elif a.tolist() != b.tolist():
        _fail(f"hi gives {a.tolist()!r}, the library gives {b.tolist()!r}")


_NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def same_line(said: str, line: str, tolerance: float) -> bool:
    """Is a printed line of hi the same as the library's line? Whole lines are compared: the words exactly (spaces
    at the ends left out), the numbers by value, within the tolerance. "0.8" is not the same line as "score 0.85"."""
    said, line = said.strip(), line.strip()
    if _NUMBER.split(said) != _NUMBER.split(line):
        return False
    numbers_said, numbers_line = _NUMBER.findall(said), _NUMBER.findall(line)
    return len(numbers_said) == len(numbers_line) and all(
        math.isclose(float(a), float(b), rel_tol=tolerance, abs_tol=tolerance * 1e-3)
        for a, b in zip(numbers_said, numbers_line))


def compare(entry: Entry, ours: tuple[object, str], theirs: tuple[object, str]) -> None:
    """Raise AssertionError, in plain words, when hi's result and the library's differ (COMPARE_KINDS)."""
    kind = entry.compare
    if kind == "value":
        _same_values(ours[0], theirs[0], entry.tolerance)
    elif kind == "table":
        import pandas as pd

        a = _as_frame(ours[0]).rename(columns=entry.names)
        b = _as_frame(theirs[0])
        if list(a.columns) != list(b.columns):
            _fail(f"hi's columns {list(a.columns)}, the library's {list(b.columns)}")
        # Row labels count, unless both tables simply number their rows 0, 1, 2 ...
        if isinstance(a.index, pd.RangeIndex) and isinstance(b.index, pd.RangeIndex):
            a, b = a.reset_index(drop=True), b.reset_index(drop=True)
        pd.testing.assert_frame_equal(a, b, check_dtype=False, check_index_type=False, rtol=entry.tolerance,
                                      atol=entry.tolerance * 1e-3 if entry.tolerance else 0)
    elif kind == "printed":
        said = [line for line in ours[1].splitlines() if line.strip()]
        lines = [line for line in theirs[1].splitlines() if line.strip()]
        if not lines:
            _fail("the library code prints nothing, so there is nothing to compare")
        place = 0
        for line in lines:
            while place < len(said) and not same_line(said[place], line, entry.tolerance):
                place += 1
            if place >= len(said):
                _fail(f"the library prints {line.strip()!r}, which hi does not print (in this order)")
            place += 1
    elif kind == "none":
        return
    else:  # Entry checks this already
        _fail(f"unknown compare kind {kind!r}; known: {sorted(COMPARE_KINDS)}")


def check_entry(entry: Entry) -> int:
    """Run the entry and compare every library block with hi; give back how many blocks were compared."""
    found = hi_names_in_library_code(entry)
    if found:
        _fail(f"{entry.key}: the library code uses hi names: {found}")
    if entry.compare == "none":
        return 0
    needs_value = entry.compare in ("value", "table")
    ours = run_block(entry.ours_code(), needs_value)
    for library, source in entry.blocks():
        theirs = run_block(source, needs_value)
        try:
            compare(entry, ours, theirs)
        except (AssertionError, ValueError, TypeError) as error:
            raise AssertionError(f"{entry.key}: hi and {library} differ: {error}") from error
    return len(entry.blocks())
