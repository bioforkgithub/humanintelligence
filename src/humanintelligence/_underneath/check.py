"""Run an underneath entry: the hi code and each library block, side by side, and compare the results.

Used by tests/test_underneath.py (every entry, on every change) and later by the reliability study. The code that
runs is the code written in the entries of this package, never code from outside.
"""

from __future__ import annotations

import ast
import contextlib
import io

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


def run_block(source: str) -> tuple[object, str]:
    """Run a block of code in a fresh namespace; give back the value of its last line and what it printed."""
    tree = ast.parse(source)
    last = None
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last = ast.Expression(tree.body.pop().value)
    namespace: dict = {"__name__": "__underneath__"}
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(compile(tree, "<underneath>", "exec"), namespace)
        value = eval(compile(last, "<underneath>", "eval"), namespace) if last is not None else None
    return value, printed.getvalue()


def _as_frame(value):
    import pandas as pd

    if hasattr(value, "as_pandas"):  # a simplydata table
        value = value.as_pandas()
    if not isinstance(value, pd.DataFrame):
        raise AssertionError(f"expected a table, got {type(value).__name__}")
    return value.reset_index(drop=True)


def _same_values(ours, theirs, tolerance: float) -> None:
    import numpy as np

    if isinstance(ours, str) or isinstance(theirs, str):
        assert ours == theirs, f"hi gives {ours!r}, the library gives {theirs!r}"
        return
    a, b = np.asarray(ours), np.asarray(theirs)
    assert a.shape == b.shape, f"hi gives shape {a.shape}, the library gives shape {b.shape}"
    if a.dtype.kind in "biufc" and b.dtype.kind in "biufc":
        np.testing.assert_allclose(a, b, rtol=tolerance, atol=tolerance * 1e-3, equal_nan=True)
    else:
        assert a.tolist() == b.tolist(), f"hi gives {a.tolist()!r}, the library gives {b.tolist()!r}"


def compare(entry: Entry, ours: tuple[object, str], theirs: tuple[object, str]) -> None:
    """Raise AssertionError, in plain words, when hi's result and the library's differ (COMPARE_KINDS)."""
    kind = entry.compare
    if kind == "value":
        _same_values(ours[0], theirs[0], entry.tolerance)
    elif kind == "table":
        import pandas as pd

        a = _as_frame(ours[0]).rename(columns=entry.names)
        b = _as_frame(theirs[0])
        assert list(a.columns) == list(b.columns), f"hi's columns {list(a.columns)}, the library's {list(b.columns)}"
        pd.testing.assert_frame_equal(a, b, check_dtype=False, rtol=entry.tolerance,
                                      atol=entry.tolerance * 1e-3 if entry.tolerance else 0)
    elif kind == "printed":
        said = [line.rstrip() for line in ours[1].splitlines()]
        place = 0
        for line in (line.rstrip() for line in theirs[1].splitlines()):
            if not line:
                continue
            while place < len(said) and said[place] != line and line not in said[place]:
                place += 1
            assert place < len(said), f"the library prints {line!r}, which hi does not print (in this order)"
            place += 1
    elif kind == "none":
        return
    else:  # Entry checks this already
        raise AssertionError(f"unknown compare kind {kind!r}; known: {sorted(COMPARE_KINDS)}")


def check_entry(entry: Entry) -> int:
    """Run the entry and compare every library block with hi; give back how many blocks were compared."""
    found = hi_names_in_library_code(entry)
    assert not found, f"{entry.key}: the library code uses hi names: {found}"
    if entry.compare == "none":
        return 0
    ours = run_block(entry.ours_code())
    for library, source in entry.blocks():
        theirs = run_block(source)
        try:
            compare(entry, ours, theirs)
        except AssertionError as error:
            raise AssertionError(f"{entry.key}: hi and {library} differ: {error}") from error
    return len(entry.blocks())

