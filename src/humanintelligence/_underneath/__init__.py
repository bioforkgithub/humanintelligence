"""The same work in the libraries underneath: one tested entry for each hi word.

Every built word (humanintelligence._words.WORDS) gets an entry here in the same change that builds it, plus one
entry for each option that changes what the word calls underneath. An entry keeps, once, the library code that
does the word's job: scikit-learn, imbalanced-learn, XGBoost, LightGBM, PyTorch and Lightning, SHAP, Optuna,
spaCy or UMAP, called directly. tests/test_underneath.py runs every entry next to the hi word and checks that both
give the same numbers, the same table, or the same printed lines (check.py). The manual's "The same underneath"
box, show_code() and the reliability study are made from these entries.

The library code holds no hi names: it can be copied into a script that does not use hi at all. Library code that
draws random numbers sets the same seed as hi (random_state=1), so the numbers are equal, not only close.

The entries are split by area into modules (one per phase); _MODULES lists them. Phase 0 builds the groundwork
only, so there are no entries yet.
"""

from __future__ import annotations

import ast
import textwrap
from collections.abc import Iterable
from dataclasses import dataclass, field

# How the test compares the two results
COMPARE_KINDS = {
    "value": "the number (or list of numbers, or text) the word gives, against the library's",
    "table": "the table the word gives, against the library's table (values and column order)",
    "printed": "for words that show something and give nothing back: every line the library code prints appears, "
               "in the same order, in what the word prints (spaces at the ends of lines left out)",
    "none": "nothing to compare: hi's own work, explained in one line (the note)",
}


@dataclass(frozen=True)
class Entry:
    """One hi word (or one option of it) and the same work in the library underneath.

    word:      the word's key in humanintelligence._words.WORDS ("project.train_model")
    ours:      the hi code the test runs; its last line gives the result
    code:      the library code, {library: code}, in the order shown. Each block is a separate way to do the same
               job and is compared with ours on its own. Its last line gives the result.
    option:    for the entry of one option: the option as written ("rebalance=") with the value used; empty for
               the word's own entry
    compare:   how the test compares (COMPARE_KINDS)
    tolerance: relative tolerance for numbers (equal seeds give equal numbers, so the default is tight)
    names:     for compare="table": hi's column name -> the library's column name
    choices:   "hi chooses" lines, one for each choice hi makes for the learner, in the order of the code
    also:      one line on what hi also does that the library code leaves out (warnings, printed sentences)
    note:      for compare="none": what hi does on its own, and how you would do it yourself
    """

    word: str
    ours: str
    code: dict = field(default_factory=dict)
    option: str = ""
    compare: str = "value"
    tolerance: float = 1e-9
    names: dict = field(default_factory=dict)
    choices: tuple = ()
    also: str = ""
    note: str = ""

    def __post_init__(self) -> None:
        if self.compare not in COMPARE_KINDS:
            raise ValueError(f"{self.key}: compare={self.compare!r} is not one of {sorted(COMPARE_KINDS)}")
        if not isinstance(self.code, dict):
            raise ValueError(f"{self.key}: code must be a dict {{library: code}}, not {type(self.code).__name__}")
        if self.compare == "none":
            if not self.note:
                raise ValueError(f"{self.key}: an entry with compare='none' needs a note")
            if self.code:
                raise ValueError(f"{self.key}: an entry with compare='none' runs no library code; give a note only")
        elif not self.code:
            raise ValueError(f"{self.key}: an entry needs library code (or compare='none' with a note)")
        if self.tolerance < 0:
            raise ValueError(f"{self.key}: the tolerance cannot be negative")
        if self.names and self.compare != "table":
            raise ValueError(f"{self.key}: names= is only for compare='table'")
        for what, source in [("hi", self.ours), *self.code.items()]:
            if not isinstance(source, str):
                raise ValueError(f"{self.key}: the {what} code must be text")
            try:
                tree = ast.parse(textwrap.dedent(source))
            except SyntaxError as error:
                raise ValueError(f"{self.key}: the {what} code is not valid Python: {error}") from error
            # value and table compare the result of the last line: it must be an expression, or the check would
            # compare None with None
            if self.compare in ("value", "table") and not (tree.body and isinstance(tree.body[-1], ast.Expr)):
                raise ValueError(f"{self.key}: the {what} code must end with the line that gives the result "
                                 "(an expression, not an assignment)")

    @property
    def key(self) -> str:
        """The key in UNDERNEATH: the word, or the word and the option ("project.train_model rebalance=")."""
        return f"{self.word} {self.option}" if self.option else self.word

    def blocks(self) -> list[tuple[str, str]]:
        """(library, code) of each block, in the order shown; code without its outer indent."""
        return [(library, textwrap.dedent(source).strip("\n")) for library, source in self.code.items()]

    def ours_code(self) -> str:
        return textwrap.dedent(self.ours).strip("\n")


def join(entries: Iterable[Entry]) -> dict[str, Entry]:
    """The registry from a list of entries; a word (or option) with two entries is refused."""
    found: dict[str, Entry] = {}
    for entry in entries:
        if entry.key in found:
            raise ValueError(f"{entry.key} has two underneath entries")
        found[entry.key] = entry
    return found


# The modules that hold entries, one per phase; each has a list ENTRIES
_MODULES: tuple = ()

UNDERNEATH: dict[str, Entry] = join(entry for module in _MODULES for entry in module.ENTRIES)


def option_entries(word: str, registry: dict[str, Entry] | None = None) -> list[Entry]:
    """The entries of a word's options, in the order they are written."""
    registry = UNDERNEATH if registry is None else registry
    return [e for e in registry.values() if e.word == word and e.option]


# ---------------------------------------------------------------- the one-line "Underneath:" name
# Calls that only set the stage are not named
_STAGE = {"print", "dict", "list", "len", "float", "int", "str", "range", "zip", "sorted", "round", "tuple"}


def _call_name(node: ast.Call) -> str:
    parts = []
    func = node.func
    while isinstance(func, ast.Attribute):
        parts.append(func.attr)
        func = func.value
    if isinstance(func, ast.Name):
        parts.append(func.id)
    return ".".join(reversed(parts))


def library_calls(entry: Entry) -> list[tuple[str, list[str]]]:
    """[(library, [calls])] for each block, in the order written: what the "Underneath:" line is made from.
    A call is named by its last part ("train_test_split()", "fit()")."""
    out = []
    for library, source in entry.blocks():
        calls = []
        nodes = sorted((n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call)),
                       key=lambda n: (n.lineno, n.col_offset))
        for node in nodes:
            name = _call_name(node).split(".")[-1]
            if name and name not in _STAGE and f"{name}()" not in calls:
                calls.append(f"{name}()")
        out.append((library, calls))
    return out


def underneath_line(entry: Entry) -> str:
    """One line for the printout and the manual: "scikit-learn train_test_split(), cross_validate()"."""
    if entry.compare == "none":
        return entry.note
    return " · ".join(f"{library} " + ", ".join(calls) for library, calls in library_calls(entry) if calls)
