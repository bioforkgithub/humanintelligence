"""The record behind show_code(): the plain library code that does the same as the hi words used so far.

Each hi word appends one step to the recorder of its project or model: the line as the learner wrote it, and the
library code that does the same job (with its imports). A model starts from a copy of its project's steps, so its
show_code() gives the whole way from the table to that model. The text is a script that runs on its own, with
the library alone: tests run it.

Nothing is written to a file and nothing leaves the computer: the text is printed to the learner's own screen.
"""

from __future__ import annotations

import ast
import textwrap
from dataclasses import dataclass

HEADER = "# The same work in plain library code, written by humanintelligence (hi)."


@dataclass(frozen=True)
class Step:
    """One hi word: the line as written (said), the library code, and the imports that code needs."""

    said: str
    code: str
    imports: tuple[str, ...] = ()


def _check_python(text: str, what: str) -> None:
    try:
        ast.parse(text)
    except SyntaxError as error:
        raise ValueError(f"The {what} of a show_code() step is not valid Python: {error}") from error


class CodeRecorder:
    """The steps of one project or model, in the order they were done."""

    def __init__(self, steps: tuple[Step, ...] | list[Step] = ()) -> None:
        self._steps: list[Step] = list(steps)

    def record(self, said: str, code: str, imports: tuple[str, ...] | list[str] = ()) -> Step:
        """Add one step. code and each import must be valid Python (a wrong step is a bug in hi, not the
        learner's mistake, so this raises ValueError, not HiError)."""
        code = textwrap.dedent(code).strip("\n")
        imports = tuple(line.strip() for line in imports)
        _check_python(code, "code")
        for line in imports:
            _check_python(line, "import line")
            if not line.startswith(("import ", "from ")):
                raise ValueError(f"Not an import line: {line!r}")
        step = Step(said=said.strip(), code=code, imports=imports)
        self._steps.append(step)
        try:
            ast.parse(self.text())  # the whole script, with this step, must still be valid Python
        except SyntaxError as error:
            self._steps.pop()
            raise ValueError(f"show_code() would not be valid Python after this step: {error}") from error
        return step

    def copy(self) -> CodeRecorder:
        """A new recorder that starts with these steps (a model starts from its project)."""
        return CodeRecorder(self._steps)

    @property
    def steps(self) -> tuple[Step, ...]:
        return tuple(self._steps)

    def imports(self) -> list[str]:
        """Every import line once, in the order first needed."""
        seen: list[str] = []
        for step in self._steps:
            for line in step.imports:
                if line not in seen:
                    seen.append(line)
        return seen

    def text(self) -> str:
        """The whole script: the imports once at the top, then each step under the hi line it does."""
        parts = [HEADER]
        if self._steps:
            imports = self.imports()
            if imports:
                parts.append("\n".join(imports))
            for step in self._steps:
                # every line of the hi call is a comment, also when the learner wrote it over several lines
                said = "\n".join(f"# {line}".rstrip() for line in step.said.splitlines() or [""])
                parts.append(f"{said}\n{step.code}" if step.code else said)
        else:
            parts.append("# Nothing has been done yet.")
        return "\n\n".join(parts) + "\n"

    def show(self) -> str:
        """Print the script and give it back."""
        text = self.text()
        print(text, end="")
        return text
