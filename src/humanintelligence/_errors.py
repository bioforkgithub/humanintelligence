"""Plain error messages.

hi never shows a learner a confusing library error when it can check the problem first. Every message hi raises
is a HiError, written in the same order:

1. what went wrong, in one sentence, naming the thing as the learner typed it;
2. "Did you mean ...?" when a close name exists;
3. what can be used instead;
4. what to do next.
"""

from __future__ import annotations

import difflib
from collections.abc import Iterable

ISSUES_URL = "https://github.com/bioforkgithub/humanintelligence/issues"


class HiError(Exception):
    """A problem explained in plain English. Every message hi raises is one of these."""


def suggest(given: str, choices: Iterable[str], how_many: int = 3, cutoff: float = 0.6) -> list[str]:
    """The names in choices closest to what was given, best first."""
    return difflib.get_close_matches(str(given), [str(c) for c in choices], n=how_many, cutoff=cutoff)


def problem(what: str, *, given: str | None = None, choices: Iterable[str] = (), fix: str = "") -> HiError:
    """A HiError in hi's message style.

    what:    what went wrong, one sentence
    given:   what the learner typed; with choices, the closest choice is offered as "Did you mean ...?"
    choices: the names that can be used; listed after the guess
    fix:     what to do next
    """
    choices = [str(c) for c in choices]
    lines = [what.strip()]
    if given is not None and choices:
        guess = suggest(given, choices, how_many=1)
        if guess:
            lines.append(f'Did you mean "{guess[0]}"?')
    if choices:
        lines.append("You can use: " + ", ".join(f'"{c}"' for c in choices))
    if fix:
        lines.append(fix.strip())
    return HiError("\n".join(lines))


def unknown_choice(kind: str, given: str, choices: Iterable[str]) -> HiError:
    """The message for a name hi does not know: unknown_choice("model method", "random forst", [...])."""
    return problem(f'The {kind} "{given}" is not known.', given=given, choices=choices)
