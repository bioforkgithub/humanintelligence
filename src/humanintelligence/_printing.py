"""How hi prints: short plain paragraphs, then one "Underneath:" line naming the library calls.

say("Kept 103 rows aside as test rows.", underneath="scikit-learn train_test_split(stratify=...)")
prints:
    Kept 103 rows aside as test rows.
    Underneath: scikit-learn train_test_split(stratify=...)
"""

from __future__ import annotations

import textwrap

WIDTH = 110


def plain_text(*paragraphs: str, underneath: str = "", width: int = WIDTH) -> str:
    """The text say() prints. Lines that start with a space (tables, lists) are kept as they are."""
    lines: list[str] = []
    for paragraph in paragraphs:
        for line in str(paragraph).splitlines() or [""]:
            if line.startswith(" ") or len(line) <= width:
                lines.append(line.rstrip())
            else:
                lines.extend(textwrap.wrap(line, width=width, break_on_hyphens=False))
    if underneath:
        lines.extend(textwrap.wrap("Underneath: " + underneath, width=width, subsequent_indent="  ",
                                   break_on_hyphens=False))
    return "\n".join(lines)


def say(*paragraphs: str, underneath: str = "", width: int = WIDTH) -> str:
    """Print plain paragraphs (and the "Underneath:" line) and give back the text."""
    text = plain_text(*paragraphs, underneath=underneath, width=width)
    print(text)
    return text
