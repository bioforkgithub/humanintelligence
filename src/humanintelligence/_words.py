"""The hi words that are built, by key: "hi.start_project" (a function), "project.train_model" (a step on a
project), "model.check_on_test_rows" (a step on a model).

A word joins this list in the same change that builds it. tests/test_underneath.py checks that every word here
has an entry in the underneath registry (the same work done with the library itself) and that every entry
belongs to a word here. Phase 0 builds the groundwork only, so no word is built yet.
"""

from __future__ import annotations

WORDS: tuple[str, ...] = ()

# The objects a word can belong to, as the first part of its key
KINDS = ("hi", "project", "model", "images", "language_model")
