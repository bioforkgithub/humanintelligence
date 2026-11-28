"""humanintelligence: plain-English words for machine learning, deep learning and AI.

Import it as:  import humanintelligence as hi
This early release holds the groundwork only; hi.about() says where it stands and what comes next.
"""

from ._errors import HiError

__version__ = "0.0.1"

__all__ = ["HiError", "__version__", "about"]


def about() -> str:
    """Say what humanintelligence is and where it stands. hi.about()"""
    text = "\n".join([
        f"humanintelligence {__version__}: plain-English words for machine learning, deep learning and AI.",
        "Stage: Phase 0, the groundwork. There are no machine-learning words yet.",
        "Built so far: plain error messages, plain install messages for the optional parts, the record behind",
        "show_code() (the library code that does the same as each word), the checks that compare each word with",
        "its library, and privacy tests: no network, no logs, no files you did not ask for.",
        "Next (Phase 1): the first words of a prediction project: keep test rows aside, check models on the same",
        "folds, honest scores, and predictions for new rows.",
        "For data cleaning, tables, charts and statistics, use simplydata (import simplydata as sdata).",
    ])
    print(text)
    return text
