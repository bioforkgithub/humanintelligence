"""The libraries hi uses, and plain install messages for the optional ones.

The base install has what most prediction work needs. The large libraries are optional parts ("extras") that the
learner installs when a word needs them; hi never installs or downloads anything by itself.

The lists here must agree with pyproject.toml: tests/test_optional.py checks that they do.
"""

from __future__ import annotations

import importlib
import importlib.util
from types import ModuleType

from ._errors import HiError, problem

# pip requirements of the base install (pyproject.toml [project] dependencies)
BASE = (
    "scikit-learn>=1.5",
    "imbalanced-learn>=0.12",
    "simplydata>=0.2",
    "shap>=0.45",
    "optuna>=3.6",
    "skops>=0.10",
)

# The optional parts (pyproject.toml [project.optional-dependencies]); "all" is every one of them together
EXTRAS = {
    "boost": ("xgboost>=2.0", "lightgbm>=4.0"),
    "deep": ("torch>=2.2", "lightning>=2.2", "torchvision>=0.17"),
    "text": ("spacy>=3.7", "scispacy>=0.5.4"),
    "maps": ("umap-learn>=0.5.5",),
}
ALL = "all"

# Every library hi may import: import name -> (pip name, optional part, or "" for the base install)
LIBRARIES = {
    "sklearn": ("scikit-learn", ""),
    "imblearn": ("imbalanced-learn", ""),
    "simplydata": ("simplydata", ""),
    "shap": ("shap", ""),
    "optuna": ("optuna", ""),
    "skops": ("skops", ""),
    "xgboost": ("xgboost", "boost"),
    "lightgbm": ("lightgbm", "boost"),
    "torch": ("torch", "deep"),
    "lightning": ("lightning", "deep"),
    "torchvision": ("torchvision", "deep"),
    "spacy": ("spacy", "text"),
    "scispacy": ("scispacy", "text"),
    "umap": ("umap-learn", "maps"),
}

# What each optional part is for, in the message
PART_IS_FOR = {
    "boost": "gradient boosting with XGBoost and LightGBM",
    "deep": "neural networks with PyTorch and Lightning",
    "text": "text with spaCy and scispaCy",
    "maps": "maps of data with UMAP",
}


def pip_name(requirement: str) -> str:
    """"scikit-learn>=1.5" -> "scikit-learn"."""
    for mark in "<>=!~[; ":
        requirement = requirement.split(mark)[0]
    return requirement.strip()


def install_message(library: str, needed_for: str) -> str:
    """The plain message shown when a library is missing. library is the import name ("xgboost")."""
    if library not in LIBRARIES:
        raise problem(f'"{library}" is not one of the libraries hi uses.', given=library, choices=LIBRARIES)
    package, part = LIBRARIES[library]
    if not part:
        return "\n".join([
            f"{needed_for} needs {package}, which is part of the base install of humanintelligence but is missing.",
            f"Install it with:  pip install {package}",
            "hi never installs or downloads anything by itself.",
        ])
    lines = [
        f"{needed_for} needs {package}, which is not installed.",
        f'It comes with the optional part [{part}] of humanintelligence ({PART_IS_FOR[part]}).',
        f'Install it with:  pip install "humanintelligence[{part}]"',
        f'or every optional part at once:  pip install "humanintelligence[{ALL}]"',
    ]
    if part == "deep":
        lines.append("For a GPU build of PyTorch, follow the install page at pytorch.org first.")
    lines.append("hi never installs or downloads anything by itself.")
    return "\n".join(lines)


def need(library: str, needed_for: str) -> ModuleType:
    """Import one of the LIBRARIES, or stop with a plain install message.

    need("xgboost", 'model_method="xgboost"') gives the xgboost module. Only names in LIBRARIES are imported.
    """
    if library not in LIBRARIES:
        raise problem(f'"{library}" is not one of the libraries hi uses.', given=library, choices=LIBRARIES)
    try:
        return importlib.import_module(library)
    except ImportError as error:
        raise HiError(install_message(library, needed_for)) from error


def has(library: str) -> bool:
    """Is one of the LIBRARIES installed? Looks without importing it."""
    if library not in LIBRARIES:
        raise problem(f'"{library}" is not one of the libraries hi uses.', given=library, choices=LIBRARIES)
    return importlib.util.find_spec(library) is not None
