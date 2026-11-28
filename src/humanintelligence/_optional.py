"""The libraries hi uses, and plain install messages for the optional ones.

The base install has what most prediction work needs. The large libraries are optional parts ("extras") that the
learner installs when a word needs them; hi never installs or downloads anything by itself.

The lists here must agree with pyproject.toml: tests/test_optional.py checks that they do.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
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


# The conda package of humanintelligence holds everything except PyTorch (H10); PyTorch comes from conda-forge
CONDA_DEEP = "conda install -c conda-forge pytorch torchvision lightning"


def in_conda() -> bool:
    """Is this Python a conda environment? (conda keeps its records in a conda-meta folder.)"""
    return os.path.isdir(os.path.join(sys.prefix, "conda-meta"))


def _not_one_of_ours(library: str) -> HiError:
    return problem(f'"{library}" is not one of the libraries hi uses.', given=library, choices=LIBRARIES)


def install_message(library: str, needed_for: str, conda: bool | None = None) -> str:
    """The plain message shown when a library is missing. library is the import name ("xgboost"); conda says
    whether to give conda commands (default: when this Python is a conda environment)."""
    if library not in LIBRARIES:
        raise _not_one_of_ours(library)
    conda = in_conda() if conda is None else conda
    package, part = LIBRARIES[library]
    if not part:
        lines = [f"{needed_for} needs {package}, which is part of the base install of humanintelligence but is "
                 "missing.",
                 f"Install it with:  conda install -c conda-forge {package}" if conda
                 else f"Install it with:  pip install {package}"]
    elif conda and part == "deep":
        lines = [f"{needed_for} needs {package}, which is not installed.",
                 f"The conda package of humanintelligence leaves out PyTorch ({PART_IS_FOR[part]}).",
                 f"Install it with:  {CONDA_DEEP}",
                 "For a GPU build of PyTorch, follow the install page at pytorch.org first."]
    elif conda:
        lines = [f"{needed_for} needs {package}, which is not installed.",
                 f"The conda package of humanintelligence includes it ({PART_IS_FOR[part]}), so this environment "
                 "may hold an older install of hi, or one made with pip.",
                 "Install it with:  conda install -c conda-forge humanintelligence",
                 f"or only this library:  conda install -c conda-forge {package}"]
    else:
        lines = [f"{needed_for} needs {package}, which is not installed.",
                 f"It comes with the optional part [{part}] of humanintelligence ({PART_IS_FOR[part]}).",
                 f'Install it with:  pip install "humanintelligence[{part}]"',
                 f'or every optional part at once:  pip install "humanintelligence[{ALL}]"']
        if part == "deep":
            lines.append("For a GPU build of PyTorch, follow the install page at pytorch.org first.")
    lines.append("hi never installs or downloads anything by itself.")
    return "\n".join(lines)


def broken_message(library: str, needed_for: str, error: BaseException, conda: bool | None = None) -> str:
    """The message when a library is installed but cannot be loaded (a broken or mixed install)."""
    conda = in_conda() if conda is None else conda
    package = LIBRARIES[library][0]
    again = (f"conda install -c conda-forge --force-reinstall {package}" if conda
             else f"pip install --force-reinstall {package}")
    return "\n".join([
        f"{needed_for} needs {package}, which is installed but could not be loaded:",
        f"  {type(error).__name__}: {error}",
        f"Installing it again often helps:  {again}",
        "hi never installs or downloads anything by itself.",
    ])


def _is_installed(library: str) -> bool:
    try:
        return importlib.util.find_spec(library) is not None
    except (ImportError, ValueError):  # found, but its import machinery is broken
        return True


def need(library: str, needed_for: str) -> ModuleType:
    """Import one of the LIBRARIES, or stop with a plain message: how to install it when it is missing, or that it
    is installed but broken (with the original error) when it cannot be loaded.

    need("xgboost", 'model_method="xgboost"') gives the xgboost module. Only names in LIBRARIES are imported.
    """
    if library not in LIBRARIES:
        raise _not_one_of_ours(library)
    try:
        return importlib.import_module(library)
    except (ImportError, OSError) as error:
        if _is_installed(library):
            raise HiError(broken_message(library, needed_for, error)) from error
        raise HiError(install_message(library, needed_for)) from error


def has(library: str) -> bool:
    """Is one of the LIBRARIES installed? Looks without importing it."""
    if library not in LIBRARIES:
        raise _not_one_of_ours(library)
    return _is_installed(library)
