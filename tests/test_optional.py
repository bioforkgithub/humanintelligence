"""The optional parts: pyproject.toml and the install messages must say the same thing (H10)."""

from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import humanintelligence as hi
from humanintelligence import _optional

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


@pytest.fixture(scope="module")
def project():
    if not PYPROJECT.is_file():
        pytest.skip("pyproject.toml is not next to the tests (installed package)")
    return tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]


def test_the_base_install_matches_pyproject(project):
    assert tuple(project["dependencies"]) == _optional.BASE


def test_the_optional_parts_match_pyproject(project):
    extras = project["optional-dependencies"]
    assert set(extras) == set(_optional.EXTRAS) | {_optional.ALL}
    for part, requirements in _optional.EXTRAS.items():
        assert tuple(extras[part]) == requirements, part
    every = [r for requirements in _optional.EXTRAS.values() for r in requirements]
    assert extras[_optional.ALL] == every, "[all] must hold every optional part, in order"


def test_every_library_belongs_to_the_part_that_installs_it():
    base = {_optional.pip_name(r) for r in _optional.BASE}
    for library, (package, part) in _optional.LIBRARIES.items():
        if part:
            assert package in {_optional.pip_name(r) for r in _optional.EXTRAS[part]}, library
            assert package not in base, library
        else:
            assert package in base, library
    listed = {package for package, _ in _optional.LIBRARIES.values()}
    every = base | {_optional.pip_name(r) for rs in _optional.EXTRAS.values() for r in rs}
    assert every == listed, "every requirement has a library entry, and every library is installed by something"
    assert set(_optional.PART_IS_FOR) == set(_optional.EXTRAS)


@pytest.mark.parametrize("library", sorted(_optional.LIBRARIES))
def test_each_install_message_names_the_right_pip_command(library):
    package, part = _optional.LIBRARIES[library]
    message = _optional.install_message(library, 'model_method="something"', conda=False)
    assert message.startswith(f'model_method="something" needs {package}')
    assert "hi never installs or downloads anything by itself." in message
    assert "conda" not in message
    if part:
        assert f'pip install "humanintelligence[{part}]"' in message
        assert f'pip install "humanintelligence[{_optional.ALL}]"' in message
    else:
        assert f"pip install {package}" in message


@pytest.mark.parametrize("library", sorted(_optional.LIBRARIES))
def test_each_install_message_names_the_right_conda_command(library):
    """H10: the conda package holds everything except PyTorch, which comes from conda-forge."""
    package, part = _optional.LIBRARIES[library]
    message = _optional.install_message(library, 'model_method="something"', conda=True)
    assert message.startswith(f'model_method="something" needs {package}')
    assert "pip install" not in message
    if part == "deep":
        assert "conda install -c conda-forge pytorch torchvision lightning" in message
    elif part:
        assert "The conda package of humanintelligence includes it" in message
        assert "conda install -c conda-forge humanintelligence" in message
    else:
        assert f"conda install -c conda-forge {package}" in message


def test_conda_is_found_by_its_records_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(_optional.sys, "prefix", str(tmp_path))
    assert _optional.in_conda() is False
    (tmp_path / "conda-meta").mkdir()
    assert _optional.in_conda() is True
    assert "conda install" in _optional.install_message("xgboost", "this test")


@pytest.mark.parametrize("error", [ImportError("DLL load failed"), OSError("[WinError 126] module not found")])
def test_an_installed_but_broken_library_is_not_called_missing(monkeypatch, error):
    import importlib

    real = importlib.import_module

    def broken(name, *args, **kwargs):
        if name == "sklearn":
            raise error
        return real(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", broken)
    with pytest.raises(hi.HiError) as caught:
        _optional.need("sklearn", "this test")
    message = str(caught.value)
    assert "scikit-learn, which is installed but could not be loaded" in message
    assert f"{type(error).__name__}: {error}" in message
    assert "not installed" not in message
    assert caught.value.__cause__ is error


def test_a_missing_library_stops_with_the_install_message(monkeypatch):
    import importlib

    real = importlib.import_module

    def pretend_missing(name, *args, **kwargs):
        if name == "xgboost":
            raise ModuleNotFoundError("No module named 'xgboost'")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", pretend_missing)
    monkeypatch.setattr(_optional, "in_conda", lambda: False)
    monkeypatch.setattr(_optional, "_is_installed", lambda library: False)
    with pytest.raises(hi.HiError) as caught:
        _optional.need("xgboost", 'model_method="xgboost"')
    assert str(caught.value) == _optional.install_message("xgboost", 'model_method="xgboost"')
    assert 'pip install "humanintelligence[boost]"' in str(caught.value)


def test_an_installed_library_is_given_back():
    import sklearn

    assert _optional.need("sklearn", "this test") is sklearn
    assert _optional.has("sklearn") is True


def test_an_unknown_library_name_is_refused_with_a_guess():
    with pytest.raises(hi.HiError, match='Did you mean "xgboost"'):
        _optional.need("xgbost", "this test")


def test_pip_name_strips_versions_and_markers():
    assert _optional.pip_name("scikit-learn>=1.5") == "scikit-learn"
    assert _optional.pip_name("umap-learn>=0.5.5") == "umap-learn"
    assert _optional.pip_name("torch") == "torch"
    assert _optional.pip_name("spacy[lookups]>=3.7; python_version<'3.14'") == "spacy"


@pytest.mark.starts_subprocess
def test_importing_hi_loads_no_machine_learning_library():
    """import humanintelligence stays light: the libraries are imported by the words that need them."""
    heavy = sorted(_optional.LIBRARIES)
    code = ("import sys, humanintelligence; "
            f"print(sorted(m for m in {heavy!r} if m in sys.modules))")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"
