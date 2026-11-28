"""House style of the repository: lines of at most 120 characters."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FILES = sorted([*ROOT.glob("src/**/*.py"), *ROOT.glob("tests/*.py"), *ROOT.glob(".github/workflows/*.yml"),
                ROOT / "pyproject.toml", ROOT / "README.md"])


@pytest.mark.skipif(not (ROOT / "src").is_dir(), reason="needs the checkout")
def test_no_line_is_longer_than_120_characters():
    long = [f"{path.relative_to(ROOT).as_posix()}:{number}" for path in FILES if path.is_file()
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1) if len(line) > 120]
    assert not long, long
