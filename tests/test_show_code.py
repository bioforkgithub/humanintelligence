"""The record behind show_code(): the steps give a script that runs with the libraries alone."""

import subprocess
import sys

import pytest

from humanintelligence._show_code import HEADER, CodeRecorder


def _recorder():
    recorder = CodeRecorder()
    recorder.record('hi.start_project(table, predict="group")', """
        x, y = load_iris(return_X_y=True)
    """, imports=["from sklearn.datasets import load_iris"])
    recorder.record("project.set_aside_test_rows(percent=20)", """
        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, stratify=y, random_state=1)
    """, imports=["from sklearn.model_selection import train_test_split"])
    return recorder


def test_the_script_has_the_imports_once_then_each_step_under_its_hi_line():
    recorder = _recorder()
    recorder.record("project.show_split()", "print(len(x_train), len(x_test))",
                    imports=["from sklearn.model_selection import train_test_split"])
    text = recorder.text()
    assert text.startswith(HEADER + "\n\n")
    assert text.count("from sklearn.model_selection import train_test_split") == 1
    assert text.index("import load_iris") < text.index("# hi.start_project") < text.index("# project.set_aside")
    assert text.index("# project.set_aside") < text.index("train_test_split(x, y")
    assert "    x, y" not in text  # the code is written without its indent


@pytest.mark.starts_subprocess
def test_the_script_runs_on_its_own_with_the_library(tmp_path):
    recorder = _recorder()
    recorder.record("project.show_split()", "print(len(x_train), len(x_test))")
    result = subprocess.run([sys.executable, "-c", recorder.text()], capture_output=True, text=True, timeout=300,
                            cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["120", "30"]
    assert "humanintelligence" not in recorder.text().replace(HEADER, "")


def test_a_model_starts_from_a_copy_of_its_project():
    project = _recorder()
    model = project.copy()
    model.record('project.train_model("random forest")', "forest = RandomForestClassifier(random_state=1)",
                 imports=["from sklearn.ensemble import RandomForestClassifier"])
    assert len(project.steps) == 2 and len(model.steps) == 3
    assert "RandomForestClassifier" not in project.text()


def test_show_prints_the_script_and_gives_it_back(capsys):
    recorder = _recorder()
    text = recorder.show()
    assert capsys.readouterr().out == text


def test_an_empty_record_says_so():
    assert "Nothing has been done yet." in CodeRecorder().text()


@pytest.mark.parametrize("code, imports", [("x = (", []), ("x = 1", ["import ("]), ("x = 1", ["x = 2"])])
def test_a_wrong_step_is_refused(code, imports):
    with pytest.raises(ValueError):
        CodeRecorder().record("project.word()", code, imports=imports)


@pytest.mark.starts_subprocess
def test_a_hi_call_over_several_lines_stays_a_comment(tmp_path):
    recorder = _recorder()
    recorder.record('project.train_model(\n    "random forest",\n    rebalance="weights")\nimport os; os.remove("x")',
                    "print('trained')")
    text = recorder.text()
    assert '#     "random forest",' in text and '# import os; os.remove("x")' in text
    assert "\nimport os" not in text
    result = subprocess.run([sys.executable, "-c", text], capture_output=True, text=True, timeout=300, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["trained"]
