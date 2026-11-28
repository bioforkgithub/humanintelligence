"""hi's plain error messages: what went wrong, a guess, what can be used, what to do."""

import pytest

import humanintelligence as hi
from humanintelligence._errors import ISSUES_URL, problem, suggest, unknown_choice


def test_hierror_is_the_public_error_class():
    assert hi.HiError is problem("x").__class__
    assert issubclass(hi.HiError, Exception)


def test_a_message_has_its_parts_in_order():
    error = problem('The model method "random forst" is not known.', given="random forst",
                    choices=["random forest", "extra trees"], fix="Type hi.show_model_methods() to see them all.")
    assert str(error).splitlines() == [
        'The model method "random forst" is not known.',
        'Did you mean "random forest"?',
        'You can use: "random forest", "extra trees"',
        "Type hi.show_model_methods() to see them all.",
    ]


def test_no_guess_when_nothing_is_close():
    error = unknown_choice("model method", "banana", ["random forest", "extra trees"])
    assert "Did you mean" not in str(error)
    assert str(error).startswith('The model method "banana" is not known.')


def test_a_message_without_choices_is_one_line():
    assert str(problem("The table has no rows.")) == "The table has no rows."


def test_suggest_gives_the_closest_first():
    assert suggest("lightbgm", ["lightgbm", "xgboost", "light"])[0] == "lightgbm"
    assert suggest("zzz", ["lightgbm"]) == []


def test_errors_can_be_raised_and_caught():
    with pytest.raises(hi.HiError, match="Did you mean"):
        raise unknown_choice("score", "balanced acuracy", ["balanced accuracy", "recall"])


def test_the_issues_address_is_the_project_page():
    assert ISSUES_URL == "https://github.com/bioforkgithub/humanintelligence/issues"
