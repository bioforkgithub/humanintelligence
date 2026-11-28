import humanintelligence as hi


def test_about_names_the_package_and_version(capsys):
    text = hi.about()
    assert text.startswith(f"humanintelligence {hi.__version__}")
    assert text in capsys.readouterr().out


def test_about_says_where_hi_stands_and_what_comes_next():
    text = hi.about()
    assert "Phase 0" in text and "no machine-learning words yet" in text
    assert "Next (Phase 1)" in text
    assert "simplydata" in text


def test_the_public_names_are_few_and_listed():
    assert sorted(hi.__all__) == ["HiError", "__version__", "about"]
    assert all(hasattr(hi, name) for name in hi.__all__)
