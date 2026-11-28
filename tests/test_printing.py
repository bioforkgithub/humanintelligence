"""How hi prints: plain paragraphs, then the "Underneath:" line."""

from humanintelligence._printing import WIDTH, plain_text, say


def test_say_prints_and_gives_back_the_text(capsys):
    text = say("Kept 30 rows aside as test rows.", underneath="scikit-learn train_test_split(stratify=y)")
    assert text == "Kept 30 rows aside as test rows.\nUnderneath: scikit-learn train_test_split(stratify=y)"
    assert capsys.readouterr().out == text + "\n"


def test_long_lines_are_wrapped_and_table_lines_kept():
    long = "word " * 60
    table = "   lightgbm   average precision 0.81" + " " * 100 + "end"
    text = plain_text(long, table)
    lines = text.splitlines()
    assert all(len(line) <= WIDTH for line in lines[:-1])
    assert lines[-1] == table.rstrip()


def test_the_underneath_line_wraps_with_an_indent():
    text = plain_text("Done.", underneath=", ".join(f"call_number_{i}()" for i in range(20)))
    lines = text.splitlines()
    assert lines[1].startswith("Underneath: ")
    assert all(line.startswith("  ") for line in lines[2:])
