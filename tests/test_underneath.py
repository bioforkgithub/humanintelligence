"""The underneath registry: every built word has an entry, and every entry gives what the library gives.

The probe entries in this file are not part of hi: they check that the checking code (humanintelligence/
_underneath/check.py) passes what agrees and catches what does not, before real entries arrive in Phase 1.
"""

from __future__ import annotations

import pytest

from humanintelligence._underneath import COMPARE_KINDS, UNDERNEATH, Entry, join, option_entries, underneath_line
from humanintelligence._underneath.check import check_entry, hi_names_in_library_code
from humanintelligence._words import KINDS, WORDS


# ---------------------------------------------------------------- the registry and the built words agree
def test_every_built_word_has_an_entry():
    words_with_entries = {entry.word for entry in UNDERNEATH.values()}
    missing = [word for word in WORDS if word not in words_with_entries]
    assert not missing, f"words without an underneath entry: {missing}"


def test_every_entry_belongs_to_a_built_word():
    strays = [key for key, entry in UNDERNEATH.items() if entry.word not in WORDS]
    assert not strays, f"entries for words that are not built: {strays}"


def test_word_keys_name_their_object():
    wrong = [word for word in WORDS if word.split(".")[0] not in KINDS or word.count(".") != 1]
    assert not wrong, wrong
    assert len(set(WORDS)) == len(WORDS)


@pytest.mark.parametrize("key", sorted(UNDERNEATH))
def test_each_entry_gives_what_the_library_gives(key):
    check_entry(UNDERNEATH[key])


# ---------------------------------------------------------------- the checking code, on probe entries
AGREE_VALUE = Entry(
    word="probe.value",
    ours="""
        from sklearn.metrics import balanced_accuracy_score
        balanced_accuracy_score([0, 0, 1, 1], [0, 1, 1, 1])
    """,
    code={"scikit-learn": """
        from sklearn.metrics import recall_score
        (recall_score([0, 0, 1, 1], [0, 1, 1, 1], pos_label=0) + recall_score([0, 0, 1, 1], [0, 1, 1, 1])) / 2
    """, "plain Python": "(1 / 2 + 2 / 2) / 2"},
)

AGREE_TABLE = Entry(
    word="probe.table",
    ours="""
        import pandas as pd
        import simplydata as sdata
        sdata.table(pd.DataFrame({"group": ["a", "b"], "rows": [3, 1]}))
    """,
    code={"pandas": """
        import pandas as pd
        pd.Series(["a", "a", "a", "b"]).value_counts().rename_axis("group").reset_index(name="count")
    """},
    compare="table",
    names={"rows": "count"},
)

AGREE_PRINTED = Entry(
    word="probe.printed",
    ours='print("Kept 2 rows aside.")\nprint("Rows: 8 training, 2 test")\nprint("Underneath: scikit-learn")',
    code={"plain Python": 'print("Rows: 8 training, 2 test")'},
    compare="printed",
)


@pytest.mark.parametrize("entry", [AGREE_VALUE, AGREE_TABLE, AGREE_PRINTED], ids=lambda e: e.word)
def test_the_check_passes_when_hi_and_the_library_agree(entry):
    assert check_entry(entry) == len(entry.code)


@pytest.mark.parametrize("entry, says", [
    (Entry(word="probe.value", ours="0.75", code={"plain Python": "0.7500001"}), "differ"),
    (Entry(word="probe.value", ours="[1, 2, 3]", code={"plain Python": "[1, 2]"}), "shape"),
    (Entry(word="probe.value", ours="'resistant'", code={"plain Python": "'susceptible'"}), "differ"),
    (Entry(word="probe.table", ours="import pandas as pd\npd.DataFrame({'a': [1], 'b': [2]})",
           code={"pandas": "import pandas as pd\npd.DataFrame({'b': [2], 'a': [1]})"}, compare="table"), "columns"),
    (Entry(word="probe.table", ours="import pandas as pd\npd.DataFrame({'a': [1.0]})",
           code={"pandas": "import pandas as pd\npd.DataFrame({'a': [1.1]})"}, compare="table"), "differ"),
    (Entry(word="probe.printed", ours="print('b')\nprint('a')", code={"plain Python": "print('a')\nprint('b')"},
           compare="printed"), "in this order"),
], ids=["number", "shape", "text", "column order", "table value", "printed order"])
def test_the_check_fails_when_they_differ(entry, says):
    with pytest.raises(AssertionError, match=says):
        check_entry(entry)


def test_the_tolerance_is_relative():
    loose = Entry(word="probe.value", ours="100.0", code={"plain Python": "100.0001"}, tolerance=1e-5)
    assert check_entry(loose) == 1


def test_the_library_code_may_not_use_hi():
    entry = Entry(word="probe.value", ours="1", code={
        "scikit-learn": "import humanintelligence as hi\nhi.about()\nmodel = 1\nmodel.real",
    })
    found = hi_names_in_library_code(entry)
    assert found == ["scikit-learn: imports humanintelligence", "scikit-learn: hi.about"]
    with pytest.raises(AssertionError, match="uses hi names"):
        check_entry(entry)


def test_an_entry_with_nothing_to_compare_needs_a_note():
    entry = Entry(word="probe.none", ours="None", compare="none", note="hi's own check of the column names.")
    assert check_entry(entry) == 0
    assert underneath_line(entry) == "hi's own check of the column names."
    with pytest.raises(ValueError, match="needs a note"):
        Entry(word="probe.none", ours="None", compare="none")


@pytest.mark.parametrize("fields, says", [
    (dict(compare="picture"), "is not one of"),
    (dict(code={}), "needs library code"),
    (dict(tolerance=-1.0), "cannot be negative"),
    (dict(names={"a": "b"}), "only for compare='table'"),
    (dict(code={"scikit-learn": "x = ("}), "not valid Python"),
])
def test_a_wrong_entry_is_refused(fields, says):
    settings = dict(word="probe.value", ours="1", code={"plain Python": "1"}) | fields
    with pytest.raises(ValueError, match=says):
        Entry(**settings)


def test_a_word_cannot_have_two_entries():
    with pytest.raises(ValueError, match="two underneath entries"):
        join([AGREE_VALUE, AGREE_VALUE])
    option = Entry(word="probe.value", option='rebalance="weights"', ours="1", code={"plain Python": "1"})
    registry = join([AGREE_VALUE, option])
    assert list(registry) == ["probe.value", 'probe.value rebalance="weights"']
    assert option_entries("probe.value", registry) == [option]


def test_the_underneath_line_names_the_library_calls_in_order():
    entry = Entry(word="probe.value", ours="1", code={
        "scikit-learn": """
            from sklearn.model_selection import train_test_split, cross_validate
            x_train, x_test = train_test_split(x, test_size=0.2, random_state=1)
            print(len(x_train))
            scores = cross_validate(model, x_train, y_train, cv=5)
        """,
        "imbalanced-learn": "pipeline = make_pipeline(SMOTE(random_state=1), model)",
    })
    assert underneath_line(entry) == ("scikit-learn train_test_split(), cross_validate() · "
                                      "imbalanced-learn make_pipeline(), SMOTE()")


def test_every_compare_kind_is_explained():
    assert set(COMPARE_KINDS) == {"value", "table", "printed", "none"}
    assert all(text for text in COMPARE_KINDS.values())
