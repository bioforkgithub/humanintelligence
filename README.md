# humanintelligence

Plain-English words for machine learning, deep learning and AI in Python, by the author of
[simplydata](https://pypi.org/project/simplydata/).

```python
import humanintelligence as hi
hi.about()
```

**Early development.** This version holds the groundwork only: plain error and install messages, the record
behind `show_code()`, the checks that will compare each word with the library it calls, and privacy tests. It
has no machine-learning words yet.

## Install

```text
pip install humanintelligence
```

The optional parts `[boost]`, `[deep]`, `[text]`, `[maps]` and `[all]` only install libraries for words that
are still to come.

## Privacy

humanintelligence sends nothing over the network, keeps no logs and writes no file you did not ask for. Tests
check this on every change.
