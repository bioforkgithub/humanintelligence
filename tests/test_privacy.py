"""Privacy: humanintelligence never sends, uploads or logs your data, downloads nothing by itself, and writes files
only where you ask.

hi is used on sensitive data (patients, surveillance, ...). These tests hold it to that, on every change. They
read the source (static checks), so they do not depend on which optional libraries are installed:

(a) the source has no network code and no telemetry, tracking or crash-report packages;
(b) nothing is downloaded at run time (no dataset fetchers, model hubs or weight downloads);
(c) the source writes no file, except in the words that save a file the learner names (none yet);
(d) the source does not log, and importing hi adds no log handler and writes nothing;
(e) the library code of the underneath registry (run by the tests, shown in the manual) has no network code;
(f) the whole test suite runs with outgoing connections blocked (tests/conftest.py), and that guard is checked here.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import humanintelligence as hi

_CHECKOUT = Path(__file__).resolve().parents[1] / "src" / "humanintelligence"
PACKAGE = _CHECKOUT if _CHECKOUT.is_dir() else Path(hi.__file__).resolve().parent
SRC = PACKAGE.parent
SOURCE_FILES = sorted(PACKAGE.rglob("*.py"))


def _name(path: Path, base: Path = PACKAGE) -> str:
    return path.relative_to(base).as_posix()


def _tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _with_functions(tree):
    """(node, name of the function it is in, or "<module>") for every node."""
    def walk(node, function):
        for child in ast.iter_child_nodes(node):
            inside = child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else function
            yield child, inside
            yield from walk(child, inside)

    yield from walk(tree, "<module>")


def _dotted(node) -> str:
    """"urllib.request.urlopen" for an attribute chain; "" for anything else."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return ""


def _called(node: ast.Call) -> tuple[str, str]:
    """(last name, dotted name) of what a call calls; getattr(module, "name")(...) counts as a call of name."""
    called = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
    dotted = _dotted(node.func) or called
    if called == "getattr" and len(node.args) > 1 and isinstance(node.args[1], ast.Constant):
        called = dotted = str(node.args[1].value)
    return called, dotted


# ---------------------------------------------------------------- (a) no network code, no telemetry
# Modules that can talk to the network (or start programs that can); telemetry, tracking and crash-report packages;
# experiment trackers and dashboards (they send runs to a server or keep logs)
NETWORK_MODULES = {
    "urllib", "urllib3", "http", "socket", "socketserver", "ssl", "requests", "httpx", "aiohttp", "ftplib",
    "smtplib", "poplib", "imaplib", "nntplib", "telnetlib", "xmlrpc", "webbrowser", "asyncio", "subprocess", "pty",
    "pycurl", "paramiko", "websocket", "websockets", "grpc", "boto3", "botocore", "fsspec", "pooch", "sentry_sdk",
    "posthog", "mixpanel", "analytics", "segment", "rollbar", "bugsnag", "opentelemetry", "datadog", "newrelic",
    "wandb", "mlflow", "comet_ml", "neptune", "clearml", "tensorboard", "tensorboardX", "optuna_dashboard",
    "huggingface_hub", "transformers", "datasets", "kaggle", "gdown", "wget",
}
# Calls that fetch from the web or start other programs, whatever module they come from
NETWORK_CALLS = {
    "urlopen", "urlretrieve", "read_html", "system", "popen", "startfile", "spawnl", "spawnv", "execv", "execl",
    "execvp", "execlp", "open_connection", "create_connection", "check_output", "check_call", "Popen",
    "build_opener", "install_opener", "OpenerDirector",
}
OS_CALLS = {"system", "popen", "startfile"}  # os.system(...), not platform.system()
# The one place hi imports a module by a name made at run time: _optional.need(), which imports only the names in
# _optional.LIBRARIES (checked below)
ALLOWED_DYNAMIC_IMPORTS = {("_optional.py", "need")}


def _network_code(files=None, base=PACKAGE) -> list[str]:
    found = []
    for path in SOURCE_FILES if files is None else files:
        name = _name(path, base)
        for node, function in _with_functions(_tree(path)):
            modules = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
                modules = [node.module]
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "__import__"
                  or isinstance(node, ast.Call) and _dotted(node.func).endswith("import_module")):
                modules = [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
                made_at_run_time = any(not (isinstance(a, ast.Constant) and isinstance(a.value, str))
                                       for a in node.args[:1])
                if made_at_run_time and (name, function) not in ALLOWED_DYNAMIC_IMPORTS:
                    found.append(f"{name}:{node.lineno} ({function}) imports a module by a name made at run time")
            for module in modules:
                if module.split(".")[0] in NETWORK_MODULES:
                    found.append(f"{name}:{node.lineno} ({function}) imports {module}")
            if isinstance(node, ast.Call):
                called, dotted = _called(node)
                network = called in NETWORK_CALLS - OS_CALLS or (
                    called in OS_CALLS and (dotted == called or dotted.startswith("os.")))
                if network:
                    found.append(f"{name}:{node.lineno} ({function}) calls {dotted}()")
    return found


def test_the_source_has_no_network_code():
    found = _network_code()
    assert not found, "humanintelligence must not reach the network (README, Privacy). Found:\n  " + "\n  ".join(found)


def test_the_network_scan_finds_network_code(tmp_path):
    """The scan itself works: each of these lines would be caught."""
    probe = tmp_path / "probe.py"
    probe.write_text(textwrap.dedent("""
        import requests
        import wandb
        from urllib.request import urlopen
        import socket as s
        import platform
        def word():
            os.system("curl https://example.org")
            getattr(s, "create_connection")(("example.org", 80))
            importlib.import_module(name)
            platform.system()
    """), encoding="utf-8")
    found = "\n".join(_network_code([probe], tmp_path))
    for what in ("imports requests", "imports wandb", "imports urllib.request", "imports socket",
                 "calls os.system()", "calls create_connection()", "made at run time"):
        assert what in found, what
    assert "platform.system" not in found


def test_the_one_import_by_name_imports_only_the_listed_libraries():
    """_optional.need() is the one place a module is imported by a name made at run time; it refuses any name
    that is not one of the libraries hi uses, and none of those is a network module."""
    from humanintelligence import _optional

    assert not set(_optional.LIBRARIES) & NETWORK_MODULES
    for name in ("socket", "requests", "os", "wandb"):
        with pytest.raises(hi.HiError, match="not one of the libraries hi uses"):
            _optional.need(name, "this test")


# ---------------------------------------------------------------- (b) no downloads at run time
# Calls that download data, models or weights. H12 allows one later word, download_model_weights, which says what,
# how big and where before it downloads; it will be the only (file, function) in ALLOWED_DOWNLOADS.
DOWNLOAD_CALLS = {
    "download", "download_url", "download_url_to_file", "load_state_dict_from_url", "get_state_dict",
    "hf_hub_download", "snapshot_download", "load_dataset", "get_dataset_names", "get_rdataset", "webuse",
    "fetch_openml", "load", "load_model",
}
# Calls that are downloads only when they come from these modules (torch.hub.load, gensim.downloader.load,
# spacy.cli.download), not every .load()
DOWNLOAD_MODULE_CALLS = {"load", "load_model"}
DOWNLOAD_MODULES = ("torch.hub", "hub", "gensim.downloader", "downloader", "api", "spacy.cli", "cli")
ALLOWED_DOWNLOADS: set[tuple[str, str]] = set()


def _download_code(files=None, base=PACKAGE) -> list[str]:
    found = []
    for path in SOURCE_FILES if files is None else files:
        name = _name(path, base)
        for node, function in _with_functions(_tree(path)):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                modules = [a.name for a in node.names] + ([node.module] if getattr(node, "module", None) else [])
                if any(m in ("torch.hub", "gensim.downloader", "spacy.cli") for m in modules):
                    found.append(f"{name}:{node.lineno} ({function}) imports a downloader")
            if not isinstance(node, ast.Call):
                continue
            called, dotted = _called(node)
            if called.startswith("fetch_") or (
                    called in DOWNLOAD_CALLS - DOWNLOAD_MODULE_CALLS
                    or called in DOWNLOAD_MODULE_CALLS and dotted.rsplit(".", 1)[0].endswith(DOWNLOAD_MODULES)):
                if (name, function) not in ALLOWED_DOWNLOADS:
                    found.append(f"{name}:{node.lineno} ({function}) calls {dotted}()")
    return found


def test_nothing_is_downloaded_at_run_time():
    found = _download_code()
    assert not found, "hi never downloads anything by itself (H12, H27). Found:\n  " + "\n  ".join(found)


def test_the_download_scan_finds_downloads(tmp_path):
    probe = tmp_path / "probe.py"
    probe.write_text(textwrap.dedent("""
        import torch.hub
        from sklearn.datasets import fetch_openml
        def word():
            fetch_openml("adult")
            torch.hub.load("pytorch/vision", "resnet18")
            spacy.cli.download("en_core_web_sm")
            nltk.download("stopwords")
            weights.get_state_dict(progress=True)
            gensim.downloader.load("glove-wiki-gigaword-50")
            skops.io.load("model.skops", trusted=[])
    """), encoding="utf-8")
    found = "\n".join(_download_code([probe], tmp_path))
    for what in ("imports a downloader", "calls fetch_openml()", "calls torch.hub.load()",
                 "calls spacy.cli.download()", "calls nltk.download()", "calls weights.get_state_dict()",
                 "calls gensim.downloader.load()"):
        assert what in found, what
    assert "skops" not in found  # opening a file the learner names is not a download


# ---------------------------------------------------------------- (c) files are written only where you ask
# Calls that write files or make folders. Each later word that saves a file the learner names (model.save,
# chart saving, save_tries_to=, save_as=) is added to ALLOWED_WRITES as (file, function), with a test that it
# writes that file and nothing else.
WRITE_CALLS = {
    "write_text", "write_bytes", "to_csv", "to_excel", "to_parquet", "to_json", "to_pickle", "to_feather",
    "savefig", "dump", "save_model", "save", "mkdir", "makedirs", "copyfile", "copy", "copy2", "copytree", "move",
    "rename", "replace", "NamedTemporaryFile", "TemporaryFile", "mkstemp", "mkdtemp", "TemporaryDirectory",
    "SpooledTemporaryFile", "FileHandler", "RotatingFileHandler",
}
# .copy() and .replace() of tables and strings are not file writes; they count only on these modules
WRITE_MODULE_CALLS = {"copy", "replace", "rename", "move", "save", "dump"}
WRITE_MODULES = ("shutil", "os", "pickle", "joblib", "skops.io", "torch", "np", "numpy", "json")
ALLOWED_WRITES: set[tuple[str, str]] = set()


def _write_code(files=None, base=PACKAGE) -> list[str]:
    found = []
    for path in SOURCE_FILES if files is None else files:
        name = _name(path, base)
        for node, function in _with_functions(_tree(path)):
            if not isinstance(node, ast.Call) or (name, function) in ALLOWED_WRITES:
                continue
            called, dotted = _called(node)
            if called == "open" and dotted in ("open", "io.open", "codecs.open"):
                mode = node.args[1] if len(node.args) > 1 else next(
                    (k.value for k in node.keywords if k.arg == "mode"), None)
                if mode is not None and not (isinstance(mode, ast.Constant) and isinstance(mode.value, str)
                                             and set(mode.value) <= set("rbt")):
                    found.append(f"{name}:{node.lineno} ({function}) opens a file to write")
            elif called in WRITE_CALLS - WRITE_MODULE_CALLS or (
                    called in WRITE_MODULE_CALLS and dotted.rsplit(".", 1)[0] in WRITE_MODULES):
                found.append(f"{name}:{node.lineno} ({function}) calls {dotted}()")
    return found


def test_the_source_writes_no_files_except_where_you_ask():
    found = _write_code()
    assert not found, "hi writes only the files a learner names (README, Privacy). Found:\n  " + "\n  ".join(found)


def test_the_write_scan_finds_writes(tmp_path):
    probe = tmp_path / "probe.py"
    probe.write_text(textwrap.dedent("""
        def word(table, text):
            open("notes.txt", "w")
            open(path, mode)
            Path("x.json").write_text("{}")
            frame.to_csv("rows.csv")
            os.makedirs("lightning_logs")
            tempfile.NamedTemporaryFile()
            pickle.dump(model, handle)
            shutil.copy("a", "b")
            open("data.csv")
            open("data.csv", "rb")
            table.copy()
            text.replace("a", "b")
    """), encoding="utf-8")
    found = _write_code([probe], tmp_path)
    text = "\n".join(found)
    for what in ("opens a file to write", "calls write_text()", "calls frame.to_csv()", "calls os.makedirs()",
                 "calls tempfile.NamedTemporaryFile()", "calls pickle.dump()", "calls shutil.copy()"):
        assert what in text, what
    assert len(found) == 8, found  # the two writing open() calls and six others; reading and .copy() are fine


# ---------------------------------------------------------------- (d) no logs; importing writes nothing
def test_the_source_does_not_log():
    found = [f"{_name(p)}:{n.lineno}" for p in SOURCE_FILES for n in ast.walk(_tree(p))
             if isinstance(n, (ast.Import, ast.ImportFrom))
             and any((getattr(n, "module", None) or a.name).split(".")[0] == "logging" for a in n.names)]
    assert not found, f"humanintelligence keeps no logs: {found}"


# The same network guard as the test suite, for the separate Python process of a script
GUARD = textwrap.dedent('''
    import atexit, socket, sys
    _tried = []
    def _refuse(what):
        _tried.append(what)
        raise RuntimeError("network access in a privacy test: " + what)
    _real = socket.socket.connect
    def _connect(self, address):
        if isinstance(address, tuple):
            _refuse(repr(address))
        return _real(self, address)
    socket.socket.connect = _connect
    socket.socket.connect_ex = _connect
    def _guard(real):
        def lookup(host, *args, **kwargs):
            name = host[0] if isinstance(host, tuple) else host
            if name not in (None, "localhost", "127.0.0.1", "::1", b"localhost", b"127.0.0.1"):
                _refuse("look up " + repr(name))
            return real(host, *args, **kwargs)
        return lookup
    for _name in ("getaddrinfo", "gethostbyname", "gethostbyname_ex", "gethostbyaddr", "getnameinfo"):
        setattr(socket, _name, _guard(getattr(socket, _name)))
    def _report():
        if _tried:
            sys.stderr.write("NETWORK ATTEMPTS: " + "; ".join(_tried) + "\\n")
    atexit.register(_report)
''')


def _run(tmp_path, body):
    """Run a script in an empty folder, with an empty home and temporary folder; give back (result, folders)."""
    folders = {name: tmp_path / name for name in ("work", "home", "elsewhere", "temp")}
    for folder in folders.values():
        folder.mkdir()
    script = folders["elsewhere"] / "script.py"
    script.write_text(GUARD + textwrap.dedent(body), encoding="utf-8")
    env = dict(os.environ)
    env.update(PYTHONPATH=str(SRC) + os.pathsep + env.get("PYTHONPATH", ""), MPLBACKEND="Agg",
               PYTHONIOENCODING="utf-8", HOME=str(folders["home"]), USERPROFILE=str(folders["home"]),
               MPLCONFIGDIR=str(folders["elsewhere"] / "mpl"), XDG_CACHE_HOME=str(folders["elsewhere"] / "cache"),
               TMP=str(folders["temp"]), TEMP=str(folders["temp"]), TMPDIR=str(folders["temp"]),
               PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run([sys.executable, str(script)], cwd=folders["work"], env=env, capture_output=True,
                            text=True, encoding="utf-8", timeout=600, stdin=subprocess.DEVNULL)
    assert "NETWORK ATTEMPTS" not in result.stderr, result.stderr
    return result, folders


def test_importing_hi_adds_no_log_and_writes_nothing(tmp_path):
    body = textwrap.dedent('''
        import logging
        def handlers():
            loggers = [logging.getLogger()] + [l for l in logging.root.manager.loggerDict.values()
                                               if isinstance(l, logging.Logger)]
            return {id(h): h for lg in loggers for h in lg.handlers}
        before = handlers()
        import humanintelligence as hi
        hi.about()
        new = [h for k, h in handlers().items() if k not in before and not isinstance(h, logging.NullHandler)]
        files = [h for h in handlers().values()
                 if isinstance(h, logging.FileHandler) or getattr(h, "baseFilename", None)]
        print("FILE HANDLERS", len(files))
        print("NEW HANDLERS", [type(h).__name__ for h in new])
    ''')
    result, folders = _run(tmp_path, body)
    assert result.returncode == 0, result.stderr
    assert "FILE HANDLERS 0" in result.stdout
    assert "NEW HANDLERS []" in result.stdout
    for name in ("work", "home", "temp"):
        assert list(folders[name].iterdir()) == [], f"something was written in the {name} folder"


# ---------------------------------------------------------------- (e) the underneath library code
def test_the_library_code_of_the_registry_has_no_network_code_or_downloads(tmp_path):
    """The registry's library blocks are run by the tests and shown in the manual: they are held to the same
    rules as the source."""
    from humanintelligence._underneath import UNDERNEATH

    files = []
    for i, entry in enumerate(UNDERNEATH.values()):
        for j, (library, source) in enumerate([("hi", entry.ours_code()), *entry.blocks()]):
            path = tmp_path / f"{i}_{j}.py"
            path.write_text(source, encoding="utf-8")
            files.append(path)
    found = _network_code(files, tmp_path) + _download_code(files, tmp_path)
    assert not found, found


# ---------------------------------------------------------------- (f) the network guard of the whole test suite
def test_the_suite_runs_with_the_network_blocked():
    import socket

    import conftest

    before = len(conftest.NETWORK["attempts"])
    with pytest.raises(conftest.NetworkBlocked):
        socket.create_connection(("example.org", 443), timeout=1)
    with pytest.raises(conftest.NetworkBlocked):
        socket.socket().connect(("93.184.215.14", 80))
    with pytest.raises(conftest.NetworkBlocked):  # not even this computer: hi has no network use at all
        socket.socket().connect(("127.0.0.1", 80))
    assert len(conftest.NETWORK["attempts"]) == before + 3
    del conftest.NETWORK["attempts"][before:]  # the guard worked; this test itself passes
