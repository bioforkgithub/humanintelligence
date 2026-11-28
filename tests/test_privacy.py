"""Privacy: humanintelligence never sends, uploads or logs your data, downloads nothing by itself, and writes files
only where you ask.

hi is used on sensitive data (patients, surveillance, ...). These tests hold it to that, on every change. Most of
them read the source (static checks), so they do not depend on which optional libraries are installed. Names are
followed through imports ("import shutil as sh; sh.copy(...)" counts as shutil.copy):

(a) the source has no network code, no telemetry, tracking or crash-report packages, starts no programs, and runs
    no code made at run time (exec and eval only in the checking code of the underneath registry);
(b) nothing is downloaded at run time (dataset fetchers, model hubs, weight downloads, download=/weights= options,
    tuning storage on a server);
(c) the source writes no file, except in the words that save a file the learner names (none yet);
(d) the source does not log; the ML libraries are imported only when a word needs them (some add log handlers when
    imported); importing hi and loading the base libraries add no log file and write nothing;
(e) the library code of the underneath registry (run by the tests, shown in the manual) has no network code;
(f) the whole test suite runs with the network, new processes and stray writes blocked (tests/conftest.py;
    tests/test_guard.py checks that guard).
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import humanintelligence as hi
from humanintelligence import _optional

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


def _aliases(tree) -> dict[str, str]:
    """Local name -> the full name it was imported as: sh -> shutil, run -> os.system, u -> urllib.request.urlopen."""
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    found[alias.asname] = alias.name
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            for alias in node.names:
                found[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return found


def _dotted(node, aliases=None) -> str:
    """"urllib.request.urlopen" for an attribute chain, its first name followed through imports; "" otherwise."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return ""
    parts.append((aliases or {}).get(node.id, node.id))
    return ".".join(reversed(parts))


def _called(node: ast.Call, aliases=None) -> tuple[str, str]:
    """(last name, dotted name) of what a call calls; getattr(module, "name")(...) counts as a call of name."""
    dotted = _dotted(node.func, aliases)
    called = dotted.rsplit(".", 1)[-1] if dotted else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
    if called == "getattr" and len(node.args) > 1 and isinstance(node.args[1], ast.Constant):
        base = _dotted(node.args[0], aliases)
        called = str(node.args[1].value)
        dotted = f"{base}.{called}" if base else called
    return called, dotted or called


def _imported_modules(node) -> list[str]:
    """The modules an import statement brings in, with "from a import b" also as "a.b"."""
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if isinstance(node, ast.ImportFrom) and not node.level and node.module:
        return [node.module] + [f"{node.module}.{alias.name}" for alias in node.names]
    return []


def _scan(files, base, check) -> list[str]:
    """Run check(node, aliases) over every node of every file; give back "file:line (function) what" lines."""
    found = []
    for path in SOURCE_FILES if files is None else files:
        name = _name(path, base)
        tree = _tree(path)
        aliases = _aliases(tree)
        for node, function in _with_functions(tree):
            for what in check(node, aliases, (name, function)):
                found.append(f"{name}:{node.lineno} ({function}) {what}")
    return found


# ---------------------------------------------------------------- (a) no network code, no telemetry, no programs
# Modules that can talk to the network, start programs or call any C function; telemetry, tracking and crash-report
# packages; experiment trackers and dashboards (they send runs to a server or keep logs)
NETWORK_MODULES = {
    "urllib", "urllib3", "http", "socket", "socketserver", "ssl", "requests", "httpx", "aiohttp", "ftplib",
    "smtplib", "poplib", "imaplib", "nntplib", "telnetlib", "xmlrpc", "webbrowser", "asyncio", "subprocess", "pty",
    "pycurl", "paramiko", "websocket", "websockets", "grpc", "boto3", "botocore", "fsspec", "pooch", "sentry_sdk",
    "posthog", "mixpanel", "analytics", "segment", "rollbar", "bugsnag", "opentelemetry", "datadog", "newrelic",
    "wandb", "mlflow", "comet_ml", "neptune", "clearml", "tensorboard", "tensorboardX", "optuna_dashboard",
    "huggingface_hub", "transformers", "datasets", "kaggle", "gdown", "wget", "ctypes", "cffi",
}
# Parts of allowed libraries that reach the network: skops' Hugging Face hub tools, multiprocessing's connections
NETWORK_SUBMODULES = ("skops.hub_utils", "multiprocessing.connection", "multiprocessing.managers")
# Calls that fetch from the web or start other programs, whatever module they come from
NETWORK_CALLS = {
    "urlopen", "urlretrieve", "read_html", "open_connection", "create_connection", "check_output", "check_call",
    "Popen", "build_opener", "install_opener", "OpenerDirector", "startfile",
}
OS_CALLS = {"system", "popen", "startfile", "fork", "forkpty"}  # os.system(...), not platform.system()
PROCESS_CALL = re.compile(r"^(exec[lv]p?e?|spawn[lv]p?e?|posix_spawnp?)$")
# The one place hi imports a module by a name made at run time: _optional.need(), which imports only the names in
# _optional.LIBRARIES (checked below); the one place hi runs code made at run time: the checking code of the
# underneath registry, which runs the code written in the registry's own entries
ALLOWED_DYNAMIC_IMPORTS = {("_optional.py", "need")}
ALLOWED_EXEC = {("_underneath/check.py", "run_block")}
# Optuna storage on a server; H28 will allow one local file (save_tries_to=), added here with its test
ALLOWED_STORAGE: set[tuple[str, str]] = set()
STORAGE_CALLS = {"RDBStorage", "JournalRedisBackend", "JournalRedisStorage", "GrpcStorageProxy", "RedisStorage"}


def _is_constant_text(node) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def _network_check(node, aliases, place):
    for module in _imported_modules(node):
        if module.split(".")[0] in NETWORK_MODULES or module.startswith(NETWORK_SUBMODULES):
            yield f"imports {module}"
    if not isinstance(node, ast.Call):
        return
    called, dotted = _called(node, aliases)
    if called == "__import__" or called == "import_module":
        if node.args and not _is_constant_text(node.args[0]) and place not in ALLOWED_DYNAMIC_IMPORTS:
            yield "imports a module by a name made at run time"
        for arg in node.args[:1]:
            if _is_constant_text(arg) and (arg.value.split(".")[0] in NETWORK_MODULES
                                           or arg.value.startswith(NETWORK_SUBMODULES)):
                yield f"imports {arg.value}"
    if called in ("exec", "eval") and dotted in (called, f"builtins.{called}") and place not in ALLOWED_EXEC:
        yield f"runs code made at run time ({called}())"
    module = dotted.rsplit(".", 1)[0] if "." in dotted else ""
    if (called in NETWORK_CALLS or module.split(".")[0] in NETWORK_MODULES or module.startswith(NETWORK_SUBMODULES)
            or (called in OS_CALLS or PROCESS_CALL.match(called)) and dotted in (called, f"os.{called}")):
        yield f"calls {dotted}()"
    storage = [k.value for k in node.keywords if k.arg == "storage"]
    if called in STORAGE_CALLS:
        storage += node.args[:1]
    for value in storage:
        if place in ALLOWED_STORAGE or isinstance(value, ast.Constant) and value.value is None:
            continue
        if not _is_constant_text(value) or "://" in value.value:
            yield f"keeps tuning tries in storage that may be a server ({dotted}())"


def _network_code(files=None, base=PACKAGE) -> list[str]:
    return _scan(files, base, _network_check)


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
        import ctypes
        from skops import hub_utils
        from multiprocessing.connection import Client
        from os import system as run_it
        import os as o
        def word(name, url):
            os.system("curl https://example.org")
            run_it("curl https://example.org")
            o.execv("/bin/sh", ["sh"])
            os.posix_spawn("/bin/sh", ["sh"], {})
            o.spawnl(0, "x")
            getattr(s, "create_connection")(("example.org", 80))
            importlib.import_module(name)
            exec("print(1)")
            eval(name)
            optuna.create_study(storage="postgresql://server/db")
            optuna.create_study(storage=url)
            optuna.storages.RDBStorage("mysql://server/db")
            optuna.create_study(storage=None)
            platform.system()
            cursor.execute("select 1")
    """), encoding="utf-8")
    found = "\n".join(_network_code([probe], tmp_path))
    for what in ("imports requests", "imports wandb", "imports urllib.request", "imports socket", "imports ctypes",
                 "imports skops.hub_utils", "imports multiprocessing.connection", "calls os.system()",
                 "calls os.execv()", "calls os.posix_spawn()", "calls os.spawnl()", "calls socket.create_connection()",
                 "made at run time", "runs code made at run time (exec())", "runs code made at run time (eval())",
                 "(optuna.create_study())", "(optuna.storages.RDBStorage())"):
        assert what in found, what
    assert found.count("calls os.system()") == 2  # also under another name
    assert found.count("storage that may be a server") == 3  # a server address, an unknown one, RDBStorage
    assert "platform.system" not in found and "execute" not in found


def test_the_one_import_by_name_imports_only_the_listed_libraries():
    """_optional.need() is the one place a module is imported by a name made at run time; it refuses any name
    that is not one of the libraries hi uses, and none of those is a network module."""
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
    "fetch_openml", "load", "load_model", "push",
}
# Calls that are downloads only when they come from these modules (torch.hub.load, gensim.downloader.load,
# spacy.cli.download), not every .load()
DOWNLOAD_MODULE_CALLS = {"load", "load_model", "push"}
DOWNLOAD_MODULES = ("torch.hub", "hub", "gensim.downloader", "downloader", "api", "spacy.cli", "cli", "hub_utils")
DOWNLOADERS = ("torch.hub", "gensim.downloader", "spacy.cli", "shap.datasets", "skops.hub_utils")
ALLOWED_DOWNLOADS: set[tuple[str, str]] = set()


def _downloads_weights(value) -> bool:
    """weights="DEFAULT", weights=ResNet18_Weights.DEFAULT ...: pretrained weights, fetched on first use.
    weights="distance" (scikit-learn's nearest neighbours) is not."""
    if _is_constant_text(value):
        return value.value.isupper() or value.value.upper().startswith(("IMAGENET", "DEFAULT"))
    text = ast.unparse(value)
    return "Weights" in text or "DEFAULT" in text


def _download_check(node, aliases, place):
    if place in ALLOWED_DOWNLOADS:
        return
    if any(m.startswith(DOWNLOADERS) for m in _imported_modules(node)):
        yield "imports a downloader"
    if not isinstance(node, ast.Call):
        return
    called, dotted = _called(node, aliases)
    module = dotted.rsplit(".", 1)[0] if "." in dotted else ""
    if (called.startswith("fetch_") or module.startswith("shap.datasets")
            or called in DOWNLOAD_CALLS - DOWNLOAD_MODULE_CALLS
            or called in DOWNLOAD_MODULE_CALLS and module.endswith(DOWNLOAD_MODULES)):
        yield f"calls {dotted}()"
    for keyword in node.keywords:
        if keyword.arg == "download" and not (isinstance(keyword.value, ast.Constant)
                                              and keyword.value.value in (False, None)):
            yield f"asks {dotted}() to download (download=)"
        if keyword.arg == "weights" and _downloads_weights(keyword.value):
            yield f"asks {dotted}() for pretrained weights (weights=)"


def _download_code(files=None, base=PACKAGE) -> list[str]:
    return _scan(files, base, _download_check)


def test_nothing_is_downloaded_at_run_time():
    found = _download_code()
    assert not found, "hi never downloads anything by itself (H12, H27). Found:\n  " + "\n  ".join(found)


def test_the_download_scan_finds_downloads(tmp_path):
    probe = tmp_path / "probe.py"
    probe.write_text(textwrap.dedent("""
        import torch.hub
        from shap import datasets
        from sklearn.datasets import fetch_openml as get_it
        import shap
        def word():
            get_it("adult")
            torch.hub.load("pytorch/vision", "resnet18")
            spacy.cli.download("en_core_web_sm")
            nltk.download("stopwords")
            weights.get_state_dict(progress=True)
            gensim.downloader.load("glove-wiki-gigaword-50")
            shap.datasets.adult()
            skops.hub_utils.push(repo_id="me/model", source="folder")
            torchvision.datasets.MNIST("data", download=True)
            torchvision.models.resnet18(weights="DEFAULT")
            torchvision.models.resnet18(weights=ResNet18_Weights.DEFAULT)
            skops.io.load("model.skops", trusted=[])
            KNeighborsClassifier(weights="distance")
            torchvision.datasets.MNIST("data", download=False)
    """), encoding="utf-8")
    found = "\n".join(_download_code([probe], tmp_path))
    for what in ("imports a downloader", "calls sklearn.datasets.fetch_openml()", "calls torch.hub.load()",
                 "calls spacy.cli.download()", "calls nltk.download()", "calls weights.get_state_dict()",
                 "calls gensim.downloader.load()", "calls shap.datasets.adult()", "calls skops.hub_utils.push()",
                 "to download (download=)", "for pretrained weights (weights=)"):
        assert what in found, what
    assert found.count("(weights=)") == 2 and found.count("(download=)") == 1
    assert "skops.io" not in found and "KNeighbors" not in found  # opening your own file; a plain setting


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
MODE = re.compile(r"^[rwxabtU+]{1,4}$")
ALLOWED_WRITES: set[tuple[str, str]] = set()


def _write_check(node, aliases, place):
    if not isinstance(node, ast.Call) or place in ALLOWED_WRITES:
        return
    called, dotted = _called(node, aliases)
    if called == "open":  # open(), io.open(), gzip.open(), Path(...).open(), zipfile's .open() ...
        bare = dotted in ("open", "io.open", "codecs.open", "builtins.open")
        modes = [k.value for k in node.keywords if k.arg == "mode"]
        modes += [a for a in node.args[:2] if _is_constant_text(a) and MODE.match(a.value)]
        if bare and len(node.args) > 1 and not _is_constant_text(node.args[1]):
            modes.append(node.args[1])
        for mode in modes:
            if not _is_constant_text(mode) or set(mode.value) & set("wax+"):
                yield "opens a file to write"
                break
    elif called in WRITE_CALLS - WRITE_MODULE_CALLS or (
            called in WRITE_MODULE_CALLS and dotted.rsplit(".", 1)[0] in WRITE_MODULES):
        yield f"calls {dotted}()"


def _write_code(files=None, base=PACKAGE) -> list[str]:
    return _scan(files, base, _write_check)


def test_the_source_writes_no_files_except_where_you_ask():
    found = _write_code()
    assert not found, "hi writes only the files a learner names (README, Privacy). Found:\n  " + "\n  ".join(found)


def test_the_write_scan_finds_writes(tmp_path):
    probe = tmp_path / "probe.py"
    probe.write_text(textwrap.dedent("""
        import shutil as sh
        from pickle import dump as keep
        def word(table, text, path, mode):
            open("notes.txt", "w")
            open(path, mode)
            Path("x.json").write_text("{}")
            frame.to_csv("rows.csv")
            os.makedirs("lightning_logs")
            tempfile.NamedTemporaryFile()
            pickle.dump(model, handle)
            shutil.copy("a", "b")
            sh.copy("a", "b")
            keep(model, handle)
            Path(path).open("a")
            gzip.open(path, "wb")
            zipfile.ZipFile(path).open("inside.txt", mode="w")
            Path(path).open(mode=mode)
            open("data.csv")
            open("data.csv", "rb")
            Path(path).open()
            Path(path).open("r")
            table.copy()
            text.replace("a", "b")
    """), encoding="utf-8")
    found = _write_code([probe], tmp_path)
    text = "\n".join(found)
    for what in ("opens a file to write", "calls write_text()", "calls frame.to_csv()", "calls os.makedirs()",
                 "calls tempfile.NamedTemporaryFile()", "calls pickle.dump()", "calls shutil.copy()"):
        assert what in text, what
    assert text.count("calls shutil.copy()") == 2 and text.count("calls pickle.dump()") == 2  # under other names
    assert text.count("opens a file to write") == 6, found  # two open(), Path.open("a"), gzip, zipfile, mode=mode
    assert len(found) == 14, found  # reading, .copy() of a table and str.replace() are fine


# ---------------------------------------------------------------- (d) no logs; libraries loaded only when needed
def test_the_source_does_not_log():
    found = [f"{_name(p)}:{n.lineno}" for p in SOURCE_FILES for n in ast.walk(_tree(p))
             if isinstance(n, (ast.Import, ast.ImportFrom))
             and any((getattr(n, "module", None) or a.name).split(".")[0] == "logging" for a in n.names)]
    assert not found, f"humanintelligence keeps no logs: {found}"


# Libraries that add log handlers when imported: only through _optional.need(), never by an import statement
LOGGING_LIBRARIES = {"optuna", "lightning", "pytorch_lightning", "lightning_fabric"}


def test_the_ml_libraries_are_imported_only_when_a_word_needs_them():
    """No ML library is imported when hi is imported (no import at the top of a module), and optuna and lightning,
    which add log handlers when imported, are loaded only through _optional.need()."""
    libraries = set(_optional.LIBRARIES)
    found = []
    for path in SOURCE_FILES:
        for node, function in _with_functions(_tree(path)):
            for module in _imported_modules(node):
                top = module.split(".")[0]
                if top in libraries and function == "<module>":
                    found.append(f"{_name(path)}:{node.lineno} imports {module} when hi is imported")
                if top in LOGGING_LIBRARIES:
                    found.append(f"{_name(path)}:{node.lineno} imports {module} without _optional.need()")
    assert not found, found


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

# Every place a program may keep files without being asked: each is an empty folder the test checks afterwards
CHECKED_FOLDERS = ("work", "home", "temp", "appdata", "localappdata", "config", "data", "cache")


def _run(tmp_path, body):
    """Run a script in an empty folder, with every home, settings, cache and temporary folder pointed at an empty
    folder of its own; give back (result, folders)."""
    folders = {name: tmp_path / name for name in (*CHECKED_FOLDERS, "elsewhere")}
    for folder in folders.values():
        folder.mkdir()
    script = folders["elsewhere"] / "script.py"
    script.write_text(GUARD + textwrap.dedent(body), encoding="utf-8")
    env = dict(os.environ)
    env.update(PYTHONPATH=str(SRC) + os.pathsep + env.get("PYTHONPATH", ""), MPLBACKEND="Agg",
               PYTHONIOENCODING="utf-8", HOME=str(folders["home"]), USERPROFILE=str(folders["home"]),
               APPDATA=str(folders["appdata"]), LOCALAPPDATA=str(folders["localappdata"]),
               XDG_CONFIG_HOME=str(folders["config"]), XDG_DATA_HOME=str(folders["data"]),
               XDG_CACHE_HOME=str(folders["cache"]), MPLCONFIGDIR=str(folders["config"] / "matplotlib"),
               TMP=str(folders["temp"]), TEMP=str(folders["temp"]), TMPDIR=str(folders["temp"]),
               PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run([sys.executable, str(script)], cwd=folders["work"], env=env, capture_output=True,
                            text=True, encoding="utf-8", timeout=600, stdin=subprocess.DEVNULL)
    if "NETWORK ATTEMPTS" in result.stderr:
        raise AssertionError(result.stderr)
    return result, folders


def _nothing_written(folders) -> None:
    for name in CHECKED_FOLDERS:
        assert list(folders[name].iterdir()) == [], f"something was written in the {name} folder"
    assert [p.name for p in folders["elsewhere"].iterdir()] == ["script.py"]


@pytest.mark.starts_subprocess
def test_importing_hi_and_its_libraries_adds_no_log_file_and_writes_nothing(tmp_path):
    """Importing hi adds no log handler. Loading the installed libraries through need() may add a library's own
    handler that prints to the screen (optuna does), but never one that writes a file."""
    installed = [name for name in ("sklearn", "imblearn", "skops", "optuna", "xgboost", "lightgbm", "lightning",
                                   "umap") if _optional.has(name)]
    body = textwrap.dedent(f'''
        import logging
        def handlers():
            loggers = [logging.getLogger()] + [l for l in logging.root.manager.loggerDict.values()
                                               if isinstance(l, logging.Logger)]
            return {{id(h): h for lg in loggers for h in lg.handlers}}
        before = handlers()
        import humanintelligence as hi
        hi.about()
        print("AFTER HI", [type(h).__name__ for k, h in handlers().items() if k not in before
                           and not isinstance(h, logging.NullHandler)])
        from humanintelligence._optional import need
        for name in {installed!r}:
            need(name, "this test")
        new = [h for k, h in handlers().items() if k not in before and not isinstance(h, logging.NullHandler)]
        files = [h for h in handlers().values()
                 if isinstance(h, logging.FileHandler) or getattr(h, "baseFilename", None)]
        print("FILE HANDLERS", len(files))
        print("OTHER THAN SCREEN", [type(h).__name__ for h in new if type(h) is not logging.StreamHandler])
    ''')
    result, folders = _run(tmp_path, body)
    assert result.returncode == 0, result.stderr
    assert "AFTER HI []" in result.stdout
    assert "FILE HANDLERS 0" in result.stdout
    assert "OTHER THAN SCREEN []" in result.stdout
    _nothing_written(folders)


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
