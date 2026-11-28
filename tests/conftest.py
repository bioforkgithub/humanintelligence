"""Test set-up: no test may reach the network, start a program or write a file outside its temporary folder.

humanintelligence promises that it never sends anything anywhere and writes only the files a learner names
(README, "Privacy"; tests/test_privacy.py). This guard is switched on before hi is imported and stays on for the
whole run. What it sees, and what it does not:

- Python's socket module: connect, connect_ex, sendto, sendmsg and name lookups are replaced by guarded versions.
- Python's audit events (sys.addaudithook), which also catch code that calls the C functions directly: socket
  connect, sendto, getaddrinfo, a bind to anything but this computer, urllib requests; and, while a test runs,
  files opened for writing outside the test's temporary folders, and new processes (subprocess, os.system,
  os.exec*, os.spawn*, os.posix_spawn). Tests marked starts_subprocess may start processes; the processes they
  start are guarded by tests/test_privacy.py on their own. Before any test, the libraries the tests use are
  loaded once (font cache, Windows version), and only two helper commands libraries start by themselves are
  allowed, by their exact command, and recorded: fc-list --format=... and cmd.exe /c "ver".
- Proxy variables point every library that honours them at a dead address (port 9 on this computer), with no
  exceptions (no_proxy is cleared).
- Not seen: network code written in C, C++ or Rust that does not go through Python's socket module and raises no
  audit event. The static scans of tests/test_privacy.py read hi's own source for that.

Every refused attempt is recorded. A test that made one fails, even if the code it ran caught the error; an
attempt outside a test (while collecting, in a plugin or at the end) fails the whole run.

Only loopback sockets made by socket.socketpair() are allowed: on Windows it connects two sockets on 127.0.0.1,
and asyncio needs it for its event loop. They are counted, not hidden.
"""

import ntpath
import os
import sys
import threading

os.environ.setdefault("MPLBACKEND", "Agg")

DEAD_PROXY = "http://127.0.0.1:9"
for _name in ("http_proxy", "https_proxy", "ftp_proxy", "all_proxy"):
    os.environ[_name] = os.environ[_name.upper()] = DEAD_PROXY
for _name in ("no_proxy", "NO_PROXY"):
    os.environ.pop(_name, None)

import socket  # noqa: E402

NETWORK = {"attempts": [], "socketpairs": 0}
RUNTIME = {"active": False, "subprocess allowed": False, "write roots": [], "attempts": [], "helpers": []}
_LOOPBACK = {"127.0.0.1", "::1", "localhost"}
_LOCAL = threading.local()


class NetworkBlocked(RuntimeError):
    """Not an OSError, so that "except OSError" in the code under test cannot hide it (it is recorded anyway)."""


class RuntimeBlocked(RuntimeError):
    """A file write outside the temporary folders, or a new process, during a test."""


def _is_loopback(host) -> bool:
    host = host.decode() if isinstance(host, bytes) else host
    return str(host).lower() in _LOOPBACK


def _in_socketpair() -> bool:
    return getattr(_LOCAL, "socketpair", False)


def _check(what, address):
    if not (isinstance(address, tuple) and address):
        return  # a local (Unix) socket: not the network
    if _in_socketpair() and _is_loopback(address[0]):
        return
    NETWORK["attempts"].append(f"{what} {address!r}")
    raise NetworkBlocked(f"the tests do not allow network access: {what} {address!r}")


_real_connect, _real_connect_ex, _real_sendto = socket.socket.connect, socket.socket.connect_ex, socket.socket.sendto
_real_sendmsg = socket.socket.sendmsg if hasattr(socket.socket, "sendmsg") else None
_real_socketpair = socket.socketpair


def _guarded_connect(self, address):
    _check("connect to", address)
    return _real_connect(self, address)


def _guarded_connect_ex(self, address):
    _check("connect to", address)
    return _real_connect_ex(self, address)


def _guarded_sendto(self, data, *rest):
    _check("send to", rest[-1] if rest else None)
    return _real_sendto(self, data, *rest)


def _guarded_sendmsg(self, buffers, *rest):
    _check("send to", rest[-1] if len(rest) >= 3 else None)
    return _real_sendmsg(self, buffers, *rest)


def _guarded_socketpair(*args, **kwargs):
    _LOCAL.socketpair = True
    try:
        pair = _real_socketpair(*args, **kwargs)
    finally:
        _LOCAL.socketpair = False
    NETWORK["socketpairs"] += 1
    return pair


def _guard_lookup(real):
    def lookup(host, *args, **kwargs):
        name = host[0] if isinstance(host, tuple) else host  # getnameinfo((address, port), flags)
        if name is not None and not _is_loopback(name):
            NETWORK["attempts"].append(f"look up {name!r}")
            raise NetworkBlocked(f"the tests do not allow network access: look up {name!r}")
        return real(host, *args, **kwargs)
    return lookup


socket.socket.connect, socket.socket.connect_ex, socket.socket.sendto = (
    _guarded_connect, _guarded_connect_ex, _guarded_sendto)
if _real_sendmsg is not None:
    socket.socket.sendmsg = _guarded_sendmsg
socket.socketpair = _guarded_socketpair
# a name lookup is itself a way to send something out (a lookup of "<value>.example.org")
for _lookup in ("getaddrinfo", "gethostbyname", "gethostbyname_ex", "gethostbyaddr", "getnameinfo"):
    setattr(socket, _lookup, _guard_lookup(getattr(socket, _lookup)))


# ---------------------------------------------------------------- audit events
_PROCESS_EVENTS = {"subprocess.Popen", "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.startfile"}
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | getattr(os, "O_TRUNC", 0)


def _writes(mode, flags) -> bool:
    if isinstance(mode, str):
        return bool(set(mode) & set("wax+"))
    return isinstance(flags, int) and bool(flags & _WRITE_FLAGS)


def _write_allowed(path) -> bool:
    if isinstance(path, int):
        return True  # an open file descriptor, not a new file
    path = os.path.abspath(os.fsdecode(path))
    if path == os.path.abspath(os.devnull) or "__pycache__" in path.split(os.sep):
        return True
    for root in RUNTIME["write roots"]:
        try:
            if os.path.commonpath([path, root]) == root:
                return True
        except ValueError:  # another drive
            continue
    return False


def _refuse_runtime(what):
    RUNTIME["attempts"].append(what)
    raise RuntimeBlocked(f"not allowed in a test: {what}")


# Two helper programs that libraries start by themselves on first use, allowed by their exact command only (and
# recorded in RUNTIME["helpers"]): matplotlib lists the fonts with fc-list when it builds its font cache (Linux,
# macOS), and Python's platform module asks Windows for its version with cmd.exe /c "ver" (Python 3.11). The
# session warm-up below normally runs both before any test; this list covers a cache that is built later.
_WINDOWS_VER = {'/c "ver"', '/c "command /c ver"', '/c "cmd /c ver"'}


def _program_name(path: str) -> str:
    """The program's file name, on every platform: ntpath splits on both / and backslash, so the same exact commands
    are recognised (and the same near misses refused) on Linux, macOS and Windows."""
    return ntpath.basename(path)


def _known_helper(executable, args) -> bool:
    if isinstance(args, (list, tuple)) and args:
        program = _program_name(os.fsdecode(executable or args[0]))
        return (program in ("fc-list", "fc-list.exe") and len(args) <= 2
                and all(str(a).startswith("--format=") for a in args[1:]))
    if isinstance(args, str) and executable and _program_name(os.fsdecode(executable)).lower() == "cmd.exe":
        command = args[len(executable):].strip() if args.lower().startswith(os.fsdecode(executable).lower()) else ""
        return command in _WINDOWS_VER
    return False


def _audit(event, args):
    if event in ("socket.connect", "socket.sendto"):
        _check("connect to" if event == "socket.connect" else "send to", args[1])
    elif event == "socket.getaddrinfo":
        if args[0] is not None and not _is_loopback(args[0]):
            NETWORK["attempts"].append(f"look up {args[0]!r}")
            raise NetworkBlocked(f"the tests do not allow network access: look up {args[0]!r}")
    elif event == "socket.bind":
        address = args[1]
        if isinstance(address, tuple) and address and not _is_loopback(address[0]):
            NETWORK["attempts"].append(f"bind to {address!r}")
            raise NetworkBlocked(f"the tests do not allow network access: bind to {address!r}")
    elif event == "urllib.Request":
        NETWORK["attempts"].append(f"web request {args[0]!r}")
        raise NetworkBlocked(f"the tests do not allow network access: web request {args[0]!r}")
    elif RUNTIME["active"]:
        if event == "open" and _writes(args[1], args[2]) and not _write_allowed(args[0]):
            _refuse_runtime(f"write {args[0]!r}")
        elif event in _PROCESS_EVENTS and not RUNTIME["subprocess allowed"]:
            if event == "subprocess.Popen" and _known_helper(args[0], args[1]):
                RUNTIME["helpers"].append(repr(args[1]))
                return
            _refuse_runtime(f"{event} {args[0]!r}")


sys.addaudithook(_audit)

import pytest  # noqa: E402


def pytest_configure(config):
    config.addinivalue_line("markers", "starts_subprocess: the test starts a Python process (allowed by the guard)")


@pytest.fixture(scope="session", autouse=True)
def write_roots(tmp_path_factory):
    """The folders tests may write in: pytest's temporary folders (tmp_path is inside them). Libraries that keep
    a cache (matplotlib) keep it there too."""
    base = str(tmp_path_factory.getbasetemp().resolve())
    RUNTIME["write roots"][:] = [base, os.path.abspath(base)]
    os.environ["MPLCONFIGDIR"] = os.path.join(base, "matplotlib")
    _warm_up()
    yield


def _warm_up():
    """Before the guard is armed (no test is running yet): load the libraries the tests use, so that the helper
    programs they start once, on first use, run now. matplotlib builds its font cache in the session's temporary
    folder (fc-list on Linux and macOS); platform asks Windows for its version once and keeps the answer."""
    import importlib
    import platform

    platform.uname()
    platform.platform()
    for name in ("numpy", "pandas", "matplotlib", "matplotlib.font_manager", "joblib", "threadpoolctl", "sklearn",
                 "simplydata"):
        try:
            importlib.import_module(name)
        except ImportError:
            continue


@pytest.fixture(autouse=True)
def no_network(request):
    """Every test runs without network access, new processes or writes outside the temporary folders. A test that
    tried one fails here, even if the code it ran caught the error."""
    before, before_runtime = len(NETWORK["attempts"]), len(RUNTIME["attempts"])
    RUNTIME["subprocess allowed"] = request.node.get_closest_marker("starts_subprocess") is not None
    RUNTIME["active"] = True
    try:
        yield
    finally:
        RUNTIME["active"] = False
        RUNTIME["subprocess allowed"] = False
    tried = NETWORK["attempts"][before:]
    done = RUNTIME["attempts"][before_runtime:]
    del NETWORK["attempts"][before:], RUNTIME["attempts"][before_runtime:]  # reported here, not again at the end
    if tried:
        pytest.fail("This test tried to reach the network, which humanintelligence never does:\n  "
                    + "\n  ".join(tried), pytrace=False)
    if done:
        pytest.fail("This test wrote outside its temporary folder or started a process:\n  " + "\n  ".join(done),
                    pytrace=False)


def pytest_sessionfinish(session, exitstatus):
    """Attempts outside any test (while collecting, in a plugin) fail the whole run."""
    left = NETWORK["attempts"] + RUNTIME["attempts"]
    if left:
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        text = "Network access or writes outside a test, which humanintelligence never does:\n  " + "\n  ".join(left)
        if reporter is not None:
            reporter.write_line(text, red=True)
        else:
            sys.stderr.write(text + "\n")
        session.exitstatus = 1
