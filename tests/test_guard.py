"""The test guard of tests/conftest.py works: network, processes and writes are refused and recorded."""

from __future__ import annotations

import asyncio
import os
import shutil
import socket
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import conftest

HERE = Path(__file__).resolve().parent


@pytest.fixture
def expect_refusals():
    """Lets a test make refused attempts on purpose; checks that each was recorded, then clears them."""
    before = len(conftest.NETWORK["attempts"]), len(conftest.RUNTIME["attempts"])
    counts = {}
    yield counts
    network = conftest.NETWORK["attempts"][before[0]:]
    runtime = conftest.RUNTIME["attempts"][before[1]:]
    assert len(network) == counts.get("network", 0), network
    assert len(runtime) == counts.get("runtime", 0), runtime
    del conftest.NETWORK["attempts"][before[0]:], conftest.RUNTIME["attempts"][before[1]:]


def test_the_suite_runs_with_the_network_blocked(expect_refusals):
    with pytest.raises(conftest.NetworkBlocked):
        socket.create_connection(("example.org", 443), timeout=1)
    with pytest.raises(conftest.NetworkBlocked):
        socket.socket().connect(("93.184.215.14", 80))
    with pytest.raises(conftest.NetworkBlocked):  # not even this computer: hi has no network use at all
        socket.socket().connect(("127.0.0.1", 80))
    expect_refusals["network"] = 3


def test_the_audit_hook_catches_calls_past_the_replaced_functions(expect_refusals):
    with socket.socket() as sock, pytest.raises(conftest.NetworkBlocked):
        conftest._real_connect(sock, ("93.184.215.14", 80))
    with pytest.raises(conftest.NetworkBlocked):
        socket._socket.getaddrinfo("example.org", 80)
    with socket.socket() as sock, pytest.raises(conftest.NetworkBlocked):
        sock.bind(("0.0.0.0", 0))
    expect_refusals["network"] = 3


def test_a_web_request_is_refused(expect_refusals):
    import urllib.request

    with pytest.raises(conftest.NetworkBlocked):
        urllib.request.urlopen("http://example.org/patients.csv", timeout=1)
    expect_refusals["network"] = 1


def test_no_proxy_exceptions_are_left():
    assert "no_proxy" not in os.environ and "NO_PROXY" not in os.environ
    assert os.environ["https_proxy"] == conftest.DEAD_PROXY


def test_socketpair_and_asyncio_still_work():
    """On Windows socketpair() connects two sockets on 127.0.0.1; asyncio's event loop needs it."""
    before = conftest.NETWORK["socketpairs"]
    left, right = socket.socketpair()
    with left, right:
        left.sendall(b"x")
        assert right.recv(1) == b"x"
    assert asyncio.run(asyncio.sleep(0, result="done")) == "done"
    assert conftest.NETWORK["socketpairs"] > before  # counted, not hidden


def test_a_process_is_refused_in_an_unmarked_test(expect_refusals):
    with pytest.raises(conftest.RuntimeBlocked):
        subprocess.run([sys.executable, "-c", "pass"], check=False)
    with pytest.raises(conftest.RuntimeBlocked):
        os.system("echo hi")
    expect_refusals["runtime"] = 2


@pytest.mark.starts_subprocess
def test_a_marked_test_may_start_a_process():
    assert subprocess.run([sys.executable, "-c", "pass"], check=False).returncode == 0


def test_a_write_outside_the_temporary_folder_is_refused(expect_refusals):
    target = HERE / "never_written_by_a_test.txt"
    with pytest.raises(conftest.RuntimeBlocked):
        open(target, "w")
    with pytest.raises(conftest.RuntimeBlocked):
        target.write_text("x")
    with pytest.raises(conftest.RuntimeBlocked):
        os.open(target, os.O_WRONLY | os.O_CREAT)
    assert not target.exists()
    expect_refusals["runtime"] = 3


def test_writes_inside_the_temporary_folder_and_reads_are_allowed(tmp_path):
    (tmp_path / "ok.txt").write_text("fine", encoding="utf-8")
    assert (tmp_path / "ok.txt").read_text(encoding="utf-8") == "fine"
    assert Path(__file__).read_text(encoding="utf-8")


@pytest.mark.starts_subprocess
def test_network_use_outside_any_test_fails_the_whole_run(tmp_path):
    """An attempt while collecting (here, when a test file is imported) is caught at the end of the run."""
    shutil.copy(HERE / "conftest.py", tmp_path / "conftest.py")
    (tmp_path / "test_probe.py").write_text(textwrap.dedent("""
        import socket
        try:
            socket.create_connection(("example.org", 80), timeout=1)
        except Exception:
            pass

        def test_nothing():
            pass
    """), encoding="utf-8")
    result = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(tmp_path)],
                            capture_output=True, text=True, timeout=300, cwd=tmp_path)
    assert "1 passed" in result.stdout
    assert result.returncode != 0
    assert "Network access or writes outside a test" in result.stdout


CMD = r"C:\Windows\system32\cmd.exe"


@pytest.mark.parametrize("executable, args", [
    (None, ["fc-list", "--format=%{file}\n"]),
    ("/usr/bin/fc-list", ["fc-list", "--format=%{file}\n"]),
    (CMD, CMD + ' /c "ver"'),
    (CMD, CMD + ' /c "cmd /c ver"'),
])
def test_the_two_known_helper_programs_are_allowed_and_recorded(executable, args):
    before = len(conftest.RUNTIME["helpers"])
    conftest._audit("subprocess.Popen", (executable, args, None, None))
    assert conftest.RUNTIME["helpers"][before:] == [repr(args)]


@pytest.mark.parametrize("executable, args", [
    (None, ["fc-list", "--format=%{file}\n", "--extra"]),
    (None, ["fc-list", "/etc/passwd"]),
    (None, ["sh", "-c", "fc-list"]),
    (None, [sys.executable, "-c", "pass"]),
    (CMD, CMD + ' /c "dir"'),
    (CMD, CMD + ' /c "ver & del notes.txt"'),
    (r"C:\tools\other.exe", r'C:\tools\other.exe /c "ver"'),
    (None, "fc-list"),
])
def test_any_other_process_is_still_refused(executable, args, expect_refusals):
    with pytest.raises(conftest.RuntimeBlocked):
        conftest._audit("subprocess.Popen", (executable, args, None, None))
    expect_refusals["runtime"] = 1


def test_the_windows_version_helper_runs_under_the_guard():
    """What failed on Windows with Python 3.11: platform asks cmd.exe /c "ver" (elsewhere it returns at once)."""
    import platform

    assert len(platform._syscmd_ver()) == 3
