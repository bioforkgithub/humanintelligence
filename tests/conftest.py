"""Test set-up: no test may reach the network.

humanintelligence promises that it never sends anything anywhere (README, "Privacy"; tests/test_privacy.py). This
guard is switched on before hi is imported and stays on for the whole run: every outgoing connection and every name
lookup is refused and recorded, and a test that tried one fails, even if the code under test caught the error.
hi has no network use at all, so no test may connect anywhere, not even to this computer. The guard sees Python's
own sockets; library code outside Python is held back by a proxy that leads nowhere (port 9 on this computer).
"""

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import socket  # noqa: E402

DEAD_PROXY = "http://127.0.0.1:9"
for _name in ("http_proxy", "https_proxy", "ftp_proxy", "all_proxy"):
    os.environ[_name] = os.environ[_name.upper()] = DEAD_PROXY

NETWORK = {"attempts": []}
_LOOPBACK = {"127.0.0.1", "::1", "localhost", None}


class NetworkBlocked(RuntimeError):
    """Not an OSError, so that "except OSError" in the code under test cannot hide it (it is recorded anyway)."""


def _check(what, address):
    if not (isinstance(address, tuple) and address):
        return  # a local (Unix) socket: not the network
    NETWORK["attempts"].append(f"{what} {address!r}")
    raise NetworkBlocked(f"the tests do not allow network access: {what} {address!r}")


_real_connect, _real_connect_ex, _real_sendto = socket.socket.connect, socket.socket.connect_ex, socket.socket.sendto
_real_sendmsg = socket.socket.sendmsg if hasattr(socket.socket, "sendmsg") else None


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


def _guard_lookup(real):
    def lookup(host, *args, **kwargs):
        name = host[0] if isinstance(host, tuple) else host  # getnameinfo((address, port), flags)
        name = name.decode() if isinstance(name, bytes) else name
        if (str(name).lower() if name is not None else None) not in _LOOPBACK:
            NETWORK["attempts"].append(f"look up {name!r}")
            raise NetworkBlocked(f"the tests do not allow network access: look up {name!r}")
        return real(host, *args, **kwargs)
    return lookup


socket.socket.connect, socket.socket.connect_ex, socket.socket.sendto = (
    _guarded_connect, _guarded_connect_ex, _guarded_sendto)
if _real_sendmsg is not None:
    socket.socket.sendmsg = _guarded_sendmsg
# a name lookup is itself a way to send something out (a lookup of "<value>.example.org")
for _lookup in ("getaddrinfo", "gethostbyname", "gethostbyname_ex", "gethostbyaddr", "getnameinfo"):
    setattr(socket, _lookup, _guard_lookup(getattr(socket, _lookup)))

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def no_network():
    """Every test runs without network access. A test that tried to connect fails here, even if the code it ran
    caught the error."""
    before = len(NETWORK["attempts"])
    yield
    tried = NETWORK["attempts"][before:]
    if tried:
        pytest.fail("This test tried to reach the network, which humanintelligence never does:\n  "
                    + "\n  ".join(tried), pytrace=False)
