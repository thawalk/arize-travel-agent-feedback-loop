import os
import socket

import dotenv
import pytest

# agent/config.py calls load_dotenv() at import, which walks up from agent/ and
# would read any .env it finds. Tests must stay offline and never read secrets,
# so disable it before anything imports agent.
dotenv.load_dotenv = lambda *args, **kwargs: False
os.environ.pop("ANTHROPIC_MODEL", None)

# Dependency-fetch guard, not an OS egress sandbox: any Python-level INET connect fails,
# so a library that quietly fetches data (tldextract did) fails loudly here. Only tests
# marked `mailpit` may reach loopback. DNS lookups happen before connect and are not blocked.
_real_connect = socket.socket.connect
_real_connect_ex = socket.socket.connect_ex
_allow_loopback = False


def _check(sock, address):
    if sock.family not in (socket.AF_INET, socket.AF_INET6):
        return
    if not (_allow_loopback and address[0] in ("127.0.0.1", "::1")):
        raise OSError("network blocked in tests")


def _guarded_connect(sock, address):
    _check(sock, address)
    return _real_connect(sock, address)


def _guarded_connect_ex(sock, address):
    _check(sock, address)
    return _real_connect_ex(sock, address)


socket.socket.connect = _guarded_connect
socket.socket.connect_ex = _guarded_connect_ex


@pytest.fixture(autouse=True)
def _loopback_for_mailpit(request):
    global _allow_loopback
    _allow_loopback = request.node.get_closest_marker("mailpit") is not None
    yield
    _allow_loopback = False


@pytest.fixture(autouse=True)
def _restore_agent_loop(monkeypatch):
    import agent.loop

    # tracing.instrument() wraps these in place for the process lifetime, undo it per test.
    monkeypatch.setattr(agent.loop, "client", agent.loop.client)
    monkeypatch.setattr(agent.loop, "execute_tool", agent.loop.execute_tool)
