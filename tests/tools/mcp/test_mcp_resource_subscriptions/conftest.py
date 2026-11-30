"""Fixtures for the resource subscription tests."""

from types import SimpleNamespace

import pytest

from tests.tools.mcp.test_mcp_resource_subscriptions.support import (
    URI,
    FakeListen,
    set_resource,
)
from tools.mcp import resource_subscriptions as subs


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("platforms:\n  webhook:\n    enabled: true\n")
    return tmp_path


@pytest.fixture
def store(home, tmp_path, monkeypatch):
    log = tmp_path / "mock.log"
    monkeypatch.setenv("MOCK_MCP_STORE", str(tmp_path / "store.json"))
    monkeypatch.setenv("MOCK_MCP_LOG", str(log))
    monkeypatch.setattr(subs, "_ROUTE_POLL_S", 0.2)
    set_resource(URI, "v1")
    return SimpleNamespace(log=log)


@pytest.fixture
def posted(monkeypatch):
    """Captures forwarded updates instead of POSTing them."""
    sent: list[tuple[str, dict]] = []

    async def capture(route_name, route, payload, on_handed=None):
        sent.append((route_name, payload))
        return True
    monkeypatch.setattr(subs, "_post_update", capture)
    return sent


@pytest.fixture
def no_listen(monkeypatch):
    """_reconcile on a 2026 session without opening a real listen stream."""
    async def reconcile_listen(server, state, desired):
        state.subscribed = set(desired)
    monkeypatch.setattr(subs, "_reconcile_listen", reconcile_listen)


@pytest.fixture
def fake_listen(monkeypatch):
    def install(*outcomes):
        import mcp.client.subscriptions
        fake = FakeListen(*outcomes)
        monkeypatch.setattr(mcp.client.subscriptions, "listen", fake)  # read at call time (quad D2)
        return fake
    return install


@pytest.fixture
def mcp_loop():
    """The background MCP loop the tool handlers run their calls on."""
    from tools.mcp import runtime
    runtime._ensure_mcp_loop()
    yield
    runtime._stop_mcp_loop()
