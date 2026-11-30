"""Task-1 review follow-ups (R4, R5)."""

import asyncio
import logging
from unittest.mock import MagicMock

import pytest
from mcp.shared.exceptions import MCPError

from tests.tools.mcp.test_mcp_resource_subscriptions.support import (
    MODERN,
    URI,
    FakeSession,
    PlainSession,
    _confirmed,
    call_tool,
    fake_server,
    holding_state,
    routes,
    store_route,
    tool_server,
)
from tests.waiting import async_wait_until
from tools.mcp import handlers
from tools.mcp import resource_subscriptions as subs


def test_a_failed_re_read_logs_the_server_named_uri_cleaned(caplog):
    """R4: a server-named URI with a line break or bidi control can't forge or reorder a log line."""
    class Failing(FakeSession):
        async def read_resource(self, uri):
            raise MCPError(-32603, "boom")
    server = fake_server()
    server.session = Failing()
    with caplog.at_level(logging.WARNING, logger="tools.mcp.client"):
        asyncio.run(subs._read_content(server, "mock://docs/a\nFORGED\u202e"))
    (message,) = [r.getMessage() for r in caplog.records if "re-reading" in r.getMessage()]
    assert "\n" not in message and "\u202e" not in message and "mock://docs/a FORGED" in message


def test_server_named_uris_that_clean_to_the_same_text_are_listed_once(home, posted):
    """R4: two URIs differing only by an invisible character are one line in ``Changed:``."""
    store_route("mock", "mock://docs", scope="subtree")

    async def scenario():
        server = fake_server()
        server.session = PlainSession()
        state = holding_state(server, modern=True, subscribed_uris=("mock://docs",), subtree=("mock://docs",))
        try:
            for uri in ("mock://docs/a", "mock://docs/a\u200b", "mock://docs/b"):
                subs.handle_resource_updated(server, uri)
            await async_wait_until(lambda: posted and not state.flushing, timeout=5)
        finally:
            state.lock.release()

    asyncio.run(scenario())
    (_, payload), = posted
    assert payload["changed_uris"] == ["mock://docs/a", "mock://docs/b"]
    assert "Changed: mock://docs/a, mock://docs/b\n" in payload["data"]


def test_a_route_rescoped_to_its_exact_uri_while_debouncing_drops_sub_resource_updates(home, posted):
    """R5: the session still thinks the route is subtree (``state.subtree``), but the route on disk
    now says exact: the forward re-reads the route and keeps only the subscribed URI's own update."""
    store_route("mock", "mock://docs", scope="exact")

    async def scenario():
        server = fake_server()
        state = holding_state(server, modern=True, subscribed_uris=("mock://docs",), subtree=("mock://docs",))
        try:
            subs.handle_resource_updated(server, "mock://docs/a")  # taken: the session's view is stale
            await async_wait_until(lambda: not state.flushing, timeout=5)
            assert posted == [] and server.session.reads == []
            await subs._forward_one(server, state, "mock://docs", {"mock://docs", "mock://docs/a"})
            return server.session.reads
        finally:
            state.lock.release()

    reads = asyncio.run(scenario())
    (_, payload), = posted
    assert reads == ["mock://docs"] and payload["changed_uris"] == ["mock://docs"]


@pytest.mark.parametrize("protocol,scope", [(MODERN, "subtree"), ("2025-11-25", "exact")], ids=["2026", "2025"])
def test_the_tool_records_the_scope_its_gate_approved_not_the_models(home, monkeypatch, mcp_loop, protocol, scope):
    """R5 + the D1 note: through the whole tool handler, a model-supplied ``_consented_scope`` is
    overwritten by the gate, and the gate's value reaches the call on the same args dict."""
    monkeypatch.setattr("approval.prompt.request_elicitation_consent", lambda *a, **k: "accept")
    monkeypatch.setattr(subs, "_await_listen_confirmation", _confirmed)
    args = {"uri": URI, "_consented_scope": "subtree" if scope == "exact" else "exact"}
    result = call_tool(monkeypatch, handlers._make_subscribe_resource_handler,
                       tool_server(MagicMock(protocol_version=protocol)), args)
    assert "subscribed" in result, result
    assert routes(home)[subs._route_name("mock", URI)]["mcp_resource"]["scope"] == scope


def test_a_declined_approval_leaves_no_model_supplied_scope(home, monkeypatch):
    monkeypatch.setattr("approval.prompt.request_elicitation_consent", lambda *a, **k: "decline")
    args = {"uri": URI, "_consented_scope": "subtree"}
    assert subs._subscribe_gate("mock", tool_server(MagicMock(protocol_version=MODERN)), args)
    assert "_consented_scope" not in args
