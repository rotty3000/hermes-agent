"""The subscribe/unsubscribe/list tools and their argument checks."""

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from mcp.shared.exceptions import MCPError

from tests.tools.mcp.test_mcp_resource_subscriptions.support import (
    _INVISIBLE,
    _SERVER_INVISIBLE,
    URI,
    PlainSession,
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


def test_subscribe_is_refused_before_asking_when_the_webhook_listener_is_off(home, monkeypatch):
    (home / "config.yaml").write_text("platforms:\n  webhook:\n    enabled: false\n")
    monkeypatch.setattr("approval.prompt.request_elicitation_consent",
                        lambda *a, **k: pytest.fail("asked for approval"))
    result = call_tool(monkeypatch, handlers._make_subscribe_resource_handler, tool_server(), {"uri": URI})
    assert "platforms.webhook" in result["error"] and routes(home) == {}


def test_a_declined_subscription_writes_no_route(home, monkeypatch):
    asked = []
    monkeypatch.setattr("approval.prompt.request_elicitation_consent",
                        lambda message, detail, **k: asked.append(message) or "decline")
    result = call_tool(monkeypatch, handlers._make_subscribe_resource_handler, tool_server(),
                       {"uri": URI, "deliver": "signal"})
    assert "did not approve" in result["error"] and routes(home) == {}
    assert URI in asked[0] and "'signal'" in asked[0] and "16,000" in asked[0]


def test_a_uri_with_line_breaks_is_refused():
    assert "line-break" in (subs._args_error({"uri": "mock://a\nb"}) or "")


@pytest.mark.parametrize("ch", _INVISIBLE)
@pytest.mark.parametrize("factory", ["_make_subscribe_resource_handler", "_make_unsubscribe_resource_handler"])
def test_a_uri_with_invisible_characters_is_refused_before_asking(home, monkeypatch, factory, ch):
    monkeypatch.setattr("approval.prompt.request_elicitation_consent",
                        lambda *a, **k: pytest.fail("asked for approval"))
    result = call_tool(monkeypatch, getattr(handlers, factory), tool_server(), {"uri": f"mock://docs/a{ch}b"})
    assert "invisible" in result["error"] and routes(home) == {}


def test_the_approval_shows_non_printable_uri_characters_escaped(monkeypatch):
    asked = []
    monkeypatch.setattr("approval.prompt.request_elicitation_consent",
                        lambda message, detail, **k: asked.append(message) or "accept")
    assert subs._consent_error("mock", {"uri": "mock://a\u202eb\xa0c\u200bd"}, modern=False) is None
    assert "mock://a\\u202eb\\xa0c\\u200bd" in asked[0] and "\u202e" not in asked[0]


@pytest.mark.parametrize("updated", [
    ["mock://docs\u202e/a\u200b"],  # one change: its own URI is read and named in the header
    ["mock://docs\u202e/a\u2066", "mock://docs\u202e/b\U000E0041", "mock://docs\u202e/c\U000E0001"],  # listed
], ids=["read_uri", "changed"])
def test_server_sent_uris_reach_the_payload_without_invisible_characters(home, posted, updated):
    owner = "mock://docs\u202e"  # a route stored before validation, or written by another tool
    store_route("mock", owner, scope="subtree")

    async def scenario():
        server = fake_server()
        server.session = PlainSession()
        state = holding_state(server, modern=True, subscribed_uris=(owner,), subtree=(owner,))
        try:
            for uri in updated:
                subs.handle_resource_updated(server, uri)
            await async_wait_until(lambda: posted and not state.flushing, timeout=5)
        finally:
            state.lock.release()

    asyncio.run(scenario())
    (_, payload), = posted
    header = payload["data"].split("\n\n", 1)[0]
    shown = [payload["subscribed_uri"], *payload["changed_uris"], header]
    assert payload["subscribed_uri"] == "mock://docs"
    assert len(payload["changed_uris"]) == len(updated)
    assert not [ch for text in shown for ch in text if ch in _SERVER_INVISIBLE]
    assert ("Changed: " in header) is (len(updated) > 1)


def test_a_refused_subscribe_leaves_no_route(home):
    class Refusing:
        protocol_version = "2025-11-25"

        async def subscribe_resource(self, uri):
            raise MCPError(-32602, "no such resource")
    server = tool_server(Refusing())
    state = holding_state(server, modern=False, subscribed_uris=())
    try:
        result = asyncio.run(subs._subscribe_resource(server, {"uri": URI}))
    finally:
        state.lock.release()
    assert result["error"]["code"] == -32602 and routes(home) == {}


def test_a_refused_subscribe_does_not_undo_a_concurrent_disable(home):
    route_name = subs._route_name("mock", URI)

    class DisabledMeanwhile:
        protocol_version = "2025-11-25"

        async def subscribe_resource(self, uri):
            current = routes(home)[route_name]
            subs._replace_route(route_name, {**current, "enabled": False}, current)  # the dashboard
            raise MCPError(-32603, "boom")
    server = tool_server(DisabledMeanwhile())
    state = holding_state(server, modern=False, subscribed_uris=())
    try:
        asyncio.run(subs._subscribe_resource(server, {"uri": URI}))
    finally:
        state.lock.release()
    assert routes(home)[route_name]["enabled"] is False


def test_a_resubscribe_keeps_the_secret_and_creation_time(home):
    server = tool_server()
    asyncio.run(subs._subscribe_resource(server, {"uri": URI, "instructions": "one"}))
    first = dict(routes(home)[subs._route_name("mock", URI)])
    asyncio.run(subs._subscribe_resource(server, {"uri": URI, "instructions": "two"}))
    second = routes(home)[subs._route_name("mock", URI)]
    assert (second["secret"], second["created_at"]) == (first["secret"], first["created_at"])
    assert second["prompt"].endswith("two")


def test_a_failed_unsubscribe_stays_tracked_for_the_next_pass(home):
    class Failing:
        protocol_version = "2025-11-25"

        async def unsubscribe_resource(self, uri):
            raise MCPError(-32603, "boom")
    store_route("mock", URI)
    server = tool_server(Failing())
    state = holding_state(server, modern=False)
    try:
        result = asyncio.run(subs._unsubscribe_resource(server, {"uri": URI}))
    finally:
        state.lock.release()
    assert result == {"unsubscribed": {"uri": URI}} and routes(home) == {}
    assert URI in state.subscribed  # reconcile sees it is no longer desired and retries


@pytest.mark.parametrize("config,subscribe,expected", [
    ({"resource_subscriptions": True}, True, True),
    ({}, True, False),
    ({"resource_subscriptions": True}, False, False),
    ({"resource_subscriptions": True, "tools": {"resources": False}}, True, False),
])
def test_subscribe_tools_need_opt_in_and_the_subscribe_capability(config, subscribe, expected):
    from tools.mcp.handlers import _select_utility_schemas
    server = MagicMock()
    server.name = "mock"
    server.initialize_result = SimpleNamespace(capabilities=SimpleNamespace(
        tools=None, prompts=None, resources=SimpleNamespace(subscribe=subscribe, listChanged=True)))
    keys = {entry["handler_key"] for entry in _select_utility_schemas("mock", server, config)}
    assert ({"subscribe_resource", "unsubscribe_resource"} <= keys) is expected
    assert ("list_resource_templates" in keys) is ("resources" not in (config.get("tools") or {}))
