"""Forwarding updates: coalescing, ordering, subscription scope."""

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tests.tools.mcp.test_mcp_resource_subscriptions.support import (
    MODERN,
    URI,
    fake_server,
    holding_state,
    routes,
    store_route,
    tool_server,
)
from tests.waiting import async_wait_until
from tools.mcp import resource_subscriptions as subs


def test_an_update_during_a_forward_is_forwarded_again_with_the_latest_content(home, monkeypatch):
    store_route("mock", URI)
    sent: list[str] = []

    async def scenario():
        first_post_started, release_first_post = asyncio.Event(), asyncio.Event()

        async def slow_post(route_name, route, payload, on_handed=None):
            sent.append(payload["data"])
            if len(sent) == 1:
                first_post_started.set()
                await release_first_post.wait()
            return True
        monkeypatch.setattr(subs, "_post_update", slow_post)
        server = fake_server()
        state = holding_state(server, modern=False)
        try:
            subs.handle_resource_updated(server, URI)
            await first_post_started.wait()
            server.session.version = "v2"  # changes while v1 is being posted
            subs.handle_resource_updated(server, URI)
            release_first_post.set()
            await async_wait_until(lambda: len(sent) == 2 and not state.flushing, timeout=5)
        finally:
            state.lock.release()

    asyncio.run(scenario())
    assert "v1" in sent[0] and "v2" in sent[1]


def test_a_re_read_that_finds_the_same_content_starts_no_second_run(home, posted):
    store_route("mock", URI)

    async def scenario():
        server = fake_server()
        state = holding_state(server, modern=False)
        try:
            subs.handle_resource_updated(server, URI)
            await async_wait_until(lambda: posted and not state.flushing, timeout=5)
            subs.handle_resource_updated(server, URI)  # notified again, content unchanged
            await async_wait_until(lambda: not state.flushing, timeout=5)
            server.session.version = "v2"
            subs.handle_resource_updated(server, URI)
            await async_wait_until(lambda: len(posted) == 2 and not state.flushing, timeout=5)
        finally:
            state.lock.release()

    asyncio.run(scenario())
    assert ["v2" in payload["data"] for _, payload in posted] == [False, True]


def test_a_storm_of_sub_resource_updates_coalesces_into_one_forward(home, posted):
    store_route("mock", "mock://docs", scope="subtree")

    async def scenario():
        server = fake_server()
        server._config["resource_debounce_seconds"] = 0.2
        state = holding_state(server, modern=True, subscribed_uris=("mock://docs",), subtree=("mock://docs",))
        try:
            for i in range(100):
                subs.handle_resource_updated(server, f"mock://docs/{i}")
            await async_wait_until(lambda: posted and not state.flushing, timeout=5)
            return server.session.reads
        finally:
            state.lock.release()

    reads = asyncio.run(scenario())
    (_, payload), = posted
    assert reads == ["mock://docs"]  # one read of the subscribed resource, not one per sub-resource
    assert len(payload["changed_uris"]) == subs._MAX_LISTED_URIS
    assert "(and 80 more)" in payload["data"]


def test_a_2025_session_ignores_updates_for_sub_resources(home, posted):
    store_route("mock", "mock://docs")

    async def scenario():
        server = fake_server()
        state = holding_state(server, modern=False, subscribed_uris=("mock://docs",))
        try:
            subs.handle_resource_updated(server, "mock://docs/a")
            assert state.changed == {} and state.flushing == {}
            # Positive control: an update for the subscribed URI itself, sent after the ignored one, is
            # forwarded alone; had the sub-resource update been taken, it would have coalesced into it.
            subs.handle_resource_updated(server, "mock://docs")
            await async_wait_until(lambda: posted and not state.flushing, timeout=5)
            return server.session.reads
        finally:
            state.lock.release()

    assert asyncio.run(scenario()) == ["mock://docs"]
    (_, payload), = posted
    assert payload["changed_uris"] == ["mock://docs"]


def test_updates_are_ignored_without_the_lock_or_a_subscription():
    server = SimpleNamespace(name="mock", _resource_subscription_state=None)
    subs.handle_resource_updated(server, URI)  # no state: nothing scheduled, no error
    state = subs._SessionState("mock", modern=False)
    state.subscribed = {URI}
    server._resource_subscription_state = state
    subs.handle_resource_updated(server, URI)  # lock not held
    assert state.changed == {} and state.flushing == {}


def test_owning_uri_matches_exact_then_longest_subtree_parent():
    subscribed = {"mock://docs", "mock://docs/a"}
    assert subs._owning_uri("mock://docs/a", subscribed, subtree=()) == "mock://docs/a"
    assert subs._owning_uri("mock://docs/b", subscribed, subtree=()) is None
    assert subs._owning_uri("mock://docs/a/section", subscribed, subtree=subscribed) == "mock://docs/a"
    assert subs._owning_uri("mock://docs/b", subscribed, subtree=subscribed) == "mock://docs"
    assert subs._owning_uri("mock://docsx", subscribed, subtree=subscribed) is None
    # Only subtree-scoped subscriptions own sub-resources: the exact-scope one is passed over.
    assert subs._owning_uri("mock://docs/a/section", subscribed, subtree={"mock://docs"}) == "mock://docs"
    assert subs._owning_uri("mock://docs/a/section", subscribed, subtree={"mock://docs/a"}) == "mock://docs/a"


@pytest.mark.parametrize("scope", [None, "exact"], ids=["no-scope", "exact"])
def test_a_2026_session_ignores_sub_resource_updates_for_an_exact_scope_route(home, posted, no_listen, scope):
    store_route("mock", "mock://docs", scope=scope)

    async def scenario():
        server = fake_server()
        state = holding_state(server, modern=True, subscribed_uris=("mock://docs",))
        try:
            await subs._reconcile(server, state)  # reads the routes' scopes
            subs.handle_resource_updated(server, "mock://docs/a")
            assert state.changed == {} and state.flushing == {}
            subs.handle_resource_updated(server, "mock://docs")  # positive control
            await async_wait_until(lambda: posted and not state.flushing, timeout=5)
        finally:
            state.lock.release()

    asyncio.run(scenario())
    (_, payload), = posted
    assert payload["changed_uris"] == ["mock://docs"]


def test_a_2026_session_forwards_sub_resource_updates_for_a_subtree_route(home, posted, no_listen):
    store_route("mock", "mock://docs", scope="subtree")

    async def scenario():
        server = fake_server()
        state = holding_state(server, modern=True, subscribed_uris=("mock://docs",))
        try:
            await subs._reconcile(server, state)
            subs.handle_resource_updated(server, "mock://docs/a")
            await async_wait_until(lambda: posted and not state.flushing, timeout=5)
        finally:
            state.lock.release()

    asyncio.run(scenario())
    (_, payload), = posted
    assert payload["changed_uris"] == ["mock://docs/a"]


@pytest.mark.parametrize("protocol,scope,asked_wide", [
    (MODERN, "subtree", True), ("2025-11-25", "exact", False)], ids=["2026", "2025"])
def test_subscribe_records_the_scope_the_approval_named(home, monkeypatch, protocol, scope, asked_wide):
    asked = []
    monkeypatch.setattr("approval.prompt.request_elicitation_consent",
                        lambda message, detail, **k: asked.append(message) or "accept")
    server = tool_server(MagicMock(protocol_version=protocol))
    args = {"uri": URI, "_consented_scope": "subtree"}  # a model can't widen it
    # The tool handler's sequence: validate, gate (the approval), then the call, on one args dict.
    assert subs._args_error(args) is None and subs._subscribe_gate("mock", server, args) is None
    result = asyncio.run(subs._subscribe_resource(server, args))
    assert "subscribed" in result
    assert routes(home)[subs._route_name("mock", URI)]["mcp_resource"]["scope"] == scope
    assert ("any resource under it" in asked[0]) is asked_wide


def test_a_subscribe_without_the_approval_records_the_exact_scope(home):
    asyncio.run(subs._subscribe_resource(tool_server(MagicMock(protocol_version=MODERN)), {"uri": URI}))
    assert routes(home)[subs._route_name("mock", URI)]["mcp_resource"]["scope"] == "exact"
