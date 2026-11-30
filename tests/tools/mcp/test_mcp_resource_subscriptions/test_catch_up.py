"""Catch-up after a (re)subscribe: the seen.json comparison."""

import asyncio

import pytest
from mcp.shared.exceptions import MCPError

from tests.tools.mcp.test_mcp_resource_subscriptions.support import (
    URI,
    FakeSession,
    _seen,
    _settled,
    fake_server,
    holding_state,
    store_route,
)
from tests.waiting import async_wait_until
from tools.mcp import resource_subscriptions as subs


def test_a_first_subscribe_records_a_baseline_and_forwards_nothing(home, posted):
    store_route("mock", URI)

    async def scenario():
        server = fake_server()
        state = holding_state(server, modern=False, subscribed_uris=())
        try:
            await subs._reconcile(server, state)
            assert state.subscribed == {URI}
            await async_wait_until(lambda: URI in state.seen and not state.flushing, timeout=5)
        finally:
            state.lock.release()

    asyncio.run(scenario())
    assert posted == [] and URI in _seen(home)


@pytest.mark.parametrize("modern", [False, True], ids=["2025", "2026"])
def test_a_new_session_forwards_what_changed_while_none_was_subscribed(home, posted, fake_listen, modern):
    """A reconnect, or another process taking over: the new session's holder re-reads each URI once
    and forwards it only when it differs from what was last forwarded (read from disk)."""
    store_route("mock", URI)
    fake_listen()

    async def session(version: str):
        server = fake_server()
        server.session.version = version
        server.session.protocol_version = "2026-07-28" if modern else "2025-11-25"
        state = subs._SessionState(server.name, modern=modern)
        assert await state.lock.acquire()
        server._resource_subscription_state = state
        try:
            await subs._load_seen(state)
            await subs._reconcile(server, state)
            await async_wait_until(lambda: URI in state.subscribed, timeout=5)
            await _settled(state)
        finally:
            if state.listen_task is not None:
                state.listen_task.cancel()
                await asyncio.gather(state.listen_task, return_exceptions=True)
            state.lock.release()

    asyncio.run(session("v1"))  # the first subscribe: baseline only
    assert posted == []
    asyncio.run(session("v1"))  # nothing changed while it was down
    assert posted == []
    asyncio.run(session("v2"))  # changed while it was down: one run with the new content
    (_, payload), = posted
    assert "v2" in payload["data"] and payload["subscribed_uri"] == URI
    asyncio.run(session("v2"))  # and not again
    assert len(posted) == 1


def test_a_2026_stream_reopened_after_a_drop_catches_up_every_uri(home, posted, fake_listen):
    store_route("mock", URI)
    other = "mock://docs/b"
    store_route("mock", other)
    fake_listen()

    async def scenario():
        server = fake_server()
        state = holding_state(server, modern=True, subscribed_uris=())
        try:
            await subs._reconcile(server, state)
            await async_wait_until(lambda: state.subscribed == {URI, other}, timeout=5)
            await _settled(state)
            assert posted == [] and set(state.seen) == {URI, other}
            state.listen_task.cancel()  # the stream drops ...
            await asyncio.gather(state.listen_task, return_exceptions=True)
            state.listen_task, state.listening_for, state.subscribed = None, None, set()
            server.session.version = "v2"  # ... and both change before it is back
            await subs._reconcile(server, state)
            await async_wait_until(lambda: len(posted) == 2, timeout=5)
            await _settled(state)
        finally:
            if state.listen_task is not None:
                state.listen_task.cancel()
            state.lock.release()

    asyncio.run(scenario())
    assert sorted(payload["subscribed_uri"] for _, payload in posted) == [URI, other]


def test_a_2026_replacement_stream_catches_up_only_the_added_uri(home, posted, fake_listen):
    store_route("mock", URI)
    fake_listen()
    other = "mock://docs/b"

    async def scenario():
        server = fake_server()
        state = holding_state(server, modern=True, subscribed_uris=())
        try:
            await subs._reconcile(server, state)
            await async_wait_until(lambda: state.subscribed == {URI}, timeout=5)
            await _settled(state)
            reads = len(server.session.reads)
            store_route("mock", other)
            await subs._reconcile(server, state)  # the set changed; URI's stream never stopped
            await async_wait_until(lambda: state.subscribed == {URI, other}, timeout=5)
            await _settled(state)
            assert server.session.reads[reads:] == [other]
        finally:
            if state.listen_task is not None:
                state.listen_task.cancel()
            state.lock.release()

    asyncio.run(scenario())
    assert posted == []


def test_the_subscribe_tool_records_the_baseline_too(home, posted):
    async def scenario():
        server = fake_server()
        server.session.protocol_version = "2025-11-25"
        state = holding_state(server, modern=False, subscribed_uris=())
        try:
            result = await subs._subscribe_resource(server, {"uri": URI})
            assert "subscribed" in result
            await async_wait_until(lambda: URI in state.seen and not state.flushing, timeout=5)
        finally:
            state.lock.release()

    asyncio.run(scenario())
    assert posted == [] and URI in _seen(home)


def test_an_update_during_the_catch_up_is_forwarded_even_without_a_baseline(home, posted):
    store_route("mock", URI)

    async def scenario():
        server = fake_server()
        state = holding_state(server, modern=False)
        try:
            subs._catch_up(server, state, [URI])
            subs.handle_resource_updated(server, URI)  # a real update before the catch-up ran
            await _settled(state)
        finally:
            state.lock.release()

    asyncio.run(scenario())
    assert len(posted) == 1


def test_a_catch_up_whose_post_fails_is_tried_again_next_time(home, monkeypatch):
    store_route("mock", URI)
    outcomes = [False, True]
    sent = []

    async def post(route_name, route, payload):
        sent.append(payload)
        return outcomes.pop(0)
    monkeypatch.setattr(subs, "_post_update", post)

    async def catch_up(version):
        server = fake_server()
        server.session.version = version
        state = holding_state(server, modern=False)
        try:
            await subs._load_seen(state)
            subs._catch_up(server, state, [URI])
            await _settled(state)
        finally:
            state.lock.release()

    asyncio.run(catch_up("v1"))  # baseline
    asyncio.run(catch_up("v2"))  # changed; the gateway is down
    asyncio.run(catch_up("v2"))  # still differs from what was last forwarded: sent again
    assert len(sent) == 2 and all("v2" in payload["data"] for payload in sent)


def test_a_failed_re_read_records_no_baseline(home, posted):
    class Failing(FakeSession):
        async def read_resource(self, uri):
            raise MCPError(-32603, "boom")

    async def scenario():
        server = fake_server()
        server.session = Failing()
        state = holding_state(server, modern=False)
        try:
            subs._catch_up(server, state, [URI])
            await _settled(state)
        finally:
            state.lock.release()

    store_route("mock", URI)
    asyncio.run(scenario())
    assert posted == [] and _seen(home) == {}


def test_a_forwarded_update_moves_the_baseline(home, posted):
    store_route("mock", URI)

    async def scenario():
        server = fake_server()
        state = holding_state(server, modern=False)
        try:
            subs.handle_resource_updated(server, URI)
            await _settled(state)
            server.session.version = "v1"  # unchanged since that forward
            subs._catch_up(server, state, [URI])
            await _settled(state)
        finally:
            state.lock.release()

    asyncio.run(scenario())
    assert len(posted) == 1 and URI in _seen(home)


def test_the_baselines_of_removed_routes_are_dropped(home, posted):
    store_route("mock", URI)

    async def scenario():
        server = fake_server()
        state = holding_state(server, modern=False)
        state.seen = {URI: "a", "mock://gone": "b"}
        try:
            await subs._reconcile(server, state)
            await _settled(state)
        finally:
            state.lock.release()

    asyncio.run(scenario())
    assert set(_seen(home)) == {URI}
