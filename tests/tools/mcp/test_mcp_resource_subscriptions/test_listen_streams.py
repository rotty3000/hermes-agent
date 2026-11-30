"""2026-07-28 listen streams: replacement, failure, backoff, rejected URIs."""

import asyncio
import logging
import time

import pytest
from mcp.shared.exceptions import MCPError

from tests.tools.mcp.test_mcp_resource_subscriptions.support import (
    STUCK,
    URI,
    A,
    B,
    FakeListen,
    _cancel_streams,
    _open,
    _seen,
    _settled,
    _streams_alive,
    fake_server,
    holding_loop,
    holding_state,
    routes,
    store_route,
)
from tests.waiting import async_wait_until
from tools.mcp import resource_subscriptions as subs


def test_a_replacement_stream_that_fails_keeps_the_previous_one(home, fake_listen):
    fake = fake_listen("ok", MCPError(-32603, "boom"))

    async def scenario():
        server = fake_server()
        state = holding_state(server, modern=True, subscribed_uris=())
        try:
            first = await _open(server, state, {A})
            assert state.subscribed == {A}
            failed = await _open(server, state, {A, B})
            await async_wait_until(failed.done, timeout=5)
            assert not first.done()  # still delivering A's updates
            assert state.listen_task is first and state.listening_for == frozenset({A})
            assert state.subscribed == {A} and fake.open_now == {frozenset({A})}
        finally:
            for task in (state.listen_task,):
                if task is not None:
                    task.cancel()
            state.lock.release()

    asyncio.run(scenario())


def test_a_set_that_keeps_failing_to_open_backs_off(home, fake_listen):
    fake = fake_listen(*[MCPError(-32603, "boom")] * 20)

    async def scenario():
        server = fake_server()
        state = holding_state(server, modern=True, subscribed_uris=())
        try:
            delays = []
            for _ in range(12):
                await _open(server, state, {A})
                delays.append(round(state.listen_retry_at - time.monotonic()))
                opened = len(fake.opened)
                await _open(server, state, {A})  # a pass inside the backoff does not re-open
                assert len(fake.opened) == opened
                state.listen_retry_at = 0.0  # the backoff has passed
            assert delays == sorted(delays) and delays[0] < delays[-1]  # grows
            assert delays[-1] == subs._LISTEN_BACKOFF_MAX_S  # to the cap, and no further
            fake.outcomes.clear()  # the server recovers: the next open succeeds and resets the backoff
            await _open(server, state, {A})
            assert state.subscribed == {A} and state.listen_failures == 0
        finally:
            if state.listen_task is not None:
                state.listen_task.cancel()
            state.lock.release()

    asyncio.run(scenario())


def test_a_changed_set_is_opened_at_once_despite_a_backoff(home, fake_listen):
    fake = fake_listen(MCPError(-32603, "boom"))

    async def scenario():
        server = fake_server()
        state = holding_state(server, modern=True, subscribed_uris=())
        try:
            await _open(server, state, {A})
            await _open(server, state, {A})  # same set, backing off
            assert len(fake.opened) == 1
            await _open(server, state, {A, B})  # a new subscription is not held back
            assert fake.opened[-1] == frozenset({A, B}) and state.subscribed == {A, B}
        finally:
            if state.listen_task is not None:
                state.listen_task.cancel()
            state.lock.release()

    asyncio.run(scenario())


def test_uris_the_server_names_as_invalid_are_refused_and_the_rest_listened_to(home, fake_listen):
    store_route("mock", A)
    store_route("mock", B)
    fake = fake_listen(MCPError(-32602, f"unknown resource: {B}"))

    async def scenario():
        server = fake_server()
        state = holding_state(server, modern=True, subscribed_uris=())
        try:
            await _open(server, state, {A, B})
            await _open(server, state, {A, B})  # the next pass leaves the named URI out
            assert fake.opened == [frozenset({A, B}), frozenset({A})]
            assert state.subscribed == {A} and state.refused == {B}
            assert state.listening_for == frozenset({A, B})  # so _await_listen_confirmation sees it refused
            assert await subs._await_listen_confirmation(server, B) is False
        finally:
            if state.listen_task is not None:
                state.listen_task.cancel()
            state.lock.release()

    asyncio.run(scenario())
    assert set(routes(home)) == {subs._route_name("mock", A), subs._route_name("mock", B)}  # nothing deleted


@pytest.mark.parametrize("error,rejected", [
    (MCPError(-32602, "unknown resource: 'mock://docs/b'."), {B}),
    (MCPError(-32602, "unknown resource mock://docs/a/x"), set()),  # a sub-resource's name rejects no parent
    (MCPError(-32602, "bad filter", {"uris": [A]}), {A}),
    (MCPError(-32603, f"internal error for {A}"), set()),  # not InvalidParams: a failure, not a refusal
], ids=["message", "child", "data", "other-code"])
def test_a_rejection_names_only_whole_uris(error, rejected):
    assert subs._rejected_uris(error, frozenset({A, B})) == rejected


def test_a_rejected_uri_is_tried_again_after_the_backoff_cap_and_logged_once(home, fake_listen, caplog):
    """InvalidParams may be transient: a URI the server rejected is offered again once
    _LISTEN_BACKOFF_MAX_S has passed, and the rejection is logged once per route (quad F6)."""
    store_route("mock", A)
    store_route("mock", B)
    rejected = MCPError(-32602, f"unknown resource: {B}")
    fake = fake_listen(rejected, "ok", rejected, "ok")

    def age_rejection(state):
        state.rejected[B] -= subs._LISTEN_BACKOFF_MAX_S + 1

    async def scenario():
        server = fake_server()
        state = holding_state(server, modern=True, subscribed_uris=())
        try:
            await _open(server, state, {A, B})  # B rejected
            await _open(server, state, {A, B})  # A alone
            await _open(server, state, {A, B})  # B still left out: nothing re-opened
            assert fake.opened == [frozenset({A, B}), frozenset({A})]
            age_rejection(state)
            await _open(server, state, {A, B})  # retried: rejected again, A's stream stays in charge
            await async_wait_until(lambda: len(_streams_alive(state)) == 1, timeout=5)
            await _open(server, state, {A, B})  # inside the new wait: nothing re-opened
            assert fake.opened[2:] == [frozenset({A, B})] and state.subscribed == {A}
            age_rejection(state)
            await _open(server, state, {A, B})  # retried: honored this time
            await async_wait_until(lambda: state.subscribed == {A, B}, timeout=5)
            assert state.refused == set() and fake.open_now == {frozenset({A, B})}
        finally:
            for task in _streams_alive(state):
                task.cancel()
            state.lock.release()

    with caplog.at_level(logging.DEBUG, logger="tools.mcp.client"):
        asyncio.run(scenario())
    warned = [r for r in caplog.records if r.levelno >= logging.WARNING and B in r.getMessage()]
    assert len(warned) == 1, [r.getMessage() for r in warned]


def test_a_2026_subscribe_catches_up_only_once_the_stream_acknowledges_the_uri(home, posted, fake_listen):
    """On a 2026-07-28 session the tool queues no re-read of its own: the catch-up runs when the
    stream naming the URI is acknowledged, so nothing that changes before then is missed (quad F5)."""
    async def scenario():
        ack = asyncio.get_running_loop().create_future()
        fake = fake_listen(ack)
        server = fake_server()
        server.session.protocol_version = "2026-07-28"
        state = holding_state(server, modern=True, subscribed_uris=())
        try:
            tool = asyncio.create_task(subs._subscribe_resource(server, {"uri": URI}))
            await async_wait_until(lambda: routes(home), timeout=5)
            await subs._reconcile(server, state)
            await async_wait_until(lambda: fake.opened == [frozenset({URI})], timeout=5)
            for _ in range(10):
                await asyncio.sleep(0)
            assert server.session.reads == [] and not state.catch_up and not state.flushing
            ack.set_result("ok")
            assert "subscribed" in await tool
            await async_wait_until(lambda: server.session.reads == [URI], timeout=5)
            await _settled(state)
        finally:
            for task in _streams_alive(state):
                task.cancel()
            state.lock.release()

    asyncio.run(scenario())
    assert posted == [] and URI in _seen(home)


def test_a_transient_listen_failure_keeps_the_route(home, fake_listen):
    store_route("mock", A)
    fake_listen(TimeoutError())

    async def scenario():
        server = fake_server()
        state = holding_state(server, modern=True, subscribed_uris=())
        try:
            await _open(server, state, {A})
            assert state.subscribed == set() and A not in state.refused
        finally:
            state.lock.release()

    asyncio.run(scenario())
    assert subs._route_name("mock", A) in routes(home)


@pytest.mark.parametrize("c_outcome", ["ack", "fail"])
def test_overlapping_replacements_leave_one_stream_whichever_fails(home, fake_listen, monkeypatch, c_outcome):
    """A acked; B opens to replace it; C opens to replace B before B is acked; B fails before its
    ack. Whatever C then does, exactly one stream is left running (C if it is acked, else A), and
    the session's teardown ends it (quad F1)."""
    async def no_pass(server, state):
        return None
    monkeypatch.setattr(subs, "_reconcile", no_pass)
    C = "mock://docs/c"

    async def scenario():
        loop = asyncio.get_running_loop()
        b_answer, c_answer = loop.create_future(), loop.create_future()
        fake = fake_listen("ok", b_answer, c_answer)
        server = fake_server()
        server._config["resource_subscriptions"] = True
        server.session.protocol_version = "2026-07-28"
        async with holding_loop(server) as state:
            state.modern = True
            await subs._reconcile_listen(server, state, frozenset({A}))
            await async_wait_until(lambda: state.subscribed == {A}, timeout=5)
            await subs._reconcile_listen(server, state, frozenset({A, B}))
            await async_wait_until(lambda: len(fake.opened) == 2, timeout=5)
            await subs._reconcile_listen(server, state, frozenset({A, B, C}))
            await async_wait_until(lambda: len(fake.opened) == 3, timeout=5)
            b_answer.set_result(MCPError(-32603, "boom"))
            await async_wait_until(lambda: len(_streams_alive(state)) == 2, timeout=5)  # A and C
            if c_outcome == "ack":
                c_answer.set_result("ok")
                await async_wait_until(lambda: state.subscribed == {A, B, C}, timeout=5)
                await async_wait_until(lambda: len(_streams_alive(state)) == 1, timeout=5)
                assert fake.open_now == {frozenset({A, B, C})}
            else:
                c_answer.set_result(MCPError(-32603, "boom"))
                await async_wait_until(lambda: len(_streams_alive(state)) == 1, timeout=5)
                assert fake.open_now == {frozenset({A})}
                assert state.listening_for == frozenset({A}) and state.subscribed == {A}
            alive, = _streams_alive(state)
            assert state.listen_task is alive
        assert _streams_alive(state) == [] and fake.open_now == set()

    asyncio.run(scenario())


def test_a_replacement_acked_after_the_old_stream_was_lost_catches_up_every_uri(home, posted, fake_listen):
    """A ends (SubscriptionLost) while B is opening to replace it: when B is acked, A's URIs had a
    gap too, so every honored URI is caught up, not only the added one (quad F2)."""
    store_route("mock", A)
    store_route("mock", B)

    async def scenario():
        loop = asyncio.get_running_loop()
        b_answer = loop.create_future()
        fake = fake_listen("ok", b_answer)
        server = fake_server()
        state = holding_state(server, modern=True, subscribed_uris=())
        try:
            await subs._reconcile_listen(server, state, frozenset({A}))
            await async_wait_until(lambda: state.subscribed == {A}, timeout=5)
            await _settled(state)
            reads = len(server.session.reads)
            await subs._reconcile_listen(server, state, frozenset({A, B}))
            await async_wait_until(lambda: len(fake.opened) == 2, timeout=5)
            first = fake.streams[frozenset({A})]
            first.lose()
            await async_wait_until(lambda: frozenset({A}) not in fake.open_now, timeout=5)
            b_answer.set_result("ok")
            await async_wait_until(lambda: state.subscribed == {A, B}, timeout=5)
            await _settled(state)
            assert sorted(server.session.reads[reads:]) == [A, B]
        finally:
            for task in _streams_alive(state):
                task.cancel()
            state.lock.release()

    asyncio.run(scenario())


def test_a_replaced_stream_slow_to_end_does_not_hold_up_its_replacement(home, fake_listen, monkeypatch, caplog):
    """The acknowledged replacement takes charge (its URIs subscribed, caught up) before it ends the
    stream it replaces, and waits for that one only up to _STREAM_END_WAIT_S (quad2 QP-P2)."""
    monkeypatch.setattr(subs, "_STREAM_END_WAIT_S", 0.2)
    fake = fake_listen()

    async def scenario():
        server = fake_server()
        state = holding_state(server, modern=True, subscribed_uris=())
        try:
            await _open(server, state, {A})
            fake.streams[frozenset({A})].stuck = True
            await subs._reconcile_listen(server, state, frozenset({A, B}))
            await async_wait_until(lambda: state.subscribed == {A, B}, timeout=5)
            await async_wait_until(lambda: any("left to end on their own" in r.getMessage()
                                               for r in caplog.records), timeout=5)
            assert state.listen_task in _streams_alive(state) and state.streams[state.listen_task] == {A, B}
        finally:
            await _cancel_streams(state, fake)
            state.lock.release()

    with caplog.at_level(logging.WARNING, logger="tools.mcp.client"):
        asyncio.run(scenario())


def test_a_failed_open_does_not_wait_on_a_stream_slow_to_end(home, fake_listen, monkeypatch):
    """A acknowledged, B stuck opening, C fails to open: A stays in charge and B is ended, waited for
    only up to _STREAM_END_WAIT_S (quad2 QP-P2)."""
    monkeypatch.setattr(subs, "_STREAM_END_WAIT_S", 0.2)
    C = "mock://docs/c"

    async def scenario():
        fake = fake_listen("ok", STUCK, MCPError(-32603, "boom"))
        server = fake_server()
        state = holding_state(server, modern=True, subscribed_uris=())
        try:
            await _open(server, state, {A})
            first = state.listen_task
            await subs._reconcile_listen(server, state, frozenset({A, B}))
            await async_wait_until(lambda: len(fake.opened) == 2, timeout=5)
            await subs._reconcile_listen(server, state, frozenset({A, B, C}))
            failed = state.listen_task
            assert failed is not None
            await asyncio.wait([failed], timeout=5)
            assert failed.done(), "the failed open waited on the stuck one"
            assert state.listen_task is first and state.subscribed == {A}
        finally:
            await _cancel_streams(state, fake)
            state.lock.release()

    asyncio.run(scenario())


def test_ending_every_stream_when_every_uri_is_rejected_is_bounded(home, fake_listen, monkeypatch):
    """With no URI left to open, every stream ends, each waited for only up to _STREAM_END_WAIT_S
    (quad2 QP-P2)."""
    monkeypatch.setattr(subs, "_STREAM_END_WAIT_S", 0.2)
    fake = fake_listen()

    async def scenario():
        server = fake_server()
        state = holding_state(server, modern=True, subscribed_uris=())
        try:
            await _open(server, state, {A})
            fake.streams[frozenset({A})].stuck = True
            state.rejected[B] = time.monotonic()  # A's route went away, and B is all that is left, rejected
            reconcile = asyncio.create_task(subs._reconcile_listen(server, state, frozenset({B})))
            await asyncio.wait([reconcile], timeout=5)
            assert reconcile.done(), "ending the stuck stream was not bounded"
            assert state.listen_task is None and state.subscribed == set() and state.refused == {B}
        finally:
            await _cancel_streams(state, fake)
            state.lock.release()

    asyncio.run(scenario())


def test_the_error_and_subscription_names_come_from_the_sdk():
    """quad D2: ``MCPError`` and ``mcp.client.subscriptions`` are optional SDK names, read at call time."""
    import mcp.client.subscriptions

    from tools.mcp import errors
    assert errors.mcp_error_type() is MCPError
    assert errors.mcp_error_dict(MCPError(-32602, "bad")) == {"code": -32602, "message": "bad"}
    assert subs._subscription_sdk("listen") is mcp.client.subscriptions.listen
    assert subs._subscription_sdk("SubscriptionLost") is mcp.client.subscriptions.SubscriptionLost


def test_an_sdk_without_subscriptions_reads_as_absent(monkeypatch):
    """An SDK build without ``mcp.client.subscriptions`` (before 2026-07-28) loses only that family."""
    import importlib
    real = importlib.import_module

    def without_subscriptions(name, *args, **kwargs):
        if name == "mcp.client.subscriptions":
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return real(name, *args, **kwargs)
    monkeypatch.setattr(importlib, "import_module", without_subscriptions)
    assert subs._subscription_sdk("listen") is None
    from tools.mcp import errors
    assert errors.mcp_error_type() is MCPError


def test_no_more_than_two_streams_open_at_once(home, fake_listen):
    """While two streams are still opening, a further changed set waits for a later pass instead of
    opening a third (quad2 QP-P3)."""
    C = "mock://docs/c"

    async def scenario():
        fake = fake_listen(STUCK, STUCK)
        server = fake_server()
        state = holding_state(server, modern=True, subscribed_uris=())
        try:
            await subs._reconcile_listen(server, state, frozenset({A}))
            await subs._reconcile_listen(server, state, frozenset({A, B}))
            await async_wait_until(lambda: len(fake.opened) == 2, timeout=5)
            await subs._reconcile_listen(server, state, frozenset({A, B, C}))
            for _ in range(5):
                await asyncio.sleep(0)
            assert len(fake.opened) == 2 and len(state.streams) == 2
            assert state.listening_for == frozenset({A, B})  # so the next pass tries the newest set again
        finally:
            await _cancel_streams(state, fake)
            state.lock.release()

    asyncio.run(scenario())


def test_opens_that_never_ack_time_out_and_free_the_pending_cap(home, fake_listen, monkeypatch):
    """Two opens the server never acknowledges (and that honour their cancel): each is cancelled at
    _OPEN_ACK_TIMEOUT_S and fails like any open (backoff), so the _MAX_PENDING_STREAMS cap they held
    lets a newer set open instead of wedging forever (quad task-5 review, ruling 2)."""
    monkeypatch.setattr(subs, "_OPEN_ACK_TIMEOUT_S", 0.2)
    C = "mock://docs/c"

    async def scenario():
        loop = asyncio.get_running_loop()
        fake = fake_listen(loop.create_future(), loop.create_future())  # never resolved
        server = fake_server()
        state = holding_state(server, modern=True, subscribed_uris=())
        try:
            await subs._reconcile_listen(server, state, frozenset({A}))
            await subs._reconcile_listen(server, state, frozenset({A, B}))
            await async_wait_until(lambda: len(fake.opened) == 2, timeout=5)
            await subs._reconcile_listen(server, state, frozenset({A, B, C}))
            assert len(fake.opened) == 2  # at the cap, the newer set still waits
            await async_wait_until(lambda: not _streams_alive(state), timeout=5)
            assert state.listen_failed_for == frozenset({A, B}) and state.listen_failures >= 1  # backing off
            assert state.listen_task is None and state.subscribed == set()
            await _open(server, state, {A, B, C})
            assert fake.opened[-1] == frozenset({A, B, C}) and state.subscribed == {A, B, C}
        finally:
            await _cancel_streams(state, fake)
            state.lock.release()

    asyncio.run(scenario())


def test_an_acknowledged_stream_outlives_the_open_deadline(home, fake_listen, monkeypatch):
    """The deadline covers the open only: once acknowledged, a stream stays open past it."""
    monkeypatch.setattr(subs, "_OPEN_ACK_TIMEOUT_S", 0.1)

    async def scenario():
        fake = fake_listen()
        server = fake_server()
        state = holding_state(server, modern=True, subscribed_uris=())
        try:
            task = await _open(server, state, {A})
            await asyncio.sleep(0.3)  # health: allow HX013 -- the open deadline passing IS the behaviour under test
            assert not task.done() and state.subscribed == {A}
        finally:
            await _cancel_streams(state, fake)
            state.lock.release()

    asyncio.run(scenario())


def test_a_due_rejected_uri_keeps_its_timestamp_through_a_backoff(home, fake_listen):
    """A rejected URI that comes due while the set is backing off stays rejected, with when it was,
    until a pass actually offers it again: it is neither lost from the retry nor offered sooner than
    _LISTEN_BACKOFF_MAX_S after its rejection (quad2 QP-P4)."""
    fake = fake_listen()

    async def scenario():
        server = fake_server()
        state = holding_state(server, modern=True, subscribed_uris=())
        try:
            await _open(server, state, {A})
            rejected_at = time.monotonic() - subs._LISTEN_BACKOFF_MAX_S - 1
            state.rejected[B] = rejected_at
            state.listen_failed_for, state.listen_retry_at = frozenset({A, B}), time.monotonic() + 60
            await subs._reconcile_listen(server, state, frozenset({A, B}))
            assert state.rejected == {B: rejected_at} and fake.opened == [frozenset({A})]
            state.listen_retry_at = 0.0  # the backoff has passed
            await _open(server, state, {A, B})
            assert fake.opened[-1] == frozenset({A, B}) and B not in state.rejected
            state.rejected[B] = time.monotonic() - subs._LISTEN_BACKOFF_MAX_S + 5  # not yet due
            await _open(server, state, {A, B})
            assert fake.opened[-1] == frozenset({A, B}) and len(fake.opened) == 2
        finally:
            await _cancel_streams(state, fake)
            state.lock.release()

    asyncio.run(scenario())


@pytest.mark.parametrize("missing", ["listen", "ResourceUpdated", "SubscriptionLost", "MCPError"])
def test_a_missing_sdk_name_ends_the_listen_pass_with_a_warning(home, monkeypatch, caplog, missing):
    """An SDK name that could not be imported reads as absent: the stream ends, logged as a warning,
    and backs off like a failed open instead of dying on an AttributeError (quad2 F9 edge)."""
    import mcp.client.subscriptions
    fake = FakeListen()
    monkeypatch.setattr(mcp.client.subscriptions, "listen", fake)
    real_sdk = subs._subscription_sdk
    monkeypatch.setattr(subs, "_subscription_sdk", lambda name: None if name == missing else real_sdk(name))
    if missing == "MCPError":
        monkeypatch.setattr(subs, "mcp_error_type", lambda: None)

    async def scenario():
        server = fake_server()
        state = holding_state(server, modern=True, subscribed_uris=())
        try:
            await subs._reconcile_listen(server, state, frozenset({A}))
            task = state.listen_task
            assert task is not None
            await asyncio.wait([task], timeout=5)
            assert task.done() and not task.cancelled() and task.exception() is None
            assert fake.opened == [] and state.listen_failed_for == frozenset({A})
        finally:
            state.lock.release()

    with caplog.at_level(logging.WARNING, logger="tools.mcp.client"):
        asyncio.run(scenario())
    assert any(missing in r.getMessage() and r.levelno == logging.WARNING for r in caplog.records)


@pytest.mark.parametrize("failure", [ImportError("partially initialized module"), SyntaxError("bad")],
                         ids=["transient-import-error", "syntax-error"])
def test_a_broken_subscriptions_module_reads_as_absent(monkeypatch, failure):
    """quad2 F9 edge: a failing SDK import reads as absent (None), never raises, and the next read retries."""
    import importlib
    real = importlib.import_module
    broken = {"on": True}

    def flaky(name, *args, **kwargs):
        if broken["on"] and name == "mcp.client.subscriptions":
            raise failure
        return real(name, *args, **kwargs)
    monkeypatch.setattr(importlib, "import_module", flaky)
    assert subs._subscription_sdk("listen") is None
    broken["on"] = False
    assert subs._subscription_sdk("listen") is not None
