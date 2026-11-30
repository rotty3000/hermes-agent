"""The per-server holder lock, the subscription loop's teardown, and request timeouts."""

import asyncio
import concurrent.futures
import json
import logging
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tests.tools.mcp.test_mcp_resource_subscriptions.support import (
    URI,
    _ignore_cancels,
    _lock_is_free,
    _slow_to_cancel,
    _streams_alive,
    fake_server,
    start_holding_loop,
    stop_loop,
)
from tests.waiting import async_wait_until
from tools.mcp import resource_subscriptions as subs


def test_holder_lock_admits_one_holder_at_a_time(home):
    first, second = subs._HolderLock("mock"), subs._HolderLock("mock")
    try:
        assert first.try_acquire()
        assert not second.try_acquire()
        first.release()
        assert second.try_acquire()
    finally:
        first.release()
        second.release()


def test_a_reconnect_takes_the_lock_back_at_once(home, monkeypatch):
    """Two session lifetimes on one server in one process (a reconnect): the new session's loop
    holds the lock as soon as it starts, not one _LEADER_RETRY_S later."""
    from tools.mcp.connection import MCPServerTask
    monkeypatch.setattr(subs, "_LEADER_RETRY_S", 30.0)

    async def reconcile(server, state):
        if not state.flushing:
            state.flushing["x"] = asyncio.create_task(_slow_to_cancel())
    monkeypatch.setattr(subs, "_reconcile", reconcile)
    lifetimes: list[bool] = []
    seen: list = []  # each lifetime's state: the next lifetime must hold the lock in a new one

    class Server(MCPServerTask):
        name = "mock"
        _config = {"resource_subscriptions": True}
        _resource_subscription_state = None

        def __init__(self):
            self._ready = asyncio.Event()
            self._reconnect_event = asyncio.Event()

        async def _negotiate_session(self, session, connect_timeout):
            return SimpleNamespace(capabilities=SimpleNamespace(resources=SimpleNamespace(subscribe=True)))

        async def _discover_tools(self):
            return None

        async def _wait_for_lifecycle_event(self):
            def held():
                state = subs._state(self)
                return state is not None and state not in seen and state.lock.held
            try:
                seen.append(await async_wait_until(lambda: held() and subs._state(self), timeout=3))
                lifetimes.append(True)
            except Exception:
                lifetimes.append(False)
            return "reconnect"

    async def scenario():
        server = Server()
        for _ in range(2):
            await server._serve_session(MagicMock(protocol_version="2025-11-25"), 5)
        probe = subs._HolderLock("mock")
        try:
            assert probe.try_acquire()  # and the last lifetime let it go on the way out
        finally:
            probe.release()

    asyncio.run(scenario())
    assert lifetimes == [True, True]


def test_a_cancel_during_the_lock_acquire_does_not_keep_the_lock(home, monkeypatch):
    """The loop is cancelled (a session ends) while its thread is taking the lock: once the thread
    finishes, the lock is free again, not held by a descriptor no one will close."""
    real_lock_fd = subs._pm_fs.lock_fd
    entered, may_finish, finished = threading.Event(), threading.Event(), threading.Event()

    def slow_lock_fd(fd, **kwargs):
        entered.set()
        may_finish.wait(10)
        try:
            return real_lock_fd(fd, **kwargs)
        finally:
            finished.set()
    monkeypatch.setattr(subs._pm_fs, "lock_fd", slow_lock_fd)

    async def scenario():
        server = fake_server()
        server._config["resource_subscriptions"] = True
        task = asyncio.create_task(subs.run_subscription_loop(server))
        await async_wait_until(entered.is_set, timeout=5)
        task.cancel()
        # The thread finishes while the cancelled loop is ending: the loop waits for it (quad F3).
        asyncio.get_running_loop().call_later(0.2, may_finish.set)
        await asyncio.gather(task, return_exceptions=True)
        monkeypatch.setattr(subs._pm_fs, "lock_fd", real_lock_fd)
        assert finished.is_set()
        probe = subs._HolderLock("mock")
        try:
            assert probe.try_acquire()  # free the moment the loop task is done, no polling
        finally:
            probe.release()

    asyncio.run(scenario())


def test_a_seen_write_delayed_past_the_release_does_not_land(home):
    """A seen.json write still queued when the lock is let go (another process may hold it by now)
    is dropped: only the holder writes it (quad F4)."""

    async def scenario():
        loop = asyncio.get_running_loop()
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        loop.set_default_executor(executor)
        busy = threading.Event()
        blocker = loop.run_in_executor(None, busy.wait, 10)  # the write queues behind this
        state = subs._SessionState("mock", modern=False)
        assert state.lock.try_acquire()
        state.seen = {URI: "digest"}
        write = asyncio.create_task(subs._save_seen(state))
        await async_wait_until(lambda: state.seen_writing is not None, timeout=5)  # queued
        state.lock.release()
        busy.set()
        await blocker
        await write

    asyncio.run(scenario())
    assert not subs._HolderLock("mock").seen_path.exists()


def test_the_loop_lets_go_of_the_lock_only_after_an_in_flight_seen_write(home, monkeypatch):
    """A session ending while a seen.json write is under way: the lock is released once it is done
    (bounded), so no write lands after another process may have taken over (quad F4)."""
    real_write = subs.atomic_json_write
    entered, may_finish = threading.Event(), threading.Event()
    held_at_end: list[bool] = []

    async def no_pass(server, state):
        return None
    monkeypatch.setattr(subs, "_reconcile", no_pass)

    async def scenario():
        server = fake_server()
        server._config["resource_subscriptions"] = True
        task, state = await start_holding_loop(server)

        def slow_write(path, data, **kwargs):
            entered.set()
            may_finish.wait(10)
            real_write(path, data, **kwargs)
            held_at_end.append(state.lock.held)
        monkeypatch.setattr(subs, "atomic_json_write", slow_write)
        state.seen = {URI: "digest"}
        writer = asyncio.create_task(subs._save_seen(state))
        await async_wait_until(entered.is_set, timeout=5)
        task.cancel()
        for _ in range(10):  # let the cancelled loop reach its teardown while the write is under way
            await asyncio.sleep(0)
        may_finish.set()
        await asyncio.gather(task, writer, return_exceptions=True)

    asyncio.run(scenario())
    assert held_at_end == [True]
    assert json.loads(subs._HolderLock("mock").seen_path.read_text()) == {URI: "digest"}


@pytest.mark.parametrize("held_by", ["flushing", "streams"])
def test_a_second_cancel_during_the_teardown_still_lets_go_of_the_lock(home, monkeypatch, held_by):
    """The loop is cancelled, and cancelled again while its teardown waits on a task slow to end (loop
    shutdown cancelling every task): the lock is still let go, not kept for the life of the process
    (quad2 QI-D1)."""
    monkeypatch.setattr(subs, "_TEARDOWN_BUDGET_S", 0.5)

    async def scenario():
        unstick, cancelled = asyncio.Event(), asyncio.Event()
        stubborn = asyncio.create_task(_ignore_cancels(unstick, cancelled))

        async def reconcile(server, state):
            if held_by == "flushing":
                state.flushing.setdefault(URI, stubborn)
            else:
                state.streams.setdefault(stubborn, frozenset({URI}))
        monkeypatch.setattr(subs, "_reconcile", reconcile)
        server = fake_server()
        server._config["resource_subscriptions"] = True
        task, state = await start_holding_loop(server)
        await async_wait_until(lambda: state.flushing or state.streams, timeout=5)
        task.cancel()
        await cancelled.wait()  # the teardown is ending the stubborn task
        task.cancel()
        await asyncio.wait([task], timeout=5)
        try:
            assert task.done() and task.cancelled()  # the second cancel is passed on once the lock is let go
            assert not state.lock.held and _lock_is_free()
            assert subs._state(server) is None
        finally:
            unstick.set()
            await stubborn

    asyncio.run(scenario())


async def _teardown_with_the_write_mutex_held(server, monkeypatch, *, cancel_again: bool):
    """Cancel the loop while another thread holds the seen.json write mutex: the release waits on it.
    Returns (ticks of another task while the teardown ran, the loop's task, its state)."""
    task, state = await start_holding_loop(server)
    writer_holds, writer_may_go = threading.Event(), threading.Event()

    def writer():
        with state.lock.writing:
            writer_holds.set()
            writer_may_go.wait(10)
    holder = threading.Thread(target=writer)
    holder.start()
    assert writer_holds.wait(5)
    ticks = 0

    async def ticker():  # another task on the loop: it only advances while the loop is free
        nonlocal ticks
        while True:
            await asyncio.sleep(0)
            ticks += 1

    async def loop_runs_on():
        start = ticks
        await async_wait_until(lambda: ticks >= start + 50, timeout=5)

    def release_waiting():
        return any(t.name == "mcp-subscriptions-release" for t in threading.enumerate())
    ticking = asyncio.create_task(ticker())
    try:
        task.cancel()
        await async_wait_until(release_waiting, timeout=5)
        await loop_runs_on()
        if cancel_again:
            task.cancel()  # lands while the release waits on the write mutex
            await loop_runs_on()
        assert not task.done() and state.lock.held  # still waiting on the write
        writer_may_go.set()
        await asyncio.wait([task], timeout=5)
    finally:
        writer_may_go.set()
        ticking.cancel()
        await asyncio.to_thread(holder.join)
    return ticks, task, state


def test_the_release_does_not_block_the_event_loop(home, monkeypatch):
    """The teardown's release waits for a seen.json write off the event loop, so every other task
    (every MCP server's) keeps running meanwhile (quad task-5 review, ruling 1)."""
    monkeypatch.setattr(subs, "_RELEASE_WRITE_WAIT_S", 2.0)
    monkeypatch.setattr(subs, "_reconcile", _no_pass)

    async def scenario():
        server = fake_server()
        server._config["resource_subscriptions"] = True
        ticks, task, state = await _teardown_with_the_write_mutex_held(server, monkeypatch, cancel_again=False)
        assert ticks >= 10, f"the loop ticked {ticks} times while the release waited"
        assert task.done() and not state.lock.held and _lock_is_free()

    asyncio.run(scenario())


def test_a_second_cancel_while_the_release_waits_still_lets_go_of_the_lock(home, monkeypatch):
    """A cancel landing while the off-loop release waits on a write: the release still runs to its
    end, then the cancel is passed on (quad2 QI-D1 kept with ruling 1)."""
    monkeypatch.setattr(subs, "_RELEASE_WRITE_WAIT_S", 2.0)
    monkeypatch.setattr(subs, "_reconcile", _no_pass)

    async def scenario():
        server = fake_server()
        server._config["resource_subscriptions"] = True
        _ticks, task, state = await _teardown_with_the_write_mutex_held(server, monkeypatch, cancel_again=True)
        assert task.done() and task.cancelled()
        assert not state.lock.held and _lock_is_free() and subs._state(server) is None

    asyncio.run(scenario())


def test_the_teardown_with_the_release_stays_within_its_budget(home, monkeypatch):
    """A write that never ends: the whole teardown, the release's wait included, ends within
    _TEARDOWN_BUDGET_S, which stays below the session teardown's wait for its tasks."""
    from tools.mcp import connection
    assert subs._TEARDOWN_BUDGET_S < connection._SESSION_TASK_STOP_S
    monkeypatch.setattr(subs, "_TEARDOWN_BUDGET_S", 0.6)
    monkeypatch.setattr(subs, "_reconcile", _no_pass)

    async def scenario():
        server = fake_server()
        server._config["resource_subscriptions"] = True
        task, state = await start_holding_loop(server)
        state.lock.writing.acquire()  # a write that does not end within the teardown
        try:
            loop = asyncio.get_running_loop()
            started = loop.time()
            task.cancel()
            await asyncio.wait([task], timeout=5)
            assert task.done() and loop.time() - started < 0.6 + 0.3
            assert not state.lock.held and _lock_is_free()
        finally:
            state.lock.writing.release()

    asyncio.run(scenario())


async def _no_pass(server, state):
    return None


def test_a_stream_that_ignores_its_cancel_cannot_hold_the_teardown_past_its_budget(home, monkeypatch, caplog):
    """A listen stream whose close hangs: the teardown gives up on it at the budget, lets go of the
    lock, and the next session's loop takes the lock at once, not one _LEADER_RETRY_S later
    (quad2 QI-D2, QP-P2)."""
    from tools.mcp import connection
    assert subs._TEARDOWN_BUDGET_S < connection._SESSION_TASK_STOP_S  # the release's wait is inside it
    monkeypatch.setattr(subs, "_TEARDOWN_BUDGET_S", 0.5)
    monkeypatch.setattr(subs, "_LEADER_RETRY_S", 30.0)

    async def scenario():
        unstick = asyncio.Event()
        stubborn = asyncio.create_task(_ignore_cancels(unstick))

        async def reconcile(server, state):
            if stubborn not in tracked:  # the first session's stream only
                tracked.append(stubborn)
                state.streams[stubborn] = frozenset({URI})
        tracked: list = []
        monkeypatch.setattr(subs, "_reconcile", reconcile)
        server = fake_server()
        server._config["resource_subscriptions"] = True
        task, state = await start_holding_loop(server)
        await async_wait_until(lambda: state.streams, timeout=5)
        loop = asyncio.get_running_loop()
        started = loop.time()
        task.cancel()
        await asyncio.wait([task], timeout=5)
        took = loop.time() - started
        try:
            assert task.done(), "the teardown waited on the stream past the session teardown's cap"
            assert took < subs._TEARDOWN_BUDGET_S + 1.0 and not stubborn.done()
            assert not state.lock.held
            following, _state = await start_holding_loop(server)
            await stop_loop(following)
        finally:
            unstick.set()
            await stubborn

    with caplog.at_level(logging.WARNING, logger="tools.mcp.client"):
        asyncio.run(scenario())
    lingering = [r for r in caplog.records if "left to end on their own" in r.getMessage()]
    assert len(lingering) == 1


def test_the_teardown_ends_a_stream_that_already_left_the_tracked_set(home, monkeypatch):
    """A stream that dropped out of ``streams`` but is still running (a failed open waiting on the
    streams it ends) is in the state's registry, so the session's teardown ends it too (quad2 QT-T5)."""
    async def no_pass(server, state):
        return None
    monkeypatch.setattr(subs, "_reconcile", no_pass)

    async def scenario():
        server = fake_server()
        server._config["resource_subscriptions"] = True
        task, state = await start_holding_loop(server)
        ending = asyncio.create_task(asyncio.Event().wait())  # stands in for a stream in _fall_back
        state.stream_tasks.add(ending)
        assert _streams_alive(state) == [ending] and ending not in state.streams
        await stop_loop(task)
        await asyncio.wait([ending], timeout=1)
        assert ending.cancelled()

    asyncio.run(scenario())


def test_a_seen_write_under_way_holds_off_the_release(home, monkeypatch):
    """The held check and the seen.json write are one step: a release that comes between them waits
    for the write, so no write lands after the lock was let go (quad2 QI-D5)."""
    real_write = subs.atomic_json_write
    released_first: list[bool] = []
    lock = subs._HolderLock("mock")
    assert lock.try_acquire()

    def write_racing_a_release(path, data, **kwargs):
        releasing = threading.Thread(target=lock.release)
        releasing.start()
        releasing.join(0.3)  # the release, from another thread, lands between the check and the write
        released_first.append(not releasing.is_alive())
        real_write(path, data, **kwargs)
        releasing.join()
    monkeypatch.setattr(subs, "atomic_json_write", write_racing_a_release)
    subs._write_seen(lock, {URI: "digest"})
    assert released_first == [False] and not lock.held


def test_an_unwritable_home_reads_as_not_acquired(home, monkeypatch):
    def refuse(*args, **kwargs):
        raise PermissionError("read-only home")
    monkeypatch.setattr(subs.os, "open", refuse)
    assert subs._HolderLock("mock").try_acquire() is False


def test_a_hung_server_releases_the_request_lock(monkeypatch):
    monkeypatch.setattr(subs, "_RPC_TIMEOUT_S", 0.1)

    class Hung:
        async def subscribe_resource(self, uri):
            await asyncio.Event().wait()  # never answers; the timeout cancels it

    with pytest.raises(TimeoutError):
        asyncio.run(subs._legacy_rpc(Hung(), "subscribe_resource", URI))
