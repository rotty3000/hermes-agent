"""Shared stand-ins for the resource subscription tests: fake sessions, servers and listen streams,
the mock-server harness, and small helpers."""

import asyncio
import base64
import http.server
import json
import os
import subprocess
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from mcp.client.subscriptions import SubscriptionLost

from tests.waiting import async_wait_until
from tools.mcp import resource_subscriptions as subs
from tools.mcp.subscription_routes import new_secret

FIXTURES = Path(__file__).resolve().parents[3] / "fixtures"


LEGACY_MOCK = FIXTURES / "mock_mcp_resource_server.py"


MODERN_MOCK = FIXTURES / "mock_mcp_resource_server_modern.py"


URI = "mock://docs/a"


def set_resource(uri: str, text: str) -> None:
    subprocess.run([sys.executable, str(LEGACY_MOCK), "set", uri, text], check=True, env=os.environ.copy())


def methods_received(log: Path) -> list[str]:
    if not log.exists():
        return []
    entries = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    return [e["msg"].get("method") for e in entries if e["dir"] == "in" and e["msg"].get("method")]


def routes(home: Path) -> dict:
    path = home / "webhook_subscriptions.json"
    return json.loads(path.read_text()) if path.exists() else {}


def store_route(server_name: str, uri: str, scope: str | None = None) -> str:
    """A stored route; *scope* None writes none, as routes stored before scopes were recorded."""
    from hermes_cli.webhook import _MISSING_SUBSCRIPTION
    name = subs._route_name(server_name, uri)
    block = {"server": server_name, "uri": uri, **({"scope": scope} if scope else {})}
    subs._replace_route(name, {"secret": new_secret(), "prompt": subs._resource_prompt(server_name, ""),
                               "deliver": "log", "mcp_resource": block},
                        _MISSING_SUBSCRIPTION)
    return name


@asynccontextmanager
async def connected(mock: Path, *, modern: bool):
    """A real SDK session to *mock*, wrapped in the attributes the subscription code reads."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    from tools.mcp import connection

    server = SimpleNamespace(name="mock", session=None, _rpc_lock=asyncio.Lock(),
                             _config={"resource_subscriptions": True, "resource_debounce_seconds": 0},
                             initialize_result=None, _resource_subscription_state=None)
    # The production message handler, bound to the stand-in server.
    handler = connection.MCPServerTask._make_message_handler(server)  # type: ignore[arg-type]
    params = StdioServerParameters(command=sys.executable, args=[str(mock)], env=os.environ.copy())
    async with stdio_client(params) as streams:
        async with ClientSession(streams[0], streams[1], message_handler=handler) as session:
            server.initialize_result = await (session.discover() if modern else session.initialize())
            server.session = session
            yield server


@asynccontextmanager
async def subscription_loop(server):
    task = subs.start_subscription_task(server)
    assert task is not None
    try:
        yield
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def subscribed(server, uri: str = URI) -> bool:
    state = subs._state(server)
    return state is not None and uri in state.subscribed


class FakeSession:
    """``read_resource`` answers with the current ``version``."""

    def __init__(self):
        self.version = "v1"
        self.reads: list[str] = []

    async def read_resource(self, uri):
        self.reads.append(uri)
        return SimpleNamespace(contents=[SimpleNamespace(text=f"{uri} {self.version}", blob=None)])

    async def subscribe_resource(self, uri):
        return None

    async def unsubscribe_resource(self, uri):
        return None


def fake_server():
    return SimpleNamespace(name="mock", session=FakeSession(), _rpc_lock=asyncio.Lock(),
                           _config={"resource_debounce_seconds": 0}, _resource_subscription_state=None)


def holding_state(server, *, modern: bool, subscribed_uris=(URI,), subtree=()):
    """Make *server* the holder of its subscriptions, as ``run_subscription_loop`` would; *subtree*
    are the subscribed URIs whose routes record ``scope: subtree`` (``_reconcile`` reads them)."""
    state = subs._SessionState(server.name, modern=modern)
    assert state.lock.try_acquire()
    state.subscribed = set(subscribed_uris)
    state.subtree = set(subtree)
    server._resource_subscription_state = state
    return state


MODERN = "2026-07-28"


def render(template: str, payload: dict) -> str:
    from gateway.config import PlatformConfig
    from gateway.platforms.webhook import WebhookAdapter
    return WebhookAdapter(PlatformConfig(enabled=True, extra={}))._render_prompt(template, payload, "e", "r")


async def _slow_to_cancel():
    """A task whose teardown takes a moment, as a 2026 listen stream closing over a dying session does."""
    try:
        await asyncio.Event().wait()
    except asyncio.CancelledError:
        await asyncio.sleep(0.3)  # health: allow HX013 -- a teardown that takes time IS the behaviour under test
        raise


def _held_state(server):
    """The loop's state once it holds the lock, else None."""
    state = subs._state(server)
    return state if state is not None and state.lock.held else None


async def _ignore_cancels(until: asyncio.Event, cancelled: asyncio.Event | None = None) -> None:
    """Runs until *until* is set, swallowing every cancel meanwhile (setting *cancelled* on each), as
    a stream whose close hangs on a dead peer can."""
    while not until.is_set():
        try:
            await until.wait()
        except asyncio.CancelledError:
            if cancelled is not None:
                cancelled.set()


def _lock_is_free() -> bool:
    probe = subs._HolderLock("mock")
    try:
        return probe.try_acquire()
    finally:
        probe.release()


class Listener:
    """A loopback HTTP listener answering with the given statuses in turn."""

    def __init__(self, *statuses):
        self.statuses, self.requests = list(statuses), []
        listener = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                listener.requests.append((self.headers, body))  # case-insensitive
                self.send_response(listener.statuses.pop(0))
                self.end_headers()

            def log_message(self, format, *args):
                pass
        self.server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/webhooks/r"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def post(monkeypatch, url: str, secret: str) -> bool:
    import hermes_cli.webhook
    monkeypatch.setattr(hermes_cli.webhook, "_route_url", lambda name, route: url)
    monkeypatch.setattr(subs, "_gateway_down_until", {})
    return asyncio.run(subs._post_update("r", {"secret": secret}, {"subscribed_uri": URI, "data": "x"}))


async def _no_sleep(_seconds):
    return None


BLANK_KEYS = ["", "whsec_", "whsec_" + base64.b64encode(b"\0" * 32).decode(),
              "whsec_" + base64.b64encode(b" \t\0").decode(), "whsec_not*base64", "\0\0"]


class FakeListen:
    """Stands in for ``mcp.client.subscriptions.listen``: each open answers from ``outcomes`` in
    turn ("ok" acknowledges every URI; an exception fails the open before acknowledgement; a
    future holds the answer back until the test resolves it with one of those)."""

    def __init__(self, *outcomes):
        self.outcomes, self.opened, self.open_now = list(outcomes), [], set()
        self.streams: dict[frozenset, _FakeStream] = {}  # the last stream opened per URI set
        # STUCK opens and stuck closes (``_FakeStream.stuck``) ignore cancels until this is set.
        self.unstick = asyncio.Event()

    def __call__(self, session, *, resource_subscriptions):
        stream = _FakeStream(self, frozenset(resource_subscriptions))
        self.streams[stream.uris] = stream
        return stream


class _FakeStream:
    """One ``listen`` stream: acknowledged on entry, then never delivers an event unless
    :meth:`lose` ends it the way a dropped connection does."""

    def __init__(self, fake: FakeListen, uris: frozenset):
        self.fake, self.uris = fake, uris
        self.honored = SimpleNamespace(resource_subscriptions=sorted(uris))
        self.lost = asyncio.Event()
        self.stuck = False  # its close ignores cancels until fake.unstick is set

    def lose(self):
        self.lost.set()

    async def __aenter__(self):
        self.fake.opened.append(self.uris)
        outcome = self.fake.outcomes.pop(0) if self.fake.outcomes else "ok"
        if outcome is STUCK:
            await _ignore_cancels(self.fake.unstick)
            raise asyncio.CancelledError
        if isinstance(outcome, asyncio.Future):
            outcome = await outcome
        if isinstance(outcome, BaseException):
            raise outcome
        self.fake.open_now.add(self.uris)
        return self

    async def __aexit__(self, *exc):
        if self.stuck:
            await _ignore_cancels(self.fake.unstick)
        self.fake.open_now.discard(self.uris)

    def __aiter__(self):
        return self

    async def __anext__(self):
        await self.lost.wait()
        raise SubscriptionLost("the connection dropped")


A, B = "mock://docs/a", "mock://docs/b"


STUCK = object()  # a FakeListen outcome: the open hangs, ignoring cancels, until fake.unstick is set


async def _open(server, state, desired):
    await subs._reconcile_listen(server, state, frozenset(desired))
    task = state.listen_task
    await async_wait_until(lambda: task is None or task.done() or state.subscribed, timeout=5)
    for _ in range(5):  # let a failed open's bookkeeping run
        await asyncio.sleep(0)
    return task


def _streams_alive(state) -> list[asyncio.Task]:
    """Every listen stream task *state* opened that is still running, whether or not ``streams``
    still tracks it (read from the state's own registry, not found by coroutine name)."""
    return [t for t in state.stream_tasks if not t.done()]


async def start_holding_loop(server) -> tuple[asyncio.Task, "subs._SessionState"]:
    """Start the real subscription loop for *server* and wait until it holds the lock: the loop's
    task and its state. End it with ``stop_loop`` (or cancel it as the test needs)."""
    task = asyncio.create_task(subs.run_subscription_loop(server))
    state = await async_wait_until(lambda: _held_state(server), timeout=5)
    assert state is not None
    return task, state


async def stop_loop(task: asyncio.Task) -> None:
    """Cancel a subscription loop and wait for its teardown to finish."""
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


@asynccontextmanager
async def holding_loop(server):
    """The real subscription loop holding the lock, stopped (its own teardown) on exit. It runs its
    passes as usual: a test that drives the listen streams itself stubs ``subs._reconcile`` first."""
    task, state = await start_holding_loop(server)
    try:
        yield state
    finally:
        await stop_loop(task)


async def _cancel_streams(state, fake):
    fake.unstick.set()
    tasks = _streams_alive(state)
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


def _seen(home) -> dict:
    path = subs._HolderLock("mock").seen_path
    return json.loads(path.read_text()) if path.exists() else {}


async def _settled(state):
    await async_wait_until(lambda: not state.flushing and not state.catch_up, timeout=5)


def tool_server(session=None):
    return SimpleNamespace(name="mock", session=session or MagicMock(protocol_version="2025-11-25"),
                           _rpc_lock=asyncio.Lock(), _resource_subscription_state=None)


def call_tool(monkeypatch, factory, server, args) -> dict:
    from tools.mcp import manager
    monkeypatch.setattr(manager, "_get_connected_server_for_call", lambda name: server)
    return json.loads(factory("mock", 30)(args))


_INVISIBLE = ("\u200b", "\ufeff", "\u00ad", "\u202e", "\u2066", "\U000E0041", "\U000E0001", "\U000E007F")


_SERVER_INVISIBLE = "\u202e\u2066\u200b\U000E0041\U000E0001"


class PlainSession(FakeSession):
    async def read_resource(self, uri):
        self.reads.append(uri)
        return SimpleNamespace(contents=[SimpleNamespace(text="body", blob=None)])


async def _confirmed(server, uri):
    return True
