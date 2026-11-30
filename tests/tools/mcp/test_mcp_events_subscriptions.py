"""MCP Events client: the subscribe arguments and approval it shares with resource subscriptions
(``tools.mcp.subscription_routes``), and its tools as registered."""

import asyncio
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from tools.mcp import events
from tools.mcp import handlers
from tools.mcp import subscription_routes

PUBLIC_URL = "https://hermes.example.com"
ARGS = {"feed_id": "11111111-1111-4111-8111-111111111111"}


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        f"platforms:\n  webhook:\n    enabled: true\n    extra:\n      public_url: {PUBLIC_URL}/\n")
    return tmp_path


@pytest.fixture
def mcp_loop():
    """The background MCP loop the tool handlers run their calls on."""
    from tools.mcp import runtime
    runtime._ensure_mcp_loop()
    yield
    runtime._stop_mcp_loop()


def _routes(home):
    path = home / "webhook_subscriptions.json"
    return json.loads(path.read_text()) if path.exists() else {}


def _grant(seconds=86400):
    expires = datetime.now(UTC) + timedelta(seconds=seconds)
    return {"id": "sub_1", "refreshBefore": expires.isoformat().replace("+00:00", "Z"), "cursor": None,
            "truncated": False}


class FakeSession:
    def __init__(self, *replies):
        self.sent, self._replies = [], list(replies)

    async def send_request(self, request, result_type):
        self.sent.append(request.model_dump(by_alias=True, mode="json", exclude_none=True))
        reply = self._replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return reply


def _server(session):
    return SimpleNamespace(name="ambush", session=session, _rpc_lock=asyncio.Lock(), _config={"events": True})


class TestSubscribeArgs:
    def test_overlong_instructions_are_refused_before_asking(self):
        limit = subscription_routes.MAX_INSTRUCTIONS_CHARS
        assert subscription_routes.subscribe_args_error({"name": "x", "instructions": "a" * limit}) is None
        assert subscription_routes.subscribe_args_error({"name": "x", "instructions": "a" * (limit + 1)})
        assert subscription_routes.subscribe_args_error({"name": "x", "deliver_chat_id": 123})

    def test_the_approval_names_the_chat_last_in_a_code_span(self, monkeypatch):
        shown = {}
        monkeypatch.setattr("approval.prompt.request_elicitation_consent",
                            lambda message, description, **k: shown.update(message=message) or "accept")
        args = {"name": "feed.emission.created", "deliver": "telegram", "deliver_chat_id": "-100`123"}
        assert events._consent_error("ambush", args) is None
        assert shown["message"].endswith("Chat: ``-100`123``")

    @pytest.mark.parametrize("key,value", [
        ("deliver", "d" * 65), ("deliver_chat_id", "c" * 257),
        *[(key, f"x{ch}y") for key in ("deliver", "deliver_chat_id")
          for ch in ("\n", "\r", "\x1b", "\u2028", "\u2029", "\u202e", "\u2066", "\u200b", "\U000E0041")],
        *[("instructions", f"x{ch}y") for ch in ("\u202e", "\u2066", "\u200b", "\U000E0041", "\x1b", "\r")],
    ])
    def test_delivery_fields_that_could_forge_the_approval_are_refused(self, key, value):
        assert subscription_routes.subscribe_args_error({"name": "x", key: value})

    def test_delivery_fields_within_bounds_are_accepted(self):
        assert subscription_routes.subscribe_args_error({
            "name": "x", "deliver": "d" * 64, "deliver_chat_id": "c" * 256,
            "instructions": "First line.\n\tSecond line."}) is None


class TestHandlers:
    """The tools as registered: ``handlers._make_utility_handler`` with the validate and gate hooks (D1)."""

    def _call(self, monkeypatch, factory, server, args) -> dict:
        from tools.mcp import manager
        monkeypatch.setattr(manager, "_get_connected_server_for_call", lambda name: server)
        return json.loads(factory("ambush", 30)(args))

    def test_list_runs_under_the_request_lock(self, home, monkeypatch, mcp_loop):
        held = []

        class Session(FakeSession):
            async def send_request(self, request, result_type):
                held.append(server._rpc_lock.locked())
                return await super().send_request(request, result_type)
        server = _server(Session({"events": [{"name": "feed.emission.created"}]}))
        result = self._call(monkeypatch, handlers._make_list_event_types_handler, server, {})
        assert result["events"] == [{"name": "feed.emission.created"}] and held == [True]

    def test_a_missing_name_is_refused_before_asking(self, home, monkeypatch):
        monkeypatch.setattr("approval.prompt.request_elicitation_consent",
                            lambda *a, **k: pytest.fail("asked for approval"))
        session = FakeSession()
        result = self._call(monkeypatch, handlers._make_subscribe_event_handler, _server(session), {})
        assert result["error"] == "Missing required parameter 'name'" and session.sent == []

    def test_a_declined_subscription_sends_nothing(self, home, monkeypatch):
        monkeypatch.setattr("approval.prompt.request_elicitation_consent", lambda *a, **k: "decline")
        session = FakeSession()
        result = self._call(monkeypatch, handlers._make_subscribe_event_handler, _server(session),
                            {"name": "feed.emission.created"})
        assert "did not approve" in result["error"] and session.sent == [] and _routes(home) == {}

    def test_an_approved_subscription_is_made(self, home, monkeypatch, mcp_loop):
        monkeypatch.setattr("approval.prompt.request_elicitation_consent", lambda *a, **k: "accept")
        result = self._call(monkeypatch, handlers._make_subscribe_event_handler, _server(FakeSession(_grant())),
                            {"name": "feed.emission.created", "arguments": ARGS})
        assert result["subscribed"]["name"] == "feed.emission.created" and len(_routes(home)) == 1

    def test_a_disconnected_server_is_reported(self, monkeypatch):
        from tools.mcp import manager
        monkeypatch.setattr(manager, "_get_connected_server_for_call", lambda name: None)
        result = json.loads(handlers._make_unsubscribe_event_handler("ambush", 30)({"name": "x"}))
        assert result["error"] == "MCP server 'ambush' is not connected"


class TestCallbackUrl:
    """The callback URL a server POSTs to is the route's own URL on the public origin, profile
    prefix included (quad D9)."""

    BASE = "https://hooks.example"

    @pytest.mark.parametrize("profile,path", [("default", "/webhooks/r1"), ("work", "/p/work/webhooks/r1")])
    def test_subscribe_names_the_routes_url(self, profile, path):
        route = {"secret": "whsec_x", "profile": profile, "mcp_event": {"name": "e", "arguments": {}}}
        params = events._subscribe_params("r1", route, self.BASE, {})
        assert params["delivery"]["url"] == self.BASE + path

    def test_unsubscribe_without_a_stored_url_names_the_routes_url(self, home, monkeypatch):
        monkeypatch.setattr(events, "_callback_base", lambda: self.BASE)
        route_name = events._route_name("ambush", "e", {})
        route = {"secret": "whsec_x", "prompt": "x", "profile": "work",
                 "mcp_event": {"server": "ambush", "name": "e", "arguments": {}}}
        from hermes_cli.webhook import _mutate_subscriptions
        _mutate_subscriptions(lambda s: s.update({route_name: route}))
        session = FakeSession({})
        assert asyncio.run(events._unsubscribe_event(session, {"name": "e"}, "ambush")) == {
            "unsubscribed": {"name": "e", "arguments": {}}}
        (request,) = session.sent
        assert request["params"]["delivery"]["url"] == f"{self.BASE}/p/work/webhooks/{route_name}"
