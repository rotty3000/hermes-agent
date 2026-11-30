"""MCP Events client: the subscribe arguments and approval it shares with resource subscriptions
(``tools.mcp.subscription_routes``)."""

import pytest

from tools.mcp import events
from tools.mcp import subscription_routes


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
