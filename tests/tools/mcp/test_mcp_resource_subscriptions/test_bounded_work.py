"""Bounded work per update (quad P1, P2)."""

import asyncio
import logging
import threading
import time

from tests.tools.mcp.test_mcp_resource_subscriptions.support import (
    URI,
    fake_server,
    holding_state,
    store_route,
)
from tests.waiting import async_wait_until
from tools.mcp import resource_subscriptions as subs
from tools.mcp.subscription_routes import new_secret


def test_a_flood_of_sub_resource_updates_keeps_a_bounded_set_and_counts_the_rest(home, posted):
    """P1: 10k distinct sub-resource URIs in one debounce window hold at most _MAX_CHANGED_URIS (and
    the subscribed URI itself); the rest are counted, and the payload says how many more changed."""
    store_route("mock", "mock://docs", scope="subtree")
    total = 10_000

    async def scenario():
        server = fake_server()
        server._config["resource_debounce_seconds"] = 0.2
        state = holding_state(server, modern=True, subscribed_uris=("mock://docs",), subtree=("mock://docs",))
        try:
            for i in range(total):
                subs.handle_resource_updated(server, f"mock://docs/{i:05d}")
            subs.handle_resource_updated(server, "mock://docs")  # past the cap, still kept
            held = set(state.changed["mock://docs"])
            await async_wait_until(lambda: posted and not state.flushing, timeout=5)
            return held
        finally:
            state.lock.release()

    held = asyncio.run(scenario())
    assert len(held) == subs._MAX_CHANGED_URIS + 1 and "mock://docs" in held
    (_, payload), = posted
    listed = payload["changed_uris"]
    assert listed == sorted(held)[:subs._MAX_LISTED_URIS]
    assert f"(and up to {total + 1 - len(listed):,} more)" in payload["data"]


def test_an_overflow_uri_updated_again_is_reported_as_an_upper_bound(home, posted):
    """N2: past the cap, updates are only counted, so one URI updated 50 times counts 50: the payload
    says "up to" that many more rather than claiming 50 more URIs changed."""
    store_route("mock", "mock://docs", scope="subtree")

    async def scenario():
        server = fake_server()
        server._config["resource_debounce_seconds"] = 0.2
        state = holding_state(server, modern=True, subscribed_uris=("mock://docs",), subtree=("mock://docs",))
        try:
            for i in range(subs._MAX_CHANGED_URIS):
                subs.handle_resource_updated(server, f"mock://docs/{i:05d}")
            for _ in range(50):
                subs.handle_resource_updated(server, "mock://docs/overflow")
            await async_wait_until(lambda: posted and not state.flushing, timeout=5)
        finally:
            state.lock.release()

    asyncio.run(scenario())
    (_, payload), = posted
    unlisted = subs._MAX_CHANGED_URIS - subs._MAX_LISTED_URIS + 50
    assert f"(and up to {unlisted:,} more)" in payload["data"]


def test_the_route_url_is_resolved_off_the_event_loop(monkeypatch):
    """P2: ``_route_url`` reads config.yaml; it must not block the MCP loop that runs every server."""
    import hermes_cli.webhook
    loop_thread, url_thread = [], []

    def route_url(name, route):
        url_thread.append(threading.get_ident())
        return "http://127.0.0.1:9/webhooks/r"
    monkeypatch.setattr(hermes_cli.webhook, "_route_url", route_url)
    monkeypatch.setattr(subs, "_post_once", lambda *a: ("fail", "stub"))
    monkeypatch.setattr(subs, "_gateway_down_until", {})

    async def scenario():
        loop_thread.append(threading.get_ident())
        return await subs._post_update("r", {"secret": new_secret()}, {"subscribed_uri": URI, "data": "x"})

    assert asyncio.run(scenario()) is False
    assert url_thread and url_thread != loop_thread


def test_cleaning_a_huge_server_named_text_only_scans_what_it_keeps():
    """Only the part of the text that can reach the limit is scanned (quad2 QP-P1)."""
    huge = "file:///" + "a\u0301" * 500_000
    started = time.perf_counter()
    cleaned = subs._clean_text(huge, subs._MAX_NOTIFIED_URI_CHARS)
    assert time.perf_counter() - started < 0.05
    assert len(cleaned) == subs._MAX_NOTIFIED_URI_CHARS + 1 and cleaned.endswith("…")
    # Invisible characters that are dropped do not hide that the text was cut.
    assert subs._clean_text("\u200b" * 600 + "tail", 10) == "…"


def test_an_update_for_a_uri_past_the_uri_limit_is_ignored_and_warned_once(home, caplog):
    """A notification naming a URI longer than _MAX_URI_CHARS (none can be subscribed) is dropped
    before any scan of it, and warned of once per session, naming the subscription it sits under
    (found from its head only; quad2 QP-P1, quad task-5 review 3)."""
    huge = URI + "/" + "a" * 1_000_000
    stranger = "other://x/" + "b" * 1_000_000

    async def scenario():
        server = fake_server()
        state = holding_state(server, modern=True, subtree=(URI,))
        try:
            started = time.perf_counter()
            subs.handle_resource_updated(server, huge)
            subs.handle_resource_updated(server, huge)
            subs.handle_resource_updated(server, stranger)
            assert time.perf_counter() - started < 0.05
            assert state.changed == {} and state.flushing == {}
        finally:
            state.lock.release()

    with caplog.at_level(logging.DEBUG, logger="tools.mcp.client"):
        asyncio.run(scenario())
    noted = [r for r in caplog.records if "longer than" in r.getMessage()]
    assert len(noted) == 1 and noted[0].levelno == logging.WARNING
    assert URI in noted[0].getMessage() and len(noted[0].getMessage()) < 1000


def test_a_uri_past_the_limit_matching_no_subscription_is_warned_without_one(home, caplog):
    stranger = "other://x/" + "b" * 1_000_000

    async def scenario():
        server = fake_server()
        state = holding_state(server, modern=True, subtree=(URI,))
        try:
            subs.handle_resource_updated(server, stranger)
        finally:
            state.lock.release()

    with caplog.at_level(logging.WARNING, logger="tools.mcp.client"):
        asyncio.run(scenario())
    noted = [r for r in caplog.records if "longer than" in r.getMessage()]
    assert len(noted) == 1 and "no subscription" in noted[0].getMessage()
    assert len(noted[0].getMessage()) < 1000
