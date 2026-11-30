"""End to end against the stdio mock servers (both protocol eras)."""

import asyncio

import pytest

from tests.tools.mcp.test_mcp_resource_subscriptions.support import (
    LEGACY_MOCK,
    MODERN_MOCK,
    URI,
    connected,
    methods_received,
    routes,
    set_resource,
    store_route,
    subscribed,
    subscription_loop,
)
from tests.waiting import async_wait_until
from tools.mcp import resource_subscriptions as subs


@pytest.mark.parametrize("mock,modern", [(LEGACY_MOCK, False), (MODERN_MOCK, True)], ids=["2025", "2026"])
def test_an_update_is_forwarded_with_fresh_content(store, posted, mock, modern):
    route_name = store_route("mock", URI)

    async def scenario():
        async with connected(mock, modern=modern) as server, subscription_loop(server):
            assert subs.server_supports_subscribe(server)
            assert subs.is_modern_session(server.session) is modern
            await async_wait_until(lambda: subscribed(server), timeout=10)
            await asyncio.to_thread(set_resource, URI, "v2")
            await async_wait_until(lambda: posted, timeout=10)

    asyncio.run(scenario())
    (name, payload), = posted
    assert name == route_name and payload["subscribed_uri"] == URI
    assert "v2" in payload["data"]  # re-read after the notification, which carries no content
    if not modern:
        assert "resources/subscribe" in methods_received(store.log)


def test_2025_route_removal_unsubscribes(store, home):
    route_name = store_route("mock", URI)

    async def scenario():
        async with connected(LEGACY_MOCK, modern=False) as server, subscription_loop(server):
            await async_wait_until(lambda: subscribed(server), timeout=10)
            existing = routes(home)[route_name]
            await asyncio.to_thread(subs._replace_route, route_name, None, existing)  # another process unsubscribed
            await async_wait_until(lambda: "resources/unsubscribe" in methods_received(store.log), timeout=10)
            await async_wait_until(lambda: not subscribed(server), timeout=5)

    asyncio.run(scenario())


def test_list_resource_templates_renders_templates(store):
    from tools.mcp.connection import _paginate_full_list
    from tools.mcp.handlers import _render_resource_template_list

    async def scenario():
        async with connected(LEGACY_MOCK, modern=False) as server:
            return await _paginate_full_list(server.session.list_resource_templates, "resource_templates", "mock")

    assert _render_resource_template_list(asyncio.run(scenario()), "mock") == {
        "resourceTemplates": [{"uriTemplate": "mock://docs/{name}", "name": "doc",
                               "description": "A mock document by name", "mimeType": "text/markdown"}]}
