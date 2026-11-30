"""MCP resource subscriptions: ``resources/subscribe`` + ``notifications/resources/updated`` on
2025-era sessions, ``subscriptions/listen`` on 2026-07-28 sessions (SEP-2575), forwarded as signed
deliveries to the gateway's webhook listener.

The integration tests drive the real SDK client against the stdio mocks in ``tests/fixtures``
(``mock_mcp_resource_server.py`` speaks the 2025 era with the stdlib only;
``mock_mcp_resource_server_modern.py`` is the SDK's ``MCPServer`` with ``subscriptions/listen``).
"""
