"""Signed delivery to the gateway's webhook listener."""

import base64
import hashlib
import hmac
import logging
import time

import pytest

from tests.tools.mcp.test_mcp_resource_subscriptions.support import (
    BLANK_KEYS,
    Listener,
    _no_sleep,
    post,
)
from tools.mcp import resource_subscriptions as subs
from tools.mcp.subscription_routes import new_secret


def test_a_retried_delivery_keeps_its_id_and_verifies(monkeypatch):
    from gateway.platforms.webhook import _validate_svix_signature
    monkeypatch.setattr(subs.asyncio, "sleep", _no_sleep)
    secret = new_secret()
    listener = Listener(503, 202)
    try:
        assert post(monkeypatch, listener.url, secret) is True
    finally:
        listener.close()
    (first, _), (second, body) = listener.requests
    assert first["webhook-id"] == second["webhook-id"]
    assert _validate_svix_signature(body, secret, second["webhook-id"], second["webhook-timestamp"],
                                    second["webhook-signature"])


def test_a_refused_connection_is_not_retried_and_pauses_forwarding(monkeypatch):
    listener = Listener()
    url = listener.url
    listener.close()  # nothing listens on the port now
    started = time.monotonic()
    assert post(monkeypatch, url, new_secret()) is False
    assert time.monotonic() - started < 2  # no backoff sleeps
    assert subs._gateway_down_until[url] > time.monotonic()


def test_signature_verifies_with_the_webhook_adapter():
    from gateway.platforms.webhook import _validate_svix_signature
    secret, body, msg_id, ts = new_secret(), b'{"uri": "mock://docs/a"}', "mcp-res-1", str(int(time.time()))
    signature = subs._sign(secret, msg_id, ts, body)
    assert _validate_svix_signature(body, secret, msg_id, ts, signature)
    assert not _validate_svix_signature(body + b" ", secret, msg_id, ts, signature)


def test_a_raw_secret_signs_and_verifies_too():
    from gateway.platforms.webhook import _validate_svix_signature
    body, msg_id, ts = b"{}", "mcp-res-1", str(int(time.time()))
    assert _validate_svix_signature(body, "raw-shared-secret", msg_id, ts,
                                    subs._sign("raw-shared-secret", msg_id, ts, body))


@pytest.mark.parametrize("secret", BLANK_KEYS)
def test_the_signer_refuses_a_blank_or_undecodable_key(secret):
    with pytest.raises(ValueError):
        subs._sign(secret, "mcp-res-1", "1", b"{}")


@pytest.mark.parametrize("secret", BLANK_KEYS)
def test_the_validator_refuses_a_blank_or_undecodable_key(secret):
    from gateway.platforms.webhook import _validate_svix_signature
    body, msg_id, ts = b"{}", "mcp-res-1", str(int(time.time()))
    public = "v1," + base64.b64encode(hmac.new(b"", f"{msg_id}.{ts}.".encode() + body, hashlib.sha256).digest()).decode()
    assert not _validate_svix_signature(body, secret, msg_id, ts, public)


def test_signer_and_validator_share_one_implementation(monkeypatch):
    import hermes_cli.webhook
    from gateway.platforms.webhook import _validate_svix_signature
    monkeypatch.setattr(hermes_cli.webhook, "standard_webhooks_digest", lambda *a: "SHARED")
    assert subs._sign("s", "id", "1", b"") == "v1,SHARED"
    assert _validate_svix_signature(b"", "s", "id", str(int(time.time())), "v1,SHARED")


def test_a_blank_secret_fails_the_delivery_without_retrying(monkeypatch, caplog):
    listener = Listener(202)
    try:
        with caplog.at_level(logging.WARNING, logger="tools.mcp.client"):
            assert post(monkeypatch, listener.url, "whsec_") is False
    finally:
        listener.close()
    assert listener.requests == []
    assert "not retrying" in caplog.text


def test_the_loopback_post_ignores_proxy_settings(monkeypatch):
    proxy, listener = Listener(202), Listener(202)
    for var in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.setenv(var, f"http://127.0.0.1:{proxy.server.server_port}")
    for var in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(var, raising=False)
    import urllib.request
    monkeypatch.setattr(urllib.request, "_opener", None)  # urlopen's cached opener read the env earlier
    try:
        assert post(monkeypatch, listener.url, new_secret()) is True
    finally:
        proxy.close()
        listener.close()
    assert proxy.requests == [] and len(listener.requests) == 1
