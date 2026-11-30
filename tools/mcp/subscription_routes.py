"""Shared plumbing for the MCP subscription clients that deliver through dynamic webhook routes:
the ``events/*`` extension (``tools.mcp.events``) and resource subscriptions
(``tools.mcp.resource_subscriptions``).

Both store each subscription as a route in ``webhook_subscriptions.json`` carrying a client block
(``mcp_event`` / ``mcp_resource``), gate subscribing on the user's approval, wake their per-session
loops when a subscription changes in this process, and expose their tools through the same handler
shape.
"""

import asyncio
import base64
import hashlib
import json
import logging
import re
import secrets
import unicodedata
from functools import partial
from typing import Any, Awaitable, Callable, Optional

from approval import prompt as _approval_prompt
from hermes_cli import webhook as _webhook
from tools.mcp.errors import _TOOL_CALL_STATUSES
from tools.mcp.models import _check_call_admission
from tools.registry import tool_error
from utils.text import strip_tool_metadata_text

logger = logging.getLogger("tools.mcp.client")

ROUTE_SLUG_RE = re.compile(r"[^a-z0-9_-]+")
# The approval prompt shows the instructions in full, so they are bounded.
MAX_INSTRUCTIONS_CHARS = 2000


def route_name(prefix: str, server_name: str, identity: Any) -> str:
    """``<prefix>-<server slug>-<12 hex>``: stable for one (server, identity), safe as a URL path."""
    digest = hashlib.sha256(json.dumps([server_name, *identity], sort_keys=True).encode()).hexdigest()
    return f"{prefix}-{ROUTE_SLUG_RE.sub('-', server_name.lower()).strip('-')[:32]}-{digest[:12]}"


def new_secret() -> str:
    """Standard Webhooks symmetric secret: ``whsec_`` + base64 of 32 CSPRNG bytes."""
    return "whsec_" + base64.b64encode(secrets.token_bytes(32)).decode()


def server_routes(subscriptions: dict, server_name: str, block_key: str) -> dict[str, dict]:
    """The routes in *subscriptions* whose *block_key* block belongs to *server_name*."""
    return {name: route for name, route in subscriptions.items()
            if isinstance(route, dict) and isinstance(route.get(block_key), dict)
            and route[block_key].get("server") == server_name}


def load_routes(server_name: str, block_key: str) -> dict[str, dict]:
    return server_routes(_webhook._load_subscriptions(), server_name, block_key)


# Short single-line fields the approval prompt shows: a long or multi-line value could push the
# "sends its result to ..." disclosure out of view or forge a second one.
MAX_FIELD_CHARS = {"deliver": 64, "deliver_chat_id": 256}


# Characters that render as nothing (or as blank space) whatever surrounds them, beyond the Cf
# category: the combining grapheme joiner, variation selectors (FE00-FE0F and the plane-14
# supplement, the known smuggling channel), Mongolian free variation selectors, the Hangul fillers,
# the braille blank, the Khmer inherent vowels, and the plane-14 tag block.
_INVISIBLE_RANGES = ((0x034F, 0x034F), (0x115F, 0x1160), (0x17B4, 0x17B5), (0x180B, 0x180F),
                     (0x2800, 0x2800), (0x3164, 0x3164), (0xFE00, 0xFE0F), (0xFFA0, 0xFFA0),
                     (0xE0000, 0xE007F), (0xE0100, 0xE01EF))
# How many combining marks one visible character may carry (two covers NFD-decomposed Latin and
# Vietnamese accents); the rest of a longer run is treated as invisible.
MAX_COMBINING_MARKS = 2


def is_invisible(ch: str) -> bool:
    """Format characters (zero-width, bidi embedding/override/isolate, soft hyphen, BOM) and the
    ``_INVISIBLE_RANGES`` above: they render as nothing or reorder what is shown, but the model sees them."""
    if unicodedata.category(ch) == "Cf":
        return True
    code = ord(ch)
    return any(low <= code <= high for low, high in _INVISIBLE_RANGES)


def _hidden(text: str) -> list[bool]:
    """Per character of *text*: whether it is hidden. That is every ``is_invisible`` character, and a
    combining mark (Mn, Me) with no visible character to carry it (at the start, or after a space,
    control or invisible character) or past the first ``MAX_COMBINING_MARKS`` on one character."""
    flags, carried, run = [], False, 0
    for ch in text:
        if is_invisible(ch):
            flags.append(True)
            continue
        category = unicodedata.category(ch)
        if category in ("Mn", "Me"):
            run += 1
            flags.append(not carried or run > MAX_COMBINING_MARKS)
            continue
        carried, run = category[0] not in "CZ", 0
        flags.append(False)
    return flags


def has_invisible(text: str) -> bool:
    """True when *text* holds a hidden character (``_hidden``): refused in what the user approves."""
    return any(_hidden(text))


def strip_invisible(text: str) -> str:
    """*text* without hidden characters (``_hidden``), for server-sent text we can't refuse."""
    text = strip_tool_metadata_text(text)
    return "".join(ch for ch, hidden in zip(text, _hidden(text)) if not hidden)


def visible(text: str) -> str:
    """*text* for a prompt the user approves: every non-printable or hidden (``_hidden``) character
    escaped the way ``repr`` writes it, so what the user reads is what is approved."""
    return "".join(ch.encode("unicode_escape").decode("ascii") if hidden or not ch.isprintable() else ch
                   for ch, hidden in zip(text, _hidden(text)))


def code_span(text: str) -> str:
    """*text* as a Markdown code span its own backticks can't close."""
    longest = max((len(m) for m in re.findall(r"`+", text)), default=0)
    fence = "`" * (longest + 1)
    pad = " " if text.startswith("`") or text.endswith("`") else ""
    return f"{fence}{pad}{text}{pad}{fence}"


def subscribe_args_error(args: dict) -> Optional[str]:
    """Validation of the delivery arguments both subscribe tools take, run before the user is asked.
    ``deliver`` and ``deliver_chat_id`` are short and single-line, with no control or invisible
    characters; ``instructions`` may span lines but carries no other control or invisible characters.
    Invisible means ``has_invisible``: the listed invisible characters, and stray or stacked combining marks."""
    instructions = args.get("instructions")
    if instructions is not None and not isinstance(instructions, str):
        return "'instructions' must be a string"
    if isinstance(instructions, str):
        if len(instructions) > MAX_INSTRUCTIONS_CHARS:
            return f"'instructions' is limited to {MAX_INSTRUCTIONS_CHARS} characters"
        if has_invisible(instructions) or any(unicodedata.category(ch) == "Cc" and ch not in "\n\t"
                                              for ch in instructions):
            return "'instructions' must not contain control or invisible characters (line breaks and tabs are fine)"
    for key, limit in MAX_FIELD_CHARS.items():
        value = args.get(key)
        if value is None:
            continue
        if not isinstance(value, str):
            return f"'{key}' must be a string"
        if len(value) > limit:
            return f"'{key}' is limited to {limit} characters"
        if has_invisible(value) or any(unicodedata.category(ch) in ("Cc", "Zl", "Zp") for ch in value):
            return f"'{key}' must not contain control, line-break or invisible characters"
    return None


def deliver_target(args: dict) -> str:
    """How the approval prompt names where each run's result goes; the chat, when there is one, is
    named last in the prompt (``consent_error(deliver_chat_id=...)``)."""
    deliver = visible(args.get("deliver") or "log")
    return f"'{deliver}' (the chat named at the end)" if args.get("deliver_chat_id") else f"'{deliver}'"


def consent_error(*, question: str, detail: str, surface: str, title: str, what: str,
                  deliver_chat_id: Optional[str] = None) -> Optional[str]:
    """Ask the user to approve a standing trigger for unattended runs, every time and fail closed.
    None when approved; otherwise the tool error to return. *what* names the subscription kind.
    *deliver_chat_id* ends the question, in a code span, so nothing after it can pass for part of it."""
    if deliver_chat_id:
        question = f"{question} Chat: {code_span(visible(deliver_chat_id))}"
    try:
        answer = _approval_prompt.request_elicitation_consent(question, detail, surface=surface, title=title)
    except Exception as exc:
        logger.error("MCP %s: approval check failed for %s: %s", what, surface, exc, exc_info=True)
        return tool_error(f"The {what} was blocked: the approval system was unavailable.")
    if answer == "accept":
        return None
    return tool_error(f"The user did not approve this {what}. Do not retry without explicit user direction.")


class Wakers:
    """Per-server wake-up events for loops running on (possibly different) event loops, so a
    subscription made in this process is acted on at once instead of after the loop's sleep."""

    def __init__(self):
        self._by_server: dict[str, set[tuple[asyncio.AbstractEventLoop, asyncio.Event]]] = {}

    def register(self, server_name: str) -> tuple[asyncio.AbstractEventLoop, asyncio.Event]:
        waker = (asyncio.get_running_loop(), asyncio.Event())
        self._by_server.setdefault(server_name, set()).add(waker)
        return waker

    def unregister(self, server_name: str, waker) -> None:
        wakers = self._by_server.get(server_name)
        if wakers is not None:
            wakers.discard(waker)
            if not wakers:
                self._by_server.pop(server_name, None)

    def wake(self, server_name: str) -> None:
        for loop, event in list(self._by_server.get(server_name, ())):
            loop.call_soon_threadsafe(event.set)


def make_subscription_tool(op: str, label: str, call: Callable[[Any, dict], Awaitable[Any]], *,
                           validate: Callable[[dict], Optional[str]],
                           gate: Optional[Callable[[str, Any, dict], Optional[str]]] = None):
    """``(server_name, tool_timeout) -> handler`` for one subscription tool, like
    ``tools.mcp.handlers._make_utility_handler``: *validate* (an error message or None) and *gate*
    (setup checks and the approval; a tool error or None) run before any transport work, then
    ``call(server, args)`` runs on the MCP loop and its result is returned as JSON. *call* takes the
    session's request lock itself, around the requests it sends."""
    def _factory(server_name: str, tool_timeout: float):
        def _handler(args: dict, **kwargs) -> str:
            # manager -> connection -> events -> here, and handlers -> events -> here.
            from tools.mcp import handlers as _handlers  # health: allow PLC0415 -- avoid handlers<->events cycle
            from tools.mcp import manager as _manager  # health: allow PLC0415 -- avoid manager<->events cycle
            server = _manager._get_connected_server_for_call(server_name)
            if not server or not server.session:
                return tool_error(f"MCP server '{server_name}' is not connected")
            if invalid := validate(args):
                return tool_error(invalid)
            if gate is not None and (refused := gate(server_name, server, args)):
                return refused

            statuses: dict = {}

            async def _call():
                statuses.clear()
                _TOOL_CALL_STATUSES.set(statuses)
                _check_call_admission(server)
                return json.dumps(await call(server, args), ensure_ascii=False)
            auth = partial(_handlers._handle_auth_error_and_retry,
                           swallowed_401=partial(_handlers._claim_tool_call_401, statuses))
            session_expired = partial(_handlers._handle_session_expired_and_retry,
                                      swallowed_404=partial(_handlers._claim_tool_call_404, statuses))
            return _handlers._dispatch(
                server_name, server, op, _call, tool_timeout, (auth, session_expired),
                lambda exc: logger.error("MCP %s/%s failed: %s", server_name, label, exc))
        return _handler
    return _factory
