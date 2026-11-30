"""Shared plumbing for the MCP subscription clients that deliver through dynamic webhook routes:
the ``events/*`` extension (``tools.mcp.events``) and resource subscriptions
(``tools.mcp.resource_subscriptions``).

Both store each subscription as a route in ``webhook_subscriptions.json`` carrying a client block
(``mcp_event`` / ``mcp_resource``), gate subscribing on the user's approval, wake their per-session
loops when a subscription changes in this process; their tools are built by
``tools.mcp.handlers._make_utility_handler`` with its ``validate`` and ``gate`` hooks.
"""

import asyncio
import contextlib
import base64
import bisect
import hashlib
import json
import logging
import re
import secrets
import unicodedata
from typing import Any, Optional

from approval import prompt as _approval_prompt
from hermes_cli import webhook as _webhook
from tools.registry import tool_error
from utils.text import strip_tool_metadata_text

logger = logging.getLogger("tools.mcp.client")

ROUTE_SLUG_RE = re.compile(r"[^a-z0-9_-]+")
# The approval prompt shows the instructions in full, so they are bounded.
MAX_INSTRUCTIONS_CHARS = 2000


def slug(name: str, limit: int) -> str:
    """*name* lowercased, each run of characters outside ``[a-z0-9_-]`` turned into one ``-``, outer
    dashes stripped, cut to *limit*; may be empty. Route names hold it, so it must never change."""
    return ROUTE_SLUG_RE.sub("-", name.lower()).strip("-")[:limit]


def route_name(prefix: str, server_name: str, identity: Any) -> str:
    """``<prefix>-<server slug>-<12 hex>``: stable for one (server, identity), safe as a URL path."""
    digest = hashlib.sha256(json.dumps([server_name, *identity], sort_keys=True).encode()).hexdigest()
    return f"{prefix}-{slug(server_name, 32)}-{digest[:12]}"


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
# the braille blank, the Khmer inherent vowels, and the plane-14 tag block. And combining marks
# that draw nothing of their own, so they can carry hidden data on any visible character (quad2
# QS-S2): the musical symbol combining marks (tremolo, staccato, accent, ornament and Kievan marks
# U+1D167-1D169, U+1D17B-1D182, U+1D185-1D18B, U+1D1AA-1D1AD), which render only in music fonts.
# Every Default_Ignorable_Code_Point combining mark (CGJ, Khmer inherent vowels, the variation
# selectors) is already listed above.
_INVISIBLE_RANGES = ((0x034F, 0x034F), (0x115F, 0x1160), (0x17B4, 0x17B5), (0x180B, 0x180F),
                     (0x2800, 0x2800), (0x3164, 0x3164), (0xFE00, 0xFE0F), (0xFFA0, 0xFFA0),
                     (0x1D167, 0x1D169), (0x1D17B, 0x1D182), (0x1D185, 0x1D18B), (0x1D1AA, 0x1D1AD),
                     (0xE0000, 0xE007F), (0xE0100, 0xE01EF))
# How many combining marks one visible character may carry: eight covers NFD-decomposed Latin and
# Vietnamese accents, Hebrew points with cantillation, and Indic and Tibetan stacks (quad N1); the
# rest of a longer run (Zalgo text) is treated as invisible.
MAX_COMBINING_MARKS = 8
# VS15 / VS16 pick an emoji's text or emoji presentation. Directly after one (``_presents``) they are
# visible text, not hidden: anywhere else (leading, stacked, after a letter, a non-emoji symbol or
# a hidden character) they stay invisible (quad F8, quad2 QS-S1).
_PRESENTATION_SELECTORS = frozenset("\ufe0e\ufe0f")
# The keycap bases: Emoji=Yes, but a selector after one is visible only as part of a keycap
# sequence (base, VS16, U+20E3 COMBINING ENCLOSING KEYCAP).
_KEYCAP_BASES = frozenset("#*0123456789")
_KEYCAP = "\u20e3"
# Every Emoji=Yes code point but the keycap bases, as (first, last) ranges: generated once from
# Unicode emoji-data.txt for Emoji 15.1 (2023-02-01), the newest copy available offline here, so
# the 2024 Emoji 16.0 additions are missing (a selector after one of those is hidden: fails closed).
# To regenerate from a newer emoji-data.txt (https://www.unicode.org/Public/<version>/ucd/emoji/):
# take every line whose property field is exactly ``Emoji`` (not Emoji_Presentation and the rest),
# expand its ``XXXX`` or ``XXXX..YYYY`` code points, drop the keycap bases (``#*0-9``), sort, and
# merge consecutive code points into (first, last) pairs; then update the version above. The
# invariants are pinned by test_the_emoji_table_keeps_its_invariants.
_EMOJI_RANGES = (
    (0x00A9, 0x00A9), (0x00AE, 0x00AE), (0x203C, 0x203C), (0x2049, 0x2049), (0x2122, 0x2122),
    (0x2139, 0x2139), (0x2194, 0x2199), (0x21A9, 0x21AA), (0x231A, 0x231B), (0x2328, 0x2328),
    (0x23CF, 0x23CF), (0x23E9, 0x23F3), (0x23F8, 0x23FA), (0x24C2, 0x24C2), (0x25AA, 0x25AB),
    (0x25B6, 0x25B6), (0x25C0, 0x25C0), (0x25FB, 0x25FE), (0x2600, 0x2604), (0x260E, 0x260E),
    (0x2611, 0x2611), (0x2614, 0x2615), (0x2618, 0x2618), (0x261D, 0x261D), (0x2620, 0x2620),
    (0x2622, 0x2623), (0x2626, 0x2626), (0x262A, 0x262A), (0x262E, 0x262F), (0x2638, 0x263A),
    (0x2640, 0x2640), (0x2642, 0x2642), (0x2648, 0x2653), (0x265F, 0x2660), (0x2663, 0x2663),
    (0x2665, 0x2666), (0x2668, 0x2668), (0x267B, 0x267B), (0x267E, 0x267F), (0x2692, 0x2697),
    (0x2699, 0x2699), (0x269B, 0x269C), (0x26A0, 0x26A1), (0x26A7, 0x26A7), (0x26AA, 0x26AB),
    (0x26B0, 0x26B1), (0x26BD, 0x26BE), (0x26C4, 0x26C5), (0x26C8, 0x26C8), (0x26CE, 0x26CF),
    (0x26D1, 0x26D1), (0x26D3, 0x26D4), (0x26E9, 0x26EA), (0x26F0, 0x26F5), (0x26F7, 0x26FA),
    (0x26FD, 0x26FD), (0x2702, 0x2702), (0x2705, 0x2705), (0x2708, 0x270D), (0x270F, 0x270F),
    (0x2712, 0x2712), (0x2714, 0x2714), (0x2716, 0x2716), (0x271D, 0x271D), (0x2721, 0x2721),
    (0x2728, 0x2728), (0x2733, 0x2734), (0x2744, 0x2744), (0x2747, 0x2747), (0x274C, 0x274C),
    (0x274E, 0x274E), (0x2753, 0x2755), (0x2757, 0x2757), (0x2763, 0x2764), (0x2795, 0x2797),
    (0x27A1, 0x27A1), (0x27B0, 0x27B0), (0x27BF, 0x27BF), (0x2934, 0x2935), (0x2B05, 0x2B07),
    (0x2B1B, 0x2B1C), (0x2B50, 0x2B50), (0x2B55, 0x2B55), (0x3030, 0x3030), (0x303D, 0x303D),
    (0x3297, 0x3297), (0x3299, 0x3299), (0x1F004, 0x1F004), (0x1F0CF, 0x1F0CF), (0x1F170, 0x1F171),
    (0x1F17E, 0x1F17F), (0x1F18E, 0x1F18E), (0x1F191, 0x1F19A), (0x1F1E6, 0x1F1FF), (0x1F201, 0x1F202),
    (0x1F21A, 0x1F21A), (0x1F22F, 0x1F22F), (0x1F232, 0x1F23A), (0x1F250, 0x1F251), (0x1F300, 0x1F321),
    (0x1F324, 0x1F393), (0x1F396, 0x1F397), (0x1F399, 0x1F39B), (0x1F39E, 0x1F3F0), (0x1F3F3, 0x1F3F5),
    (0x1F3F7, 0x1F4FD), (0x1F4FF, 0x1F53D), (0x1F549, 0x1F54E), (0x1F550, 0x1F567), (0x1F56F, 0x1F570),
    (0x1F573, 0x1F57A), (0x1F587, 0x1F587), (0x1F58A, 0x1F58D), (0x1F590, 0x1F590), (0x1F595, 0x1F596),
    (0x1F5A4, 0x1F5A5), (0x1F5A8, 0x1F5A8), (0x1F5B1, 0x1F5B2), (0x1F5BC, 0x1F5BC), (0x1F5C2, 0x1F5C4),
    (0x1F5D1, 0x1F5D3), (0x1F5DC, 0x1F5DE), (0x1F5E1, 0x1F5E1), (0x1F5E3, 0x1F5E3), (0x1F5E8, 0x1F5E8),
    (0x1F5EF, 0x1F5EF), (0x1F5F3, 0x1F5F3), (0x1F5FA, 0x1F64F), (0x1F680, 0x1F6C5), (0x1F6CB, 0x1F6D2),
    (0x1F6D5, 0x1F6D7), (0x1F6DC, 0x1F6E5), (0x1F6E9, 0x1F6E9), (0x1F6EB, 0x1F6EC), (0x1F6F0, 0x1F6F0),
    (0x1F6F3, 0x1F6FC), (0x1F7E0, 0x1F7EB), (0x1F7F0, 0x1F7F0), (0x1F90C, 0x1F93A), (0x1F93C, 0x1F945),
    (0x1F947, 0x1F9FF), (0x1FA70, 0x1FA7C), (0x1FA80, 0x1FA88), (0x1FA90, 0x1FABD), (0x1FABF, 0x1FAC5),
    (0x1FACE, 0x1FADB), (0x1FAE0, 0x1FAE8), (0x1FAF0, 0x1FAF8),
)
_EMOJI_STARTS = tuple(first for first, _ in _EMOJI_RANGES)


def _is_emoji(ch: str) -> bool:
    """Whether *ch* is an emoji (Unicode ``Emoji=Yes``) other than a keycap base."""
    at = bisect.bisect_right(_EMOJI_STARTS, ord(ch)) - 1
    return at >= 0 and ord(ch) <= _EMOJI_RANGES[at][1]


def _presents(base: Optional[str], selector: str, following: Optional[str]) -> bool:
    """Whether *selector* (VS15/VS16) directly after the shown character *base* picks its
    presentation: *base* is an emoji, or a keycap base in a keycap sequence (VS16 then U+20E3)."""
    if base is None:
        return False
    if base in _KEYCAP_BASES:
        return selector == "\ufe0f" and following == _KEYCAP
    return _is_emoji(base)


def is_invisible(ch: str) -> bool:
    """Format characters (zero-width, bidi embedding/override/isolate, soft hyphen, BOM) and the
    ``_INVISIBLE_RANGES`` above: they render as nothing or reorder what is shown, but the model sees them."""
    if unicodedata.category(ch) == "Cf":
        return True
    code = ord(ch)
    return any(low <= code <= high for low, high in _INVISIBLE_RANGES)


def _hidden(text: str) -> list[bool]:
    """Per character of *text*: whether it is hidden. That is every ``is_invisible`` character (but a
    VS15/VS16 directly after a shown emoji or in a keycap sequence, ``_presents``), and a combining
    mark (Mn, Me) with no visible character to carry it (at the start, or after a space, control or
    invisible character) or past the first ``MAX_COMBINING_MARKS`` on one character. A hidden
    character carries no selector after it (quad2 QT-T4)."""
    flags, carried, run, previous = [], False, 0, None
    for at, ch in enumerate(text):
        before, previous = previous, ch
        if ch in _PRESENTATION_SELECTORS and _presents(before, ch, text[at + 1] if at + 1 < len(text) else None):
            flags.append(False)
            continue
        if is_invisible(ch):
            flags.append(True)
            previous = None
            continue
        category = unicodedata.category(ch)
        if category in ("Mn", "Me"):
            run += 1
            hidden = not carried or run > MAX_COMBINING_MARKS
            flags.append(hidden)
            if hidden:
                previous = None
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


class Waker:
    """One loop's registration with ``Wakers``: ``clear()`` before a pass, then ``await sleep(delay)``
    returns after *delay* or at once when ``Wakers.wake`` was called since the clear. ``close()`` (or
    leaving the ``with`` block) unregisters it."""

    def __init__(self, wakers: "Wakers", server_name: str):
        self.loop, self.event = asyncio.get_running_loop(), asyncio.Event()
        self._wakers, self._server_name = wakers, server_name

    def clear(self) -> None:
        self.event.clear()

    async def sleep(self, delay: float) -> None:
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self.event.wait(), timeout=delay)
        self.event.clear()

    def close(self) -> None:
        self._wakers.unregister(self._server_name, self)

    def __enter__(self) -> "Waker":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class Wakers:
    """Per-server wake-up events for loops running on (possibly different) event loops, so a
    subscription made in this process is acted on at once instead of after the loop's sleep."""

    def __init__(self):
        self._by_server: dict[str, set[Waker]] = {}

    def register(self, server_name: str) -> Waker:
        waker = Waker(self, server_name)
        self._by_server.setdefault(server_name, set()).add(waker)
        return waker

    def unregister(self, server_name: str, waker: Waker) -> None:
        wakers = self._by_server.get(server_name)
        if wakers is not None:
            wakers.discard(waker)
            if not wakers:
                self._by_server.pop(server_name, None)

    def wake(self, server_name: str) -> None:
        for waker in list(self._by_server.get(server_name, ())):
            waker.loop.call_soon_threadsafe(waker.event.set)
