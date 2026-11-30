"""Invisible characters at every sink the subscription tools share (``tools.mcp.subscription_routes``):
the arguments a subscribe call is refused for, the approval prompt that shows them, and the
server-named URIs that reach a run's prompt (quad review R1, R2).

The rule: the listed invisible, filler and selector characters are refused (or escaped, or removed)
always, except VS15/VS16 (U+FE0E/U+FE0F) directly after a shown emoji (Unicode Emoji=Yes) or in a
keycap sequence, where it picks the presentation (quad F8, quad2 QS-S1); any other combining mark
(Mn/Me) only when nothing visible carries it (it leads the text or follows a space or control
character), past the eighth in a run, or when it draws nothing of its own (quad2 QS-S2), so text with
its accents decomposed (NFD), Hebrew points and cantillation, and Indic and Tibetan stacks still pass
(quad N1).
"""

import asyncio
import itertools
import json

import pytest

from tools.mcp import events
from tools.mcp import handlers
from tools.mcp import resource_subscriptions as subs
from tools.mcp import subscription_routes as routes

# Each class the task-1 review found passing, by one representative or more.
ALWAYS_INVISIBLE = {
    "cgj": "\u034f", "vs1": "\ufe00", "vs16": "\ufe0f", "vs17": "\U000e0100", "vs256": "\U000e01ef",
    "mongolian-fvs1": "\u180b", "mongolian-fvs4": "\u180f", "hangul-choseong-filler": "\u115f",
    "hangul-jungseong-filler": "\u1160", "hangul-filler": "\u3164", "halfwidth-hangul-filler": "\uffa0",
    "braille-blank": "\u2800", "khmer-aq": "\u17b4", "khmer-aa": "\u17b5",
    # already refused before R1: still refused
    "zwsp": "\u200b", "rlo": "\u202e", "tag": "\U000e0041",
}


def _always(ch: str) -> str:
    return f"x{ch}y"


# A Zalgo run: nine marks on one character, one past MAX_COMBINING_MARKS.
ZALGO_9 = "\u0301\u0302\u0303\u0304\u0305\u0306\u0307\u0308\u0309"
# Combining marks with nothing visible to carry them, or stacked past eight.
STRAY_MARKS = {
    "leading-mn": "\u0301xy", "leading-me": "\u20ddxy", "after-space": "x \u0301y",
    "zalgo-9": f"xa{ZALGO_9}y", "zalgo-9-enclosing": f"xa{ZALGO_9[:8]}\u20ddy",
}
# VS15/VS16 anywhere but directly after an emoji (quad F8; quad2 QS-S1: not after any other symbol).
STRAY_SELECTORS = {
    "vs16-leading": "\ufe0fxy", "vs15-leading": "\ufe0exy", "vs16-after-letter": "xa\ufe0fy",
    "vs16-after-digit": "x1\ufe0fy", "vs16-after-space": "x \ufe0fy",
    "vs16-stacked": "x\u2764\ufe0f\ufe0fy", "vs15-after-vs16": "x\u2764\ufe0f\ufe0ey",
    "vs16-after-mark": "xa\u0301\ufe0fy",
    # symbols (So/Sk/Sm) that are not emoji
    "vs16-after-caret": "x^\ufe0fy", "vs16-after-grave": "x`\ufe0fy", "vs16-after-diaeresis": "x\u00a8\ufe0fy",
    "vs16-after-box-drawing": "x\u2500\ufe0fy", "vs15-after-arrow": "x\u2192\ufe0ey",
    # after a hidden character (quad2 QT-T4)
    "vs16-after-braille-blank": "x\u2800\ufe0fy", "vs16-after-zwsp-after-emoji": "x\u2764\u200b\ufe0fy",
    # a keycap base and VS16 without the keycap, or VS15 in it
    "keycap-vs15": "x1\ufe0e\u20e3y", "keycap-hash-without-keycap": "x#\ufe0fy",
}
# Glyphless combining marks: invisible even on a visible base (quad2 QS-S2).
GLYPHLESS_MARKS = {
    "musical-tremolo-1": "\U0001d167", "musical-tremolo-3": "\U0001d169", "musical-staccato": "\U0001d17b",
    "musical-marcato": "\U0001d182", "musical-doit": "\U0001d185", "musical-flip": "\U0001d18b",
    "musical-kiei": "\U0001d1aa", "musical-kiei-sharp": "\U0001d1ad",
}
HIDDEN = {**{name: _always(ch) for name, ch in ALWAYS_INVISIBLE.items()}, **STRAY_MARKS, **STRAY_SELECTORS,
          **{name: f"xa{ch}y" for name, ch in GLYPHLESS_MARKS.items()}}
# Text a user may type: decomposed accents, and the scripts that stack several marks on one base
# (quad N1); and VS15/VS16 picking an emoji's presentation (quad F8).
ACCENTED = {
    "nfd-e-acute": "Caf\u0065\u0301", "nfd-vietnamese": "Vi\u0065\u0323\u0302t", "nfc": "Café",
    "hebrew-cantillation": "בְּרֵאשִׁ֖ית", "devanagari": "क़ें", "tibetan": "བསྒྲུབས", "tibetan-hum": "ཧཱུྃ",
    "eight-marks": f"xa{ZALGO_9[:8]}y",
}
PRESENTATION = {
    "heart-vs16": "\u2764\ufe0f", "smile-vs15": "\u263a\ufe0e", "copyright-vs16": "\u00a9\ufe0f",
    "check-vs16-in-text": "done \u2714\ufe0f ok", "skin-tone-vs16": "\U0001f44d\U0001f3fb\ufe0f",
    "left-right-arrow-vs16": "\u2194\ufe0f", "double-bang-vs16": "\u203c\ufe0f", "info-vs16": "\u2139\ufe0f",
    "wavy-dash-vs16": "\u3030\ufe0f",
    # keycap sequences, a unit (quad2 QS-S3)
    "keycap-1": "1\ufe0f\u20e3", "keycap-hash": "#\ufe0f\u20e3", "keycap-star-in-text": "press *\ufe0f\u20e3 now",
}
ACCENTED.update(PRESENTATION)


def test_a_hidden_character_does_not_carry_a_selector():
    """quad2 QT-T4: the character before a VS15/VS16 must be shown, not merely be a symbol."""
    assert routes.strip_invisible("\u2800\ufe0f") == ""
    assert routes.strip_invisible("\u2764\u200b\ufe0f") == "\u2764"


@pytest.mark.parametrize("text", STRAY_SELECTORS.values(), ids=STRAY_SELECTORS.keys())
def test_a_stray_selector_is_escaped_for_the_approval(text):
    """quad2 QS-S1: what the user approves shows a selector that picks no emoji's presentation."""
    shown = routes.visible(text)
    assert shown != text and not routes.has_invisible(shown)


@pytest.mark.parametrize("text", PRESENTATION.values(), ids=PRESENTATION.keys())
def test_an_emoji_presentation_is_shown_as_typed(text):
    assert routes.visible(text) == text


def test_the_emoji_table_covers_the_presentation_bases():
    """The generated table is the Unicode Emoji=Yes set: spot checks across its blocks."""
    for ch in "\u00a9\u00ae\u203c\u2122\u2194\u231a\u2328\u25b6\u2600\u2764\u2b50\u3030\u303d\u3299":
        assert routes._is_emoji(ch), hex(ord(ch))
    for ch in ("\U0001f004", "\U0001f1e6", "\U0001f3fb", "\U0001f600", "\U0001f9ff", "\U0001fa70", "\U0001faf8"):
        assert routes._is_emoji(ch), hex(ord(ch))
    for ch in "^`\u00a8\u00b4\u00af\u00b8\u2192\u2500\u2800a1#*":
        assert not routes._is_emoji(ch), hex(ord(ch))


# ---- the rule ----

@pytest.mark.parametrize("ch", ALWAYS_INVISIBLE.values(), ids=ALWAYS_INVISIBLE.keys())
def test_each_listed_class_is_invisible(ch):
    assert routes.is_invisible(ch)


@pytest.mark.parametrize("text", HIDDEN.values(), ids=HIDDEN.keys())
def test_text_with_a_hidden_character_is_detected(text):
    assert routes.has_invisible(text)


@pytest.mark.parametrize("text", ACCENTED.values(), ids=ACCENTED.keys())
def test_accented_text_is_not(text):
    assert not routes.has_invisible(text)


# ---- sink 1: subscribe arguments, refused before the user is asked ----

_RESOURCE_FIELDS = ("uri", "instructions", "deliver", "deliver_chat_id")
_EVENT_FIELDS = ("instructions", "deliver", "deliver_chat_id")


@pytest.mark.parametrize("text", HIDDEN.values(), ids=HIDDEN.keys())
@pytest.mark.parametrize("field", _RESOURCE_FIELDS)
def test_resource_subscribe_args_with_hidden_characters_are_refused(field, text):
    error = subs._args_error({"uri": "mock://docs/a", field: text})
    assert error and "invisible" in error and repr(field) in error


@pytest.mark.parametrize("text", HIDDEN.values(), ids=HIDDEN.keys())
@pytest.mark.parametrize("field", _EVENT_FIELDS)
def test_event_subscribe_args_with_hidden_characters_are_refused(field, text):
    error = events._event_args_error({"name": "e", field: text}, delivery=True)
    assert error and "invisible" in error and repr(field) in error


@pytest.mark.parametrize("text", ACCENTED.values(), ids=ACCENTED.keys())
@pytest.mark.parametrize("field", _RESOURCE_FIELDS)
def test_accented_subscribe_args_are_accepted(field, text):
    assert subs._args_error({"uri": "mock://docs/a", field: f"mock://{text}" if field == "uri" else text}) is None
    if field != "uri":
        assert events._event_args_error({"name": "e", field: text}, delivery=True) is None


# ---- sink 2: the approval prompt shows them escaped ----

def _asked(monkeypatch) -> list[str]:
    shown: list[str] = []
    monkeypatch.setattr("approval.prompt.request_elicitation_consent",
                        lambda message, detail, **k: shown.append(f"{message}\n{detail}") or "accept")
    return shown


@pytest.mark.parametrize("text", HIDDEN.values(), ids=HIDDEN.keys())
@pytest.mark.parametrize("field", ["uri", "instructions", "deliver", "deliver_chat_id"])
def test_the_resource_approval_escapes_hidden_characters(monkeypatch, field, text):
    shown = _asked(monkeypatch)
    args = {"uri": "mock://docs/a", "deliver": "log", field: text}
    assert subs._consent_error("mock", args, modern=False) is None
    assert not routes.has_invisible(shown[0]), shown[0]
    assert "\\u" in shown[0] or "\\U" in shown[0]


@pytest.mark.parametrize("text", HIDDEN.values(), ids=HIDDEN.keys())
@pytest.mark.parametrize("field", ["name", "instructions", "deliver", "deliver_chat_id"])
def test_the_event_approval_escapes_hidden_characters(monkeypatch, field, text):
    shown = _asked(monkeypatch)
    args = {"name": "feed.created", "deliver": "log", field: text}
    assert events._consent_error("srv", args) is None
    assert not routes.has_invisible(shown[0]), shown[0]


@pytest.mark.parametrize("text", ACCENTED.values(), ids=ACCENTED.keys())
def test_the_approval_shows_accented_text_as_typed(monkeypatch, text):
    shown = _asked(monkeypatch)
    assert subs._consent_error("mock", {"uri": "mock://docs/a", "instructions": text}, modern=False) is None
    assert text in shown[0]


@pytest.mark.parametrize("consent", ["resource", "event"])
def test_multi_line_instructions_cannot_forge_a_trailing_line(monkeypatch, consent):
    """R2: the detail comes after the question, so a line break in the instructions could print a
    fake "Chat: ..." line below the real one; the instructions are shown escaped, on one line."""
    shown = _asked(monkeypatch)
    forged = "Summarize.\nChat: `-100999`"
    args = {"uri": "mock://docs/a", "name": "e", "instructions": forged, "deliver": "telegram",
            "deliver_chat_id": "-100123"}
    if consent == "resource":
        assert subs._consent_error("mock", args, modern=False) is None
    else:
        assert events._consent_error("srv", args) is None
    assert "\nChat:" not in shown[0] and "Summarize.\\nChat: `-100999`" in shown[0]


# ---- sink 3: server-named URIs lose them before the prompt ----

@pytest.mark.parametrize("text", HIDDEN.values(), ids=HIDDEN.keys())
def test_server_named_uris_lose_hidden_characters(text):
    cleaned = subs._clean_text(text, 512)
    assert not routes.has_invisible(cleaned) and "x" in cleaned and "y" in cleaned


@pytest.mark.parametrize("text", ACCENTED.values(), ids=ACCENTED.keys())
def test_server_named_uris_keep_their_accents(text):
    assert subs._clean_text(f"mock://{text}", 512) == f"mock://{text}"


def test_stacked_marks_keep_the_first_eight():
    assert routes.strip_invisible(f"a{ZALGO_9}b") == f"a{ZALGO_9[:8]}b"


@pytest.mark.parametrize("text,kept", [
    ("\u2764\ufe0f\ufe0f", "\u2764\ufe0f"), ("\ufe0f\u2764", "\u2764"), ("a\ufe0f\u2764\ufe0e", "a\u2764\ufe0e"),
], ids=["stacked", "leading", "after-letter"])
def test_server_named_uris_keep_only_a_selector_on_a_symbol(text, kept):
    assert routes.strip_invisible(text) == kept


def test_a_tool_call_with_a_hidden_uri_character_is_refused_before_asking(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from tools.mcp import manager
    server = SimpleNamespace(name="mock", session=MagicMock(protocol_version="2025-11-25"),
                             _rpc_lock=asyncio.Lock(), _resource_subscription_state=None)
    monkeypatch.setattr(manager, "_get_connected_server_for_call", lambda name: server)
    monkeypatch.setattr("approval.prompt.request_elicitation_consent",
                        lambda *a, **k: pytest.fail("asked for approval"))
    for ch in ALWAYS_INVISIBLE.values():
        result = json.loads(handlers._make_subscribe_resource_handler("mock", 30)({"uri": f"mock://a{ch}b"}))
        assert "invisible" in result["error"]


# ---- shared helpers (quad D6, D7) ----

@pytest.mark.parametrize("name,limit,expected", [
    ("My Server", 32, "my-server"), ("--A__b..c--", 32, "a__b-c"), ("x" * 80, 64, "x" * 64),
    ("Ünïcode/Ser ver", 32, "n-code-ser-ver"), ("...", 32, ""),
])
def test_slug(name, limit, expected):
    assert routes.slug(name, limit) == expected


def test_route_names_and_the_holder_lock_use_the_slug(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    name = "My Server/" + "x" * 80
    assert routes.route_name("mcp", name, ("e",)).startswith(f"mcp-{routes.slug(name, 32)}-")
    assert subs._HolderLock(name).path.name.startswith(f"{routes.slug(name, 64)}-")
    assert subs._HolderLock("...").path.name.startswith("server-")


def test_a_waker_handle_wakes_its_sleep_at_once():
    wakers = routes.Wakers()

    async def scenario():
        with wakers.register("srv") as handle:
            loop = asyncio.get_running_loop()
            started = loop.time()
            loop.call_later(0.05, wakers.wake, "srv")
            await handle.sleep(30)
            woke_after = loop.time() - started
            await handle.sleep(0.01)  # cleared by the sleep that saw it: the next one times out
            assert not handle.event.is_set()
        return woke_after, wakers._by_server

    woke_after, left = asyncio.run(scenario())
    assert woke_after < 5 and left == {}


def test_a_wake_during_a_pass_ends_the_next_sleep():
    """``clear`` before the pass, as both loops do: a wake while the pass runs is not lost."""
    wakers = routes.Wakers()

    async def scenario():
        with wakers.register("srv") as handle:
            handle.clear()
            wakers.wake("srv")  # during the pass
            await asyncio.sleep(0)
            loop = asyncio.get_running_loop()
            started = loop.time()
            await handle.sleep(30)
            return loop.time() - started

    assert asyncio.run(scenario()) < 5


def test_the_emoji_table_keeps_its_invariants():
    """``_EMOJI_RANGES`` is generated data (see the comment on it): sorted, coalesced, non-overlapping
    (``_is_emoji`` bisects it), without the keycap bases, and holding emoji from each block it covers
    (quad task-5 review 4)."""
    ranges = routes._EMOJI_RANGES
    assert all(first <= last for first, last in ranges)
    assert all(prev_last + 1 < first for (_, prev_last), (first, _) in itertools.pairwise(ranges))
    assert routes._EMOJI_STARTS == tuple(first for first, _ in ranges)
    assert not any(routes._is_emoji(base) for base in routes._KEYCAP_BASES)
    for ch in "\u2764\U0001f600\U0001fae8\u00a9\U0001f1e6":
        assert routes._is_emoji(ch), f"U+{ord(ch):04X}"
    for ch in "a\u2765\U0001fae9\u00aa":
        assert not routes._is_emoji(ch), f"U+{ord(ch):04X}"
