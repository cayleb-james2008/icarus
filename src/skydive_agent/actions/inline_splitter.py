"""Split VLM-emitted multi-command lines into individual executable command lines.

Respects single/double quotes and backslash escapes so quoted prose such as
`say "Don't click now, press enter later"` or `type "hello world"` is never
split inside quotes.
"""
from __future__ import annotations

from .reflex_parser import REFLEX_VERBS

_PROSE_VERBS: frozenset[str] = frozenset(
    {
        "say",
        "reply",
        "answer",
        "popup",
        "speak",
        "done",
        "escalate",
        "plan",
        "open_app",
        "open_url",
    }
)

_EXTRA_REFLEX_VERBS: frozenset[str] = frozenset(
    {
        "watch_audio",
        "auto_repeat",
        "audio_capture",
        "multi_track_auto",
        "reflex_clear",
    }
)

_ACTION_VERBS: frozenset[str] = frozenset(
    {
        "click",
        "double_click",
        "right_click",
        "move",
        "drag",
        "mouse_down",
        "mouse_up",
        "scroll",
        "type",
        "press",
        "hotkey",
        "hold_key",
        "wait",
        "done",
        "say",
        "reply",
        "answer",
        "popup",
        "speak",
        "open_app",
        "open_url",
        "escalate",
        "plan",
        "noop",
        "clear",
        "click_label",
        "stroke",
        "circle",
        "ellipse",
        "pen",
        "marker",
        "label",
        "caption",
    }
    | REFLEX_VERBS
    | _EXTRA_REFLEX_VERBS
)


def _find_closing_quote(text: str, start: int) -> int:
    """Return index of the matching unescaped closing quote starting at `start`, or -1."""
    quote = text[start]
    i = start + 1
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == quote:
            return i
        i += 1
    return -1


def _next_token_lower(text: str, pos: int) -> tuple[int, str]:
    """Skip whitespace starting at `pos` and return `(token_start, token_lower)`."""
    n = len(text)
    i = pos
    while i < n and text[i].isspace():
        i += 1
    if i >= n:
        return i, ""
    j = i
    while j < n and not text[j].isspace():
        j += 1
    return i, text[i:j].lower()


def _split_one_segment(s: str) -> tuple[str, str]:
    """Return `(first_command, remainder)` for a stripped non-empty line."""
    n = len(s)
    # Extract first token
    j = 0
    while j < n and not s[j].isspace():
        j += 1
    verb = s[:j].lower()

    # For prose/string verbs and `type`: only split after a closing quote followed by
    # whitespace + known action verb. Never split unquoted prose.
    if verb in _PROSE_VERBS or verb == "type":
        arg_start = j
        while arg_start < n and s[arg_start].isspace():
            arg_start += 1
        if arg_start < n and s[arg_start] in ('"', "'"):
            close_idx = _find_closing_quote(s, arg_start)
            if close_idx != -1:
                next_pos, next_tok = _next_token_lower(s, close_idx + 1)
                if next_pos > close_idx + 1 and next_tok in _ACTION_VERBS:
                    return s[: close_idx + 1].rstrip(), s[next_pos:].strip()
        return s, ""

    # For structured action verbs (click, press, hotkey, wait, drag, etc.):
    # scan left-to-right outside quotes and split when whitespace precedes a known verb.
    in_quote: str | None = None
    i = j
    while i < n:
        ch = s[i]
        if in_quote is not None:
            if ch == "\\":
                i += 2
                continue
            if ch == in_quote:
                in_quote = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_quote = ch
            i += 1
            continue
        if ch.isspace():
            next_pos, next_tok = _next_token_lower(s, i)
            if next_tok in _ACTION_VERBS:
                head = s[:i].rstrip()
                tail = s[next_pos:].strip()
                if head and tail:
                    return head, tail
            i = next_pos
            continue
        i += 1
    return s, ""


def split_chained_commands(line: str) -> list[str]:
    """Split a single line containing chained commands into a list of individual commands."""
    s = (line or "").strip()
    if not s:
        return []
    if s.startswith("#") or s.startswith("```") or s.startswith("{"):
        return [s]
    if "<｜DSML｜" in s or "<|DSML|" in s:
        return [s]

    out: list[str] = []
    rest = s
    while rest:
        head, tail = _split_one_segment(rest)
        if head:
            out.append(head)
        if not tail or tail == rest:
            break
        rest = tail
    return out
