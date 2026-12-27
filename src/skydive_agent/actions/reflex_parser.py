"""Parsing helpers for Tier 0.5 reflex commands and atomic `click_label` intents.

Kept separate from `parser.py` so command grammar extensions stay small and modular.
"""
from __future__ import annotations

import re
import shlex
from typing import Any

from ..types import ActionCommand

REFLEX_VERBS: frozenset[str] = frozenset(
    {
        "track_start",
        "track_follow",
        "hold_track",
        "track_stop",
        "watch_cue",
        "draw_path",
        "audio_match",
        "rhythm_follow",
        "pin_memory",
        "watch_audio",
        "auto_repeat",
        "audio_capture",
        "multi_track_auto",
        "reflex_clear",
    }
)

_DEICTIC_RE = re.compile(
    r"\b(?:that|this|previous|last|here|now|one|there|these|those)\b",
    re.IGNORECASE,
)


def contains_deictic_cue(text: str) -> bool:
    """Return True when speech contains a deictic reference needing onset-aligned frames."""
    return bool(text and _DEICTIC_RE.search(text))


def _unquote(s: str) -> str:
    t = s.strip()
    if len(t) >= 2 and t[0] == t[-1] and t[0] in ('"', "'"):
        return (
            t[1:-1]
            .replace('\\"', '"')
            .replace("\\'", "'")
            .replace("\\n", "\n")
            .replace("\\t", "\t")
            .replace("\\\\", "\\")
        )
    return t


def parse_reflex_command_line(line: str) -> ActionCommand | None:
    """Parse a Tier 0.5 reflex verb or atomic `click_label "target"` command line.

    Returns an `ActionCommand` with `args={"raw_line": line, ...}` for reflex verbs,
    or `verb="click_label", args={"label": target}` for atomic grounding intents.
    """
    raw = (line or "").strip()
    if not raw or raw.startswith("#"):
        return None
    parts = raw.split(None, 1)
    verb = parts[0].lower()

    if verb == "click_label":
        if len(parts) < 2:
            return None
        label = _unquote(parts[1]).strip()
        if not label:
            return None
        return ActionCommand(verb="click_label", args={"label": label}, raw=raw)

    if verb not in REFLEX_VERBS:
        return None

    args: dict[str, Any] = {"raw_line": raw}
    if len(parts) == 2:
        try:
            tokens = shlex.split(parts[1])
        except ValueError:
            tokens = parts[1].split()
        positional: list[str] = []
        for tok in tokens:
            if "=" in tok:
                k, v = tok.split("=", 1)
                args[k.strip()] = v.strip()
            else:
                positional.append(tok)
        if positional:
            args["args"] = positional
    return ActionCommand(verb=verb, args=args, raw=raw)
