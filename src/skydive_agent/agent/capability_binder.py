"""General-purpose goal-to-reflex capability binder.

Parses natural-language interaction patterns from any user goal to auto-arm safe
reflexes (e.g. selective direct-stop audio watches) and pin concise 1-line
callable reflex hints into `WorkingMemory` without task-specific branches.
"""
from __future__ import annotations

import re
from typing import Any

from ..context.working_memory import WorkingMemory

_STOP_KEY_NAMES = (
    "space", "enter", "return", "escape", "esc", "tab", "backspace",
    "up", "down", "left", "right", "shift", "ctrl", "alt",
)
_KEY_ALT = "|".join(_STOP_KEY_NAMES)

# Matches: "press space when Nova is told to stop" / "hit enter only when Aria should stop"
_SELECTIVE_STOP_RE = re.compile(
    rf"\b(?:press|hit|tap)\s+(?:the\s+)?(?P<key>{_KEY_ALT}|[a-z0-9])\b"
    r"[^.;\n]{0,60}?\bwhen\s+(?P<name>[A-Z][a-zA-Z0-9_-]{1,20})\s+(?:is\s+told|gets\s+told|should|needs|is\s+asked)\s+to\s+stop\b",
    re.IGNORECASE,
)
# Alternate ordering: "when Nova is told to stop, press space"
_SELECTIVE_STOP_REV_RE = re.compile(
    r"\bwhen\s+(?P<name>[A-Z][a-zA-Z0-9_-]{1,20})\s+(?:is\s+told|gets\s+told|should|needs|is\s+asked)\s+to\s+stop\b"
    rf"[^.;\n]{{0,45}}?\b(?:press|hit|tap)\s+(?:the\s+)?(?P<key>{_KEY_ALT}|[a-z0-9])\b",
    re.IGNORECASE,
)
# Cross-sentence selective stop fallback: "Press Space or click Stop immediately when told to stop."
_CROSS_STOP_RE = re.compile(
    rf"\b(?:press|hit|tap)\s+(?:the\s+)?(?P<key>{_KEY_ALT}|[a-z0-9])\b"
    r"[^.;\n]{0,80}?\bwhen\s+(?:(?:you(?:'re|\s+are)\s+)|(?:someone\s+tells\s+you\s+to\s+))?(?:told|asked|stop\b)"
    r"(?:\s+to\s+stop)?\b",
    re.IGNORECASE,
)
_CROSS_STOP_REV_RE = re.compile(
    r"\bwhen\s+(?:you(?:'re|\s+are)\s+)?(?:told|asked)\s+to\s+stop\b"
    rf"[^.;\n]{{0,60}}?\b(?:press|hit|tap)\s+(?:the\s+)?(?P<key>{_KEY_ALT}|[a-z0-9])\b",
    re.IGNORECASE,
)
_PERSONA_RE = re.compile(
    r"(?i:\b(?:you\s+are|your\s+name\s+is|act\s+as|call\s+yourself|respond\s+as)\s+)([A-Z][a-zA-Z0-9_-]{1,20})\b"
)
_IGNORED_PERSONAS = frozenset({"playing", "the", "an", "a", "in", "on", "it", "you", "they", "he", "she", "we", "i", "user", "player"})
_NEG_OR_OTHER_RE = re.compile(
    r"\b(?:ignore|don'?t\s+stop|do\s+not\s+stop|negated|other\s+addressee|different\s+name|quoted|someone\s+else|not\s+you)\b",
    re.IGNORECASE,
)

_HOLD_FOLLOW_RE = re.compile(
    r"\b(?:hold\s+(?:and\s+)?(?:drag|follow|track)|keep\s+(?:holding|the\s+mouse\s+down|cursor\s+on)|drag\s+along\s+with|"
    r"press\s+and\s+hold|hold\s+down|cover\s+the|hide\s+the|mask\s+the|let\s+go)\b",
    re.IGNORECASE,
)
_MULTI_TRACK_RE = re.compile(
    r"\b(?:identical|swap(?:ping|ped)?|shuffl(?:e|ed|ing)|shells?|cups?|same[\s-]looking|follow\s+the\s+marked)\b",
    re.IGNORECASE,
)
_OBSTACLE_PATH_RE = re.compile(
    r"\b(?:avoid(?:ing)?\s+(?:the\s+)?(?:obstacles?|walls?|hazards?|barriers?|blocks?)|around\s+(?:the\s+)?(?:obstacles?|walls?|barriers?)|path\s+around|maze)\b",
    re.IGNORECASE,
)
_VISUAL_CUE_RE = re.compile(
    r"\b(?:when\s+(?:it|something|the\s+\w+)\s+(?:flashes?|turns?|lights?\s+up|appears?|crosses?|changes?)|on\s+(?:the\s+)?flash|as\s+soon\s+as\s+it\s+(?:flashes?|appears?))\b",
    re.IGNORECASE,
)
_MELODY_AUDIO_RE = re.compile(
    r"\b(?:melody|tune|song|pitch|note\s+sequence|humming|whistl(?:e|ing)|sound\s+cue|audio\s+match)\b",
    re.IGNORECASE,
)
_RHYTHM_RE = re.compile(
    r"\b(?:rhythm|tempo|bpm|on\s+(?:the\s+)?beat|in\s+time\s+with|metronome)\b",
    re.IGNORECASE,
)
_AUTO_REPEAT_RE = re.compile(
    r"\b(?:repeatedly\s+(?:press|hit|tap)|keep\s+(?:pressing|tapping|hitting)|spam\s+(?:the\s+)?(?:key|button)|every\s+\d+\s*ms)\b",
    re.IGNORECASE,
)
_REPEAT_KEY_ALT = r"enter|return|space|tab|[a-z0-9]"
_REPEAT_KEY_PATTERNS = (
    re.compile(rf"\b(?:press|hit|tap)\s+(?:the\s+)?(?P<key>{_REPEAT_KEY_ALT})\s+repeatedly\b", re.IGNORECASE),
    re.compile(rf"\bkeep\s+(?:pressing|tapping|hitting)\s+(?:the\s+)?(?P<key>{_REPEAT_KEY_ALT})\b", re.IGNORECASE),
    re.compile(rf"\brepeatedly\s+(?:press|hit|tap)\s+(?:the\s+)?(?P<key>{_REPEAT_KEY_ALT})\b", re.IGNORECASE),
    re.compile(rf"\b(?:press|hit|tap)\s+(?:the\s+)?(?P<key>{_REPEAT_KEY_ALT})\s+or\s+click\b[^.;\n]{{0,60}}?\bwhenever\b", re.IGNORECASE),
    re.compile(rf"\bstart\s+[a-z]+ing\b[^.;\n]{{0,60}}?\b(?:press|hit|tap)\s+(?:the\s+)?(?P<key>{_REPEAT_KEY_ALT})\b", re.IGNORECASE),
    re.compile(rf"\b(?:press|hit|tap)\s+(?:the\s+)?(?P<key>{_REPEAT_KEY_ALT})\b[^.;\n]{{0,60}}?\bwhenever\s+(?:it|the\s+\w+)\s+lights?\s+up\b", re.IGNORECASE),
)

_STOP_KEY_ALIASES = {"return": "enter", "esc": "escape"}


def _normalize_key(raw: str) -> str:
    low = (raw or "").strip().lower()
    return _STOP_KEY_ALIASES.get(low, low)


def _extract_repeat_key(goal: str) -> str | None:
    text = goal or ""
    for pattern in _REPEAT_KEY_PATTERNS:
        m = pattern.search(text)
        if m:
            return _normalize_key(m.group("key"))
    return None


def _extract_persona_name(goal: str) -> str | None:
    for m in _PERSONA_RE.finditer(goal or ""):
        cand = m.group(1).strip()
        if cand.lower() not in _IGNORED_PERSONAS:
            return cand
    return None


def _match_selective_stop(goal: str) -> tuple[str | None, str] | None:
    for pattern in (_SELECTIVE_STOP_RE, _SELECTIVE_STOP_REV_RE):
        m = pattern.search(goal)
        if m:
            key = _normalize_key(m.group("key"))
            name = m.group("name").strip()
            if name.lower() not in _IGNORED_PERSONAS:
                return name, key
    persona = _extract_persona_name(goal)
    for pattern in (_CROSS_STOP_RE, _CROSS_STOP_REV_RE):
        m = pattern.search(goal)
        if m:
            return persona, _normalize_key(m.group("key"))
    return None


def bind_goal_capabilities(
    goal: str,
    *,
    reflex_bridge: Any | None = None,
    working_memory: WorkingMemory | None = None,
) -> dict[str, Any]:
    """Inspect a general natural-language goal, auto-arm safe reflexes, and pin capability hints."""
    text = (goal or "").strip()
    armed: list[str] = []
    deferred: list[str] = []
    hints: list[str] = []
    constraints: list[str] = []
    if not text:
        return {"armed": armed, "deferred": deferred, "hints": hints, "constraints": constraints}

    wm = working_memory if working_memory is not None else getattr(reflex_bridge, "working_memory", None)
    persona = _extract_persona_name(text)
    if persona and reflex_bridge is not None:
        sf = getattr(getattr(reflex_bridge, "audio_reflex", None), "_speech_filter", None)
        if sf is not None and hasattr(sf, "add_agent_name"):
            sf.add_agent_name(persona)

    stop_match = _match_selective_stop(text)
    if stop_match is not None:
        addressee, key = stop_match
        addr_part = f" addressee={addressee}" if addressee else ""
        cmd_line = f'watch_audio intent=direct_stop{addr_part} action="press {key}" cooldown_s=1.5'
        who = addressee or "the agent"
        rule_note = f"Selective stop: press {key} ONLY on direct stop addressed to {who}."
        if _NEG_OR_OTHER_RE.search(text):
            rule_note += " Ignore negated stops, quotes, and other addressees."
        constraints.append(rule_note)
        hints.append(cmd_line)
        if reflex_bridge is not None and hasattr(reflex_bridge, "dispatch_line"):
            res = reflex_bridge.dispatch_line(cmd_line)
            if getattr(res, "ok", False):
                armed.append(cmd_line)
                print(f"[REFLEX ARMED] {cmd_line}", flush=True)
        repeat_key = _extract_repeat_key(text)
        if repeat_key and repeat_key != key:
            deferred.append(f'auto_repeat action="press {repeat_key}" interval_ms=340')
            constraints.append(
                f"Tier 0.5 auto_repeat presses {repeat_key} automatically and watch_audio stops automatically; "
                "emit wait 800 to observe and let reflexes run unless clicking a button."
            )

    if _HOLD_FOLLOW_RE.search(text):
        hints.append("Reflex hold-drag: hold_track x=X y=Y  (release with: track_stop)")

    if _MULTI_TRACK_RE.search(text):
        hints.append("Reflex multi-object track: multi_track_auto mark=X,Y [roi=x,y,w,h]")

    if _OBSTACLE_PATH_RE.search(text):
        hints.append("Reflex obstacle path: draw_path start=X1,Y1 goal=X2,Y2 [clearance=8] [max_length=N]")

    if _VISUAL_CUE_RE.search(text):
        hints.append('Reflex visual cue: watch_cue kind=motion_spike roi=x,y,w,h action="press <HUD_KEY>"')

    if _MELODY_AUDIO_RE.search(text):
        hints.append('Reflex melody match: audio_capture name=REF seconds=4.0 [action="press <HUD_KEY>"] [threshold=0.78]')

    if _RHYTHM_RE.search(text):
        hints.append("Reflex rhythm follow: rhythm_follow key=<HUD_KEY> [bpm=<BPM>]")

    if _AUTO_REPEAT_RE.search(text):
        hints.append('Reflex auto-repeat: auto_repeat action="press <HUD_KEY>" interval_ms=350  (stop: auto_repeat stop=true)')

    if wm is not None and hasattr(wm, "add_constraint"):
        for c in constraints:
            wm.add_constraint(c)
        for h in hints:
            wm.add_constraint(h)

    return {"armed": armed, "deferred": deferred, "hints": hints, "constraints": constraints}
