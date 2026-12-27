"""Fast deterministic linguistic intent filter for streaming and final transcripts."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re
from typing import Iterable


class SpeechIntent(str, Enum):
    DIRECT_STOP = "direct_stop"
    NEGATED_STOP = "negated_stop"
    QUOTED_SPEECH = "quoted_speech"
    OTHER_ADDRESSEE = "other_addressee"
    SELF_CORRECTION = "self_correction"
    NEW_COMMAND = "new_command"
    BACKGROUND_CHATTER = "background_chatter"


@dataclass(frozen=True)
class IntentResult:
    intent: SpeechIntent
    should_cancel: bool
    should_inject_stream: bool
    addressee: str | None
    revised_text: str | None
    confidence: float
    reason: str


DEFAULT_AGENT_NAMES: tuple[str, ...] = ("icarus", "skydive", "nova")

_STOP_WORDS = r"(?:stop|halt|cancel|pause|abort|freeze|terminate|cease|quit)"

_QUOTED_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(rf"""["'“”‘’][^"'“”‘’]*\b{_STOP_WORDS}\b[^"'“”‘’]*["'“”‘’]""", re.I),
    re.compile(
        rf"\b(?:said|says|saying|told\s+(?:me|us|him|her|them)|asked\s+(?:me|us|him|her|them)|"
        rf"shouted|yelled|screamed|whispered|texted|wrote|read|heard|quoting|quoted|means|meaning|"
        rf"if\s+i\s+say|when\s+(?:someone|you|i)\s+say|the\s+word|word)\b(?:\s+\w+){{0,4}}\s+{_STOP_WORDS}\b",
        re.I,
    ),
)

_NEGATED_STOP_RE = re.compile(
    rf"\b(?:don'?t|do\s+not|never|didn'?t\s+(?:mean|say|tell\s+you\s+to)|"
    rf"not\s+to|no\s+need\s+to|shouldn'?t|should\s+not|won'?t|can'?t|wouldn'?t)\b"
    rf"(?:\s+(?:you|dare|ever|even|just|please|want\s+to|have\s+to|need\s+to|try\s+to)){{0,3}}\s+{_STOP_WORDS}\b",
    re.I,
)

_SELF_CORRECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:^|[,\s—–-]+)(?:no\s*,?\s*wait|wait\s*,?\s*no|no\s*,?\s*actually|wait\s*,?\s*actually|"
        r"sorry\s*,?\s*i\s+mean|i\s+mean|scratch\s+that|never\s*mind|correction)\s*[,:\-—–]*\s+(.+)$",
        re.I,
    ),
    re.compile(r"(?:^|[,\s—–-]+)(?:actually|rather)\s*[,:\-—–]+\s*(.+)$", re.I),
    re.compile(r"^\s*(?:actually|correction|wait\s+no|never\s*mind)\s+(.+)$", re.I),
)

_DANGLING_CORRECTION_RE = re.compile(
    r"(?:(?:^|[,\s—–-]+)(?:no\s*,?\s*actually|wait\s*,?\s*actually|no\s*,?\s*wait|wait\s*,?\s*no|"
    r"never\s*mind|scratch\s+that|sorry\s*,?\s*i\s+mean|i\s+mean)(?:\s*[,.!?:;—–-]+|\s*\.\.\.)*"
    r"|(?:^|[,\s—–-]+)(?:actually|correction)(?:\s*[,—–:-]+|\s*\.\.\.)"
    r"|^\s*(?:actually|correction))\s*$",
    re.I,
)


def is_dangling_self_correction(transcript: str) -> bool:
    """Return True if an utterance ends with a self-correction lead-in and no revised clause yet."""
    clean = " ".join((transcript or "").split()).strip()
    if not clean or not re.search(r"[A-Za-z]", clean):
        return False
    return bool(_DANGLING_CORRECTION_RE.search(clean))

_STOP_NOUN_PREFIX_RE = re.compile(
    rf"\b(?:bus|train|next|last|first|full|pit|one|non-?|truck|rest|fuel|door|dead|hard)\s+{_STOP_WORDS}\b"
    rf"|\b{_STOP_WORDS}\s+(?:sign|light|watch|gap|loss|button|word|codons?|codon|motion|animation)\b",
    re.I,
)

_DIRECT_STOP_RE = re.compile(
    rf"^\s*(?:(?:please|ok|okay|hey|yo|hi|just|now|um|uh|wait|hold\s+on|no|seriously|listen)[,!\s]+)*"
    rf"{_STOP_WORDS}\b(?:\s+(?:it|that|this|everything|all|now|right\s+now|immediately|please|"
    rf"talking|speaking|printing|typing|running|playing|clicking|moving|scrolling|reading|doing|the)\b.*|[!.,?\s]*)$",
    re.I,
)

_LEADING_ADDRESSEE_RE = re.compile(
    r"^\s*(?:(?:hey|hi|yo|ok|okay|listen|please|excuse\s+me)\s+)?([A-Za-z][A-Za-z0-9_-]{1,20})\s*[,!:]\s*(.+)$",
    re.I,
)

_TRAILING_ADDRESSEE_RE = re.compile(
    r"^(.+?)\s*,\s*([A-Z][a-zA-Z0-9_-]{1,20})\s*[!?.]*$"
)

_COMMAND_VERB_RE = re.compile(
    r"^\s*(?:(?:please|ok|okay|can\s+you|could\s+you|would\s+you|just|now|go\s+ahead\s+and)\s+)*"
    r"(?:open|close|click|tap|press|type|write|enter|scroll|swipe|move|drag|switch|turn|start|"
    r"resume|continue|keep|run|launch|search|find|show|hide|read|play|mute|unmute|save|copy|"
    r"paste|delete|remove|undo|redo|refresh|reload|zoom|select|submit|send|tell|explain|check|"
    r"list|create|make|set|change|go|navigate|focus|minimize|maximize|help|repeat|answer|look)\b",
    re.I,
)

_NON_NAME_WORDS: frozenset[str] = frozenset({
    "please", "hey", "hi", "yo", "okay", "ok", "wait", "no", "yes", "yeah", "yep", "nope",
    "actually", "sorry", "well", "just", "now", "then", "so", "but", "and", "or", "if",
    "don't", "dont", "do", "not", "never", "stop", "halt", "cancel", "pause", "quit",
    "abort", "freeze", "terminate", "cease", "hold", "he", "she", "they", "we", "i", "you",
    "it", "that", "this", "the", "a", "an", "my", "your", "our", "their", "his", "her",
    "uh", "um", "oh", "ah", "hmm", "wow", "listen", "seriously", "right", "here", "there",
    "open", "close", "click", "tap", "press", "type", "write", "enter", "scroll", "move",
    "drag", "switch", "turn", "start", "resume", "continue", "keep", "run", "show", "find",
    "read", "play", "go", "save", "copy", "paste", "delete", "undo", "redo", "correction",
    "first", "second", "third", "next", "last", "finally", "meanwhile", "instead", "rather",
    "also", "anyway", "honestly", "basically", "literally", "maybe", "perhaps", "sure",
    "thanks", "thank", "good", "great", "fine", "nice", "alright", "again", "still",
})


class SelectiveSpeechFilter:
    """Deterministic sub-millisecond intent filter for voice commands and stop signals."""

    def __init__(self, agent_names: Iterable[str] = DEFAULT_AGENT_NAMES) -> None:
        names = tuple(dict.fromkeys(n.strip().lower() for n in agent_names if n and n.strip()))
        self.agent_names: tuple[str, ...] = names or DEFAULT_AGENT_NAMES
        self._agent_set: frozenset[str] = frozenset(self.agent_names)

    def add_agent_name(self, name: str) -> None:
        low = (name or "").strip().lower()
        if low and low not in self._agent_set:
            self.agent_names = self.agent_names + (low,)
            self._agent_set = frozenset(self.agent_names)

    def _extract_addressee(self, text: str) -> tuple[str | None, str, bool]:
        """Return (addressee_lower, body_text, is_agent)."""
        m = _LEADING_ADDRESSEE_RE.match(text)
        if m:
            cand = m.group(1).strip()
            body = m.group(2).strip()
            low = cand.lower()
            if low in self._agent_set:
                return low, body, True
            if low not in _NON_NAME_WORDS and cand[0].isupper():
                return low, body, False
        tm = _TRAILING_ADDRESSEE_RE.match(text)
        if tm:
            body = tm.group(1).strip()
            cand = tm.group(2).strip()
            low = cand.lower()
            if low in self._agent_set:
                return low, body, True
            if low not in _NON_NAME_WORDS:
                return low, body, False
        # Unpunctuated direct agent address: "icarus stop" or "hey nova open settings"
        low_text = text.lower().strip()
        for name in self.agent_names:
            for prefix in ("", "hey ", "hi ", "yo ", "ok ", "okay "):
                lead = f"{prefix}{name} "
                if low_text.startswith(lead):
                    return name, text[len(lead) :].strip(), True
        return None, text, False

    def classify(self, transcript: str) -> IntentResult:
        raw = " ".join((transcript or "").split()).strip()
        if not raw or not re.search(r"[A-Za-z0-9]", raw):
            return IntentResult(SpeechIntent.BACKGROUND_CHATTER, False, False, None, None, 1.0, "empty_transcript")

        addressee, body, is_agent = self._extract_addressee(raw)
        is_other = addressee is not None and not is_agent

        for qre in _QUOTED_PATTERNS:
            if qre.search(raw):
                return IntentResult(SpeechIntent.QUOTED_SPEECH, False, False, addressee, None, 0.97, "quoted_or_reported_stop")

        if _NEGATED_STOP_RE.search(raw):
            return IntentResult(SpeechIntent.NEGATED_STOP, False, False, addressee, None, 0.97, "negated_stop_phrase")

        if is_other:
            return IntentResult(SpeechIntent.OTHER_ADDRESSEE, False, False, addressee, None, 0.95, f"addressed_to_{addressee}")

        for cre in _SELF_CORRECTION_PATTERNS:
            cm = cre.search(body)
            if cm:
                revised = cm.group(1).strip(" ,.;:-—–")
                if revised:
                    return IntentResult(SpeechIntent.SELF_CORRECTION, False, True, addressee, revised, 0.92, "mid_utterance_revision")

        has_stop_noun = bool(_STOP_NOUN_PREFIX_RE.search(body))
        if not has_stop_noun and (_DIRECT_STOP_RE.match(body) or (is_agent and re.search(rf"\b{_STOP_WORDS}\b", body, re.I))):
            return IntentResult(
                SpeechIntent.DIRECT_STOP, True, True, addressee, None,
                0.98 if is_agent else 0.94, "agent_addressed_stop" if is_agent else "standalone_stop_command",
            )

        if is_agent or _COMMAND_VERB_RE.match(body):
            return IntentResult(
                SpeechIntent.NEW_COMMAND, False, True, addressee, None,
                0.93 if is_agent else 0.85, "agent_addressed_command" if is_agent else "imperative_command",
            )

        return IntentResult(SpeechIntent.BACKGROUND_CHATTER, False, False, addressee, None, 0.88, "no_command_or_stop_signal")
