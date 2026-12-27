"""Safety guardrails and 4-mode permission gate for desktop & bash actions."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

SafetyMode = Literal["guide", "smart", "ask", "auto"]
DEFAULT_LOCAL_CONFIG = Path.home() / ".config/skydive-agent/guardrails.local.json"

_OVERLAY_VERBS = frozenset({"pen", "marker", "label", "caption", "clear", "say", "reply", "answer", "noop", "done", "wait"})
_INPUT_VERBS = frozenset({
    "move", "click", "double_click", "right_click", "mouse_down", "mouse_up",
    "drag", "stroke", "circle", "ellipse", "scroll", "type", "press", "hotkey",
    "open_app", "open_url", "run_bash",
})

_SENSITIVE_WINDOW_RE = re.compile(
    r"\b(?:1password|bitwarden|keepass|lastpass|keychain|keyring|"
    r"metamask|phantom|coinbase|ledger|trezor|"
    r"checkout|payment|billing|bank|wire transfer|paypal|stripe)\b",
    re.IGNORECASE,
)

_DESTRUCTIVE_BASH_RE = re.compile(
    r"(?:^|[;&|\n]\s*)(?:sudo\b|rm\b|dd\b|mkfs\b|pkill\b|killall\b|chmod\b|chown\b|"
    r"systemctl\s+(?:stop|restart|disable|mask)\b)|curl\s+[^|]*\|\s*(?:sh|bash)\b|"
    r"wget\s+[^|]*\|\s*(?:sh|bash)\b",
    re.IGNORECASE,
)

_SECRET_PATH_RE = re.compile(
    r"(?:^|[/\s'\"])(?:\.env\b|id_rsa\b|id_ed25519\b|\.ssh/|"
    r"\.aws/credentials\b|\.gnupg/|credentials\.json\b|wallet\.json\b)",
    re.IGNORECASE,
)

_RISKY_LABEL_RE = re.compile(
    r"\b(?:delete|remove permanently|erase|send email|send message|publish|post now|"
    r"pay now|place order|confirm order|buy now|sell now|transfer|withdraw|approve swap)\b",
    re.IGNORECASE,
)


def _load_extra_patterns(path: Path) -> tuple[re.Pattern[str] | None, re.Pattern[str] | None]:
    """Load optional machine-specific guardrail regexes from a local JSON file."""
    try:
        if not path.is_file():
            return None, None
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None, None
    except (OSError, ValueError):
        return None, None

    def _compile(key: str) -> re.Pattern[str] | None:
        raw = data.get(key)
        if not isinstance(raw, list):
            return None
        parts = [p for p in raw if isinstance(p, str) and p.strip()]
        if not parts:
            return None
        try:
            return re.compile("|".join(f"(?:{p})" for p in parts), re.IGNORECASE)
        except re.error:
            return None

    return _compile("extra_secret_paths"), _compile("extra_sensitive_windows")


@dataclass(frozen=True)
class GuardDecision:
    decision: Literal["allow", "confirm", "block"]
    reason: str = ""


class SafetyGuardrails:
    """Evaluates whether an action can run immediately, needs approval, or is blocked."""

    def __init__(self, mode: SafetyMode = "smart", local_config_path: Path | None = None) -> None:
        self.mode: SafetyMode = mode if mode in ("guide", "smart", "ask", "auto") else "smart"
        cfg_path = DEFAULT_LOCAL_CONFIG if local_config_path is None else local_config_path
        self._extra_secret_re, self._extra_window_re = _load_extra_patterns(cfg_path)

    def set_mode(self, mode: str) -> None:
        m = mode.strip().lower()
        if m not in ("guide", "smart", "ask", "auto"):
            raise ValueError(f"Invalid safety mode: {mode!r}")
        self.mode = m  # type: ignore[assignment]

    def evaluate(
        self,
        verb: str,
        args: dict[str, Any] | None = None,
        *,
        raw: str = "",
        active_window: dict[str, Any] | None = None,
        target_label: str = "",
    ) -> GuardDecision:
        v = verb.strip().lower()
        a = args or {}
        if v in _OVERLAY_VERBS:
            return GuardDecision("allow", "")

        # Hard-block secret files/folders in every mode, including auto, across all string args.
        fields = [raw.strip()]
        for val in a.values():
            if isinstance(val, str) and val.strip():
                fields.append(val.strip())
            elif isinstance(val, (list, tuple)):
                fields.extend(str(item).strip() for item in val if str(item).strip())
        joined_text = "\n".join(f for f in fields if f)
        if joined_text and (
            _SECRET_PATH_RE.search(joined_text)
            or (self._extra_secret_re and self._extra_secret_re.search(joined_text))
        ):
            return GuardDecision("block", "Blocked access to secret/credential path.")

        if v not in _INPUT_VERBS:
            return GuardDecision("allow", "")

        if self.mode == "guide":
            return GuardDecision("block", "Guide mode is read-only; mouse, keyboard, and shell actions are disabled.")

        if self.mode == "auto":
            return GuardDecision("allow", "")

        if self.mode == "ask":
            return GuardDecision("confirm", f"Approval required in Ask mode: {v}")

        # Smart mode checks
        if v == "run_bash" and any(_DESTRUCTIVE_BASH_RE.search(f) for f in fields if f):
            return GuardDecision("confirm", f"Destructive or privileged shell command requires approval: {joined_text[:80]}")

        if active_window:
            win_desc = f"{active_window.get('class', '')} {active_window.get('title', '')}"
            if _SENSITIVE_WINDOW_RE.search(win_desc) or (self._extra_window_re and self._extra_window_re.search(win_desc)):
                return GuardDecision("confirm", f"Sensitive window active ({win_desc.strip()[:60]}).")

        if target_label and _RISKY_LABEL_RE.search(target_label):
            return GuardDecision("confirm", f"High-impact action label requires approval: {target_label[:60]}")

        return GuardDecision("allow", "")
