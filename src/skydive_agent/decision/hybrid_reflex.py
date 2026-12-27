"""Tier 0 deterministic Zero-GPU Hyprland/OS reflexes (HybridCUA-inspired fast path).

Matches ONLY unambiguous single-intent commands (workspace switch, focus open window,
open URL, open known app, clear overlay). Anything compound or ambiguous returns `None`.
"""
from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from typing import Any

from ..actions.atspi_grounder import A11yControl

_COMPOUND_RE = re.compile(
    r"\b(?:and then|and\s+\w+|then\s+\w+|after\s+that|also|while|if\s+|until|wait|click|type|scroll|drag|press|search|find|check|read|summarize|explain)\b",
    re.I,
)
_WORKSPACE_RE = re.compile(r"^(?:switch|go|move|jump)\s+to\s+workspace\s+(10|[1-9])$", re.I)
_FOCUS_RE = re.compile(r"^(?:focus|switch\s+to|bring\s+up|show)\s+(?:the\s+)?([a-z0-9._ -]{2,32}?)(?:\s+window)?$", re.I)
_OPEN_URL_RE = re.compile(r"^(?:open|go\s+to|navigate\s+to|visit)\s+(https?://\S+)$", re.I)
_OPEN_APP_RE = re.compile(r"^(?:open|launch|start)\s+(?:the\s+)?([a-z0-9._ -]{2,32}?)(?:\s+app)?$", re.I)
_CLEAR_RE = re.compile(r"^(?:clear|erase|wipe|hide|remove)\s+(?:the\s+)?(?:screen|overlay|drawings?|annotations?|ink|highlights?)$", re.I)

_KNOWN_APP_NAMES: dict[str, str] = {
    "chrome": "chromium",
    "chromium": "chromium",
    "browser": "chromium",
    "terminal": "ghostty",
    "ghostty": "ghostty",
    "kitty": "kitty",
    "alacritty": "alacritty",
    "files": "nautilus",
    "file manager": "nautilus",
    "nautilus": "nautilus",
    "code": "code",
    "vscode": "code",
    "obsidian": "obsidian",
    "steam": "steam",
    "discord": "discord",
    "spotify": "spotify",
    "calculator": "gnome-calculator",
    "settings": "gnome-control-center",
    "opencode": "opencode",
    "antigravity": "antigravity",
}


@dataclass(frozen=True)
class ReflexAction:
    kind: str  # workspace | focus_window | open_url | open_app | clear
    command_line: str
    hypr_args: tuple[str, ...] | None = None
    label: str = ""


def _list_hypr_clients() -> list[dict[str, Any]]:
    try:
        res = subprocess.run(["hyprctl", "clients", "-j"], capture_output=True, text=True, timeout=1.5)
        if res.returncode == 0 and res.stdout.strip():
            data = json.loads(res.stdout)
            return data if isinstance(data, list) else []
    except Exception:
        pass
    return []


def match_hybrid_reflex(instruction: str, *, clients: list[dict[str, Any]] | None = None) -> ReflexAction | None:
    """Return an unambiguous Tier 0 Zero-GPU reflex action or `None`."""
    raw = (instruction or "").strip().rstrip(".?!")
    if not raw or len(raw) > 120:
        return None
    low = raw.lower()

    if _CLEAR_RE.match(low):
        return ReflexAction(kind="clear", command_line="clear", label="Clear overlay")

    if m := _WORKSPACE_RE.match(low):
        ws = m.group(1)
        return ReflexAction(
            kind="workspace",
            command_line=f"done \"Switched to workspace {ws}\"",
            hypr_args=("hyprctl", "dispatch", "workspace", ws),
            label=f"Workspace {ws}",
        )

    if m := _OPEN_URL_RE.match(raw):
        url = m.group(1).strip()
        if any(c in url for c in ('"', "'", "`", "$", ";", "\n")):
            return None
        return ReflexAction(kind="open_url", command_line=f'open_url "{url}"', label=f"Open URL")

    if _COMPOUND_RE.search(low):
        return None

    if m := _FOCUS_RE.match(low):
        target = m.group(1).strip().lower()
        target_norm = _KNOWN_APP_NAMES.get(target, target)
        live = clients if clients is not None else _list_hypr_clients()
        matches = [
            c for c in live
            if target_norm in str(c.get("class", "")).lower() or target in str(c.get("title", "")).lower()
        ]
        if len(matches) == 1:
            addr = str(matches[0].get("address") or "")
            if addr.startswith("0x"):
                title = str(matches[0].get("class") or target)
                return ReflexAction(
                    kind="focus_window",
                    command_line=f'done "Focused {title}"',
                    hypr_args=("hyprctl", "dispatch", "focuswindow", f"address:{addr}"),
                    label=f"Focus {title}",
                )

    if m := _OPEN_APP_RE.match(low):
        app_key = m.group(1).strip().lower()
        if app_key in _KNOWN_APP_NAMES:
            app_name = _KNOWN_APP_NAMES[app_key]
            return ReflexAction(kind="open_app", command_line=f'open_app "{app_name}"', label=f"Open {app_name}")

    return None


def execute_hypr_reflex(action: ReflexAction) -> tuple[bool, str]:
    """Execute a direct `hyprctl dispatch ...` reflex safely (array argv, no shell)."""
    if not action.hypr_args:
        return False, "no hypr_args"
    try:
        res = subprocess.run(list(action.hypr_args), capture_output=True, text=True, timeout=2.0)
        if res.returncode == 0:
            return True, action.label
        return False, (res.stderr or res.stdout).strip()[:120]
    except Exception as exc:
        return False, str(exc)[:120]


def find_fuzzy_atspi_control(query: str, nodes: list[A11yControl]) -> A11yControl | None:
    """Exact match first; otherwise unambiguous normalized substring match (secrets already excluded)."""
    q = " ".join((query or "").strip().lower().split())
    if not q or len(q) < 2:
        return None
    exact = [n for n in nodes if " ".join(n.name.lower().split()) == q]
    if len(exact) == 1:
        return exact[0]
    partial = [n for n in nodes if q in " ".join(n.name.lower().split())]
    if len(partial) == 1:
        return partial[0]
    return None
