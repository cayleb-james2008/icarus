"""AT-SPI2 focused-window control grounder (runs via system python3 GI subprocess).

Gives Skydive a zero-VLM instant match fast-path for exact button/link/entry
labels and optional compact coordinate hints for small controls on 3440x1440.
"""
from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from typing import Any

_PRIVATE_RE = re.compile(
    r"(?:password|passcode|secret|token|api[ _-]?key|otp|verification code|private key|seed phrase)",
    re.IGNORECASE,
)

# Executed with /usr/bin/python3 (which has GI Atspi 2.0 on Arch/Omarchy).
_PROBE_SCRIPT = r"""
import json, sys, gi
gi.require_version("Atspi", "2.0")
from gi.repository import Atspi

ROLES = {"push button", "toggle button", "check box", "radio button", "link", "menu item", "page tab", "text", "entry", "combo box"}
target_pid = int(sys.argv[1]) if len(sys.argv) > 1 else 0
screen_w = float(sys.argv[2]) if len(sys.argv) > 2 else 3440.0
screen_h = float(sys.argv[3]) if len(sys.argv) > 3 else 1440.0
max_items = int(sys.argv[4]) if len(sys.argv) > 4 else 40

desktop = Atspi.get_desktop(0)
out = []
visited = 0

def walk(node, depth=0):
    global visited
    if node is None or depth > 10 or len(out) >= max_items or visited > 600:
        return
    visited += 1
    try:
        role = node.get_role_name()
        if role in ROLES:
            name = (node.get_name() or "").strip()
            comp = node.get_component_iface()
            if comp and name:
                ext = comp.get_extents(Atspi.CoordType.SCREEN)
                if ext.width > 4 and ext.height > 4 and ext.x >= 0 and ext.y >= 0:
                    cx = (ext.x + ext.width / 2.0) / screen_w * 1000.0
                    cy = (ext.y + ext.height / 2.0) / screen_h * 1000.0
                    if 0 <= cx <= 1000 and 0 <= cy <= 1000:
                        out.append({
                            "role": role,
                            "name": name[:80],
                            "x": int(round(cx)),
                            "y": int(round(cy)),
                            "w": int(round(ext.width / screen_w * 1000.0)),
                            "h": int(round(ext.height / screen_h * 1000.0)),
                        })
        n = min(node.get_child_count(), 60)
        for i in range(n):
            if len(out) >= max_items or visited > 600:
                break
            walk(node.get_child_at_index(i), depth + 1)
    except Exception:
        pass

for i in range(desktop.get_child_count()):
    app = desktop.get_child_at_index(i)
    if app is None:
        continue
    if target_pid:
        try:
            if app.get_process_id() != target_pid:
                continue
        except Exception:
            continue
    walk(app)
print(json.dumps(out))
"""


@dataclass(frozen=True)
class A11yControl:
    role: str
    name: str
    x: int
    y: int
    w: int
    h: int


def redact_controls(items: list[dict[str, Any]]) -> list[A11yControl]:
    clean: list[A11yControl] = []
    for item in items:
        role = str(item.get("role") or "")
        name = str(item.get("name") or "").strip()
        if not name or _PRIVATE_RE.search(name):
            continue
        clean.append(
            A11yControl(
                role=role,
                name=name[:80],
                x=max(0, min(1000, int(item.get("x", 0)))),
                y=max(0, min(1000, int(item.get("y", 0)))),
                w=max(0, min(1000, int(item.get("w", 0)))),
                h=max(0, min(1000, int(item.get("h", 0)))),
            )
        )
    return clean


def list_focused_controls(
    *,
    target_pid: int = 0,
    screen_w: int = 3440,
    screen_h: int = 1440,
    max_items: int = 40,
    timeout_s: float = 0.8,
) -> list[A11yControl]:
    try:
        res = subprocess.run(
            ["/usr/bin/python3", "-c", _PROBE_SCRIPT, str(target_pid), str(screen_w), str(screen_h), str(max_items)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return []
        raw = json.loads(res.stdout)
        return redact_controls(raw) if isinstance(raw, list) else []
    except Exception:
        return []


def find_exact_control(query: str, controls: list[A11yControl]) -> A11yControl | None:
    """Return a control only if there is an unambiguous case-insensitive exact match."""
    q = query.strip().strip('"').strip("'").lower()
    if not q:
        return None
    matches = [c for c in controls if c.name.lower() == q]
    return matches[0] if len(matches) == 1 else None


def format_a11y_hint(controls: list[A11yControl], *, max_items: int = 20) -> str:
    if not controls:
        return ""
    lines = ["Accessible controls (0..1000 grid):"]
    for c in controls[:max_items]:
        lines.append(f"- {c.role} {c.name!r} @ ({c.x}, {c.y})")
    return "\n".join(lines)
