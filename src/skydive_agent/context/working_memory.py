"""Thread-safe structured Working-Memory Blackboard synced across System 1 & System 2.

Stores compact, structured world state (entities, pinned frames, active constraints,
recent partner takeover/scene-diff edits, and open goals stack) and renders a tight
KV-cache-friendly digest for System 1/2 prompt injection.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class EntityEntry:
    key: str
    value: Any
    updated_at: float
    source: str = "system1"


@dataclass(frozen=True)
class PinnedFrame:
    name: str
    timestamp: float
    summary: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PartnerEdit:
    timestamp: float
    summary: str
    source: str = "takeover"


class WorkingMemory:
    """Thread-safe structured blackboard shared by System 1, Tier 0.5 reflexes, and System 2."""

    def __init__(self, *, max_partner_edits: int = 20, max_entities: int = 128) -> None:
        self._lock = threading.RLock()
        self._max_entities = max(8, int(max_entities))
        self.entities: dict[str, EntityEntry] = {}
        self.pinned_frames: dict[str, PinnedFrame] = {}
        self.constraints: list[str] = []
        self.partner_edits: deque[PartnerEdit] = deque(maxlen=max(1, int(max_partner_edits)))
        self.pending_goals: list[str] = []

    def set_entity(
        self,
        key: str,
        value: Any,
        *,
        source: str = "system1",
        updated_at: float | None = None,
    ) -> EntityEntry:
        clean_key = (key or "").strip()
        if not clean_key:
            raise ValueError("entity key must be non-empty")
        entry = EntityEntry(
            key=clean_key,
            value=value,
            updated_at=time.time() if updated_at is None else float(updated_at),
            source=str(source or "system1"),
        )
        with self._lock:
            self.entities.pop(clean_key, None)
            self.entities[clean_key] = entry
            while len(self.entities) > self._max_entities:
                oldest_key = next(iter(self.entities))
                del self.entities[oldest_key]
        return entry

    def get_entity(self, key: str, default: Any = None) -> Any:
        with self._lock:
            entry = self.entities.get((key or "").strip())
            return default if entry is None else entry.value

    def get_entity_entry(self, key: str) -> EntityEntry | None:
        with self._lock:
            return self.entities.get((key or "").strip())

    def remove_entity(self, key: str) -> bool:
        with self._lock:
            return self.entities.pop((key or "").strip(), None) is not None

    def pin_frame(
        self,
        name: str,
        summary: str = "",
        *,
        timestamp: float | None = None,
        meta: dict[str, Any] | None = None,
    ) -> PinnedFrame:
        clean_name = (name or "").strip()
        if not clean_name:
            raise ValueError("pinned frame name must be non-empty")
        pf = PinnedFrame(
            name=clean_name,
            timestamp=time.monotonic() if timestamp is None else float(timestamp),
            summary=str(summary or "").strip(),
            meta=dict(meta) if meta else {},
        )
        with self._lock:
            self.pinned_frames[clean_name] = pf
        return pf

    def get_pinned_frame(self, name: str) -> PinnedFrame | None:
        with self._lock:
            return self.pinned_frames.get((name or "").strip())

    def unpin_frame(self, name: str) -> bool:
        with self._lock:
            return self.pinned_frames.pop((name or "").strip(), None) is not None

    def add_constraint(self, rule: str) -> bool:
        clean = (rule or "").strip()
        if not clean:
            return False
        with self._lock:
            if clean in self.constraints:
                return False
            self.constraints.append(clean)
            return True

    def remove_constraint(self, rule: str) -> bool:
        clean = (rule or "").strip()
        with self._lock:
            try:
                self.constraints.remove(clean)
                return True
            except ValueError:
                return False

    def list_constraints(self) -> list[str]:
        with self._lock:
            return list(self.constraints)

    def record_partner_edit(
        self,
        summary: str,
        *,
        source: str = "takeover",
        timestamp: float | None = None,
    ) -> PartnerEdit | None:
        clean = (summary or "").strip()
        if not clean:
            return None
        edit = PartnerEdit(
            timestamp=time.time() if timestamp is None else float(timestamp),
            summary=clean,
            source=str(source or "takeover"),
        )
        with self._lock:
            self.partner_edits.append(edit)
        return edit

    def push_goal(self, goal: str) -> bool:
        clean = (goal or "").strip()
        if not clean:
            return False
        with self._lock:
            self.pending_goals.append(clean)
            return True

    def pop_goal(self) -> str | None:
        with self._lock:
            return self.pending_goals.pop() if self.pending_goals else None

    def peek_goal(self) -> str | None:
        with self._lock:
            return self.pending_goals[-1] if self.pending_goals else None

    def list_goals(self) -> list[str]:
        with self._lock:
            return list(self.pending_goals)

    def snapshot(self) -> dict[str, Any]:
        """Return a shallow JSON-friendly snapshot of the entire blackboard."""
        with self._lock:
            return {
                "entities": {
                    k: {"value": e.value, "updated_at": e.updated_at, "source": e.source}
                    for k, e in self.entities.items()
                },
                "pinned_frames": {
                    k: {"timestamp": p.timestamp, "summary": p.summary, "meta": dict(p.meta)}
                    for k, p in self.pinned_frames.items()
                },
                "constraints": list(self.constraints),
                "partner_edits": [
                    {"timestamp": e.timestamp, "summary": e.summary, "source": e.source}
                    for e in self.partner_edits
                ],
                "pending_goals": list(self.pending_goals),
            }

    def clear(self) -> None:
        with self._lock:
            self.entities.clear()
            self.pinned_frames.clear()
            self.constraints.clear()
            self.partner_edits.clear()
            self.pending_goals.clear()

    def render_digest(self, max_chars: int = 1200) -> str:
        """Render a compact, deterministic digest bounded to `max_chars`."""
        limit = max(0, int(max_chars))
        if limit == 0:
            return ""
        sections: list[str] = []
        with self._lock:
            if self.constraints:
                rules = "; ".join(self.constraints[-8:])
                sections.append(f"Constraints: {rules}")
            if self.pending_goals:
                goals = " > ".join(self.pending_goals[-6:])
                sections.append(f"Pending goals: {goals}")
            if self.partner_edits:
                edits = "; ".join(e.summary for e in list(self.partner_edits)[-4:])
                sections.append(f"Partner edits: {edits}")
            if self.pinned_frames:
                frames = "; ".join(
                    f"{p.name}={p.summary}" if p.summary else f"{p.name}@{p.timestamp:.2f}"
                    for p in list(self.pinned_frames.values())[-6:]
                )
                sections.append(f"Pinned frames: {frames}")
            if self.entities:
                ents = "; ".join(
                    f"{e.key}={e.value}({e.source})"
                    for e in list(self.entities.values())[-12:]
                )
                sections.append(f"Entities: {ents}")
        if not sections:
            return ""
        text = "\n".join(sections)
        if len(text) <= limit:
            return text
        if limit <= 3:
            return text[:limit]
        return text[: limit - 3].rstrip() + "..."
