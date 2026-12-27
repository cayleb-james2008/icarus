"""4-tier local decision & grounding router for Skydive-Agent.

Tier 0: `HybridReflex` (0 ms, 0 GPU) — unambiguous workspace/focus/open/clear reflexes.
Tier 1: `LiquidAI d1-2B` (`/v1/systemone`, ~189 ms, 0 output tokens) — route, risk, proactive
        noise filter, direct box localization, and post-action visual completion verify.
Tier 2: `GroundGUI-8B` (prefill, ~350 ms, 95.2% ScreenSpot-v2) — specialist fallback grounder
        when d1-2B's box confidence is below threshold (`found < 0.72`) or absent.
Tier 3: `Qwen4-35B-A3B` (System 2 planner, `run_bash`, `recall_history`, multi-step reasoning).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any

from ..types import ScreenFrame
from .grounder_client import GroundGUIClient
from .hybrid_reflex import execute_hypr_reflex, match_hybrid_reflex
from .systemone_client import SystemOneDecisionClient

_STRIP_VERB_RE = re.compile(
    r"^(?:please\s+)?(?:click|tap|press|hit|point\s+to|show\s+me|highlight|circle)\s+(?:on\s+)?(?:the\s+)?",
    re.I,
)


@dataclass
class FastTurnPlan:
    handled: bool
    tier: str = ""  # reflex | d1_noop | d1_box | groundgui | fallback
    command_lines: list[str] = field(default_factory=list)
    router_hint: str = ""
    route: str = ""
    risk: str = "safe"
    elapsed_ms: float = 0.0
    reason: str = ""
    direct_reflex_done: bool = False


class SkydiveDecisionRouter:
    """Orchestrates Tier 0 reflexes, Tier 1 d1-2B, Tier 2 GroundGUI-8B, and Tier 3 warmup."""

    def __init__(
        self,
        *,
        systemone: SystemOneDecisionClient | None = None,
        grounder: GroundGUIClient | None = None,
        enable_prefill: bool = True,
        min_box_found: float = 0.72,
        min_verify_prob: float = 0.85,
        max_verify_error_prob: float = 0.15,
    ) -> None:
        self.systemone = systemone or SystemOneDecisionClient(
            base_url=os.environ.get("SKYDIVE_DECISION_URL", "http://127.0.0.1:18495")
        )
        self.grounder = grounder or GroundGUIClient(
            base_url=os.environ.get("SKYDIVE_GROUNDER_URL", "http://127.0.0.1:18496")
        )
        self.enable_prefill = enable_prefill
        self.min_box_found = min_box_found
        self.min_verify_prob = min_verify_prob
        self.max_verify_error_prob = max_verify_error_prob
        self.stats: dict[str, Any] = {
            "reflex_hits": 0,
            "d1_noop_hits": 0,
            "d1_box_hits": 0,
            "groundgui_hits": 0,
            "verify_skips": 0,
            "fallback_qwen4": 0,
        }

    @classmethod
    def from_env(cls) -> "SkydiveDecisionRouter":
        return cls(
            systemone=SystemOneDecisionClient(
                base_url=os.environ.get("SKYDIVE_DECISION_URL", "http://127.0.0.1:18495")
            ),
            grounder=GroundGUIClient(
                base_url=os.environ.get("SKYDIVE_GROUNDER_URL", "http://127.0.0.1:18496")
            ),
        )

    @staticmethod
    def _clean_target_label(goal: str) -> str:
        s = _STRIP_VERB_RE.sub("", (goal or "").strip()).strip().rstrip(".?!")
        return s[:80] if s else (goal or "").strip()[:80]

    async def status(self) -> dict[str, Any]:
        d1_ok = await self.systemone.is_ready(max_age_s=0.0)
        gg_ok = await self.grounder.is_ready(max_age_s=0.0)
        return {
            "tier1_decision": {"model": "d1-2B-Q8_0", "url": self.systemone.base_url, "ready": d1_ok, "last_ms": self.systemone.last_elapsed_ms},
            "tier2_grounder": {"model": "GroundGUI-8B-Q4_K_M", "url": self.grounder.base_url, "ready": gg_ok, "last_ms": self.grounder.last_elapsed_ms, "prefill": self.enable_prefill},
            "stats": dict(self.stats),
        }

    async def warmup_all(self, qwen_llm: Any | None = None, system_prompt: str = "") -> dict[str, Any]:
        """Sequentially pre-warm GroundGUI-8B and Qwen4-35B slot 0 KV caches."""
        out: dict[str, Any] = {}
        gg_ms = await self.grounder.warmup()
        if gg_ms is not None:
            out["groundgui_warmup_ms"] = gg_ms
        if qwen_llm is not None and system_prompt and hasattr(qwen_llm, "warmup_system_prompt"):
            try:
                q_ms = await qwen_llm.warmup_system_prompt(system_prompt)
                if q_ms is not None:
                    out["qwen4_warmup_ms"] = q_ms
            except Exception:
                pass
        return out

    async def try_fast_turn(
        self,
        goal: str,
        frame: ScreenFrame | None,
        *,
        active_window: str = "",
        mode: str = "drive",
        is_proactive: bool = False,
        coord_space: str = "normalized",
    ) -> FastTurnPlan:
        """Attempt Tier 0 reflex, Tier 1 d1-2B triage+box, or Tier 2 GroundGUI-8B grounding."""
        if not is_proactive:
            reflex = match_hybrid_reflex(goal)
            if reflex is not None:
                if reflex.hypr_args is not None:
                    ok, note = execute_hypr_reflex(reflex)
                    if ok:
                        self.stats["reflex_hits"] += 1
                        return FastTurnPlan(
                            handled=True, tier="reflex",
                            command_lines=[reflex.command_line],
                            route="reflex", direct_reflex_done=True,
                            reason=note,
                        )
                else:
                    self.stats["reflex_hits"] += 1
                    return FastTurnPlan(
                        handled=True, tier="reflex",
                        command_lines=[reflex.command_line],
                        route="reflex", reason=reflex.label,
                    )

        if frame is None or not frame.jpeg_bytes:
            return FastTurnPlan(handled=False, tier="fallback", reason="no_frame")

        triage = await self.systemone.triage_turn(
            goal, frame.jpeg_bytes, active_window=active_window, is_proactive=is_proactive, include_box=True
        )
        if triage is None:
            self.stats["fallback_qwen4"] += 1
            return FastTurnPlan(handled=False, tier="fallback", reason="decision_offline")

        if is_proactive:
            if not triage.proactive_relevant and triage.proactive_prob < 0.55:
                self.stats["d1_noop_hits"] += 1
                return FastTurnPlan(
                    handled=True, tier="d1_noop", command_lines=["noop"],
                    route="noop", elapsed_ms=triage.elapsed_ms,
                    reason=f"proactive_filtered(p={triage.proactive_prob:.2f})",
                )
            self.stats["fallback_qwen4"] += 1
            return FastTurnPlan(handled=False, tier="fallback", route=triage.route, elapsed_ms=triage.elapsed_ms)

        if triage.risk == "block" and triage.risk_conf >= 0.70:
            return FastTurnPlan(
                handled=False, tier="fallback", route=triage.route, risk=triage.risk,
                elapsed_ms=triage.elapsed_ms,
                router_hint="Router warning: request appears to access sensitive credentials or secrets. Verify safety guardrails strictly.",
            )

        if triage.route == "cli_task":
            self.stats["fallback_qwen4"] += 1
            return FastTurnPlan(
                handled=False, tier="fallback", route=triage.route, risk=triage.risk,
                elapsed_ms=triage.elapsed_ms,
                router_hint="Router hint (d1-2B): prefer `escalate` to Slow Planner `run_bash` for this CLI/file task.",
            )

        if triage.route not in ("gui_click", "overlay_point") or triage.route_conf < 0.62:
            self.stats["fallback_qwen4"] += 1
            hint = "Router warning: potentially destructive action — confirm before acting." if triage.risk == "confirm" else ""
            return FastTurnPlan(
                handled=False, tier="fallback", route=triage.route, risk=triage.risk,
                elapsed_ms=triage.elapsed_ms, router_hint=hint,
            )

        # Tier 1 box hit (single forward pass, ~189 ms, 10/10 @ 3.0 px med error)
        xn, yn, tier, total_ms = triage.box_x_norm, triage.box_y_norm, "d1_box", triage.elapsed_ms
        if xn is None or yn is None or triage.box_found < self.min_box_found:
            # Tier 2 specialist GroundGUI-8B fallback (~350 ms with prefill)
            gg = await self.grounder.ground_action(goal, frame.jpeg_bytes, use_prefill=self.enable_prefill)
            if gg is None:
                self.stats["fallback_qwen4"] += 1
                return FastTurnPlan(handled=False, tier="fallback", route=triage.route, risk=triage.risk, elapsed_ms=total_ms)
            xn, yn, tier = gg.x_norm, gg.y_norm, "groundgui"
            total_ms += gg.elapsed_ms
            self.stats["groundgui_hits"] += 1
        else:
            self.stats["d1_box_hits"] += 1

        if coord_space == "pixel" and frame.width > 0 and frame.height > 0:
            tx = int(round(xn / 1000.0 * (frame.width - 1)))
            ty = int(round(yn / 1000.0 * (frame.height - 1)))
        else:
            tx, ty = xn, yn

        lbl = self._clean_target_label(goal)
        if triage.route == "overlay_point" or mode == "guide":
            lines = [
                f"circle {tx} {ty} 28 color=sky width=5",
                f'label {tx} {ty} "{lbl}" color=sky',
                f'done "Highlighted {lbl}"',
            ]
        else:
            lines = [f"click {tx} {ty}"]

        return FastTurnPlan(
            handled=True, tier=tier, command_lines=lines,
            route=triage.route, risk=triage.risk, elapsed_ms=round(total_ms, 1),
            reason=f"{tier} ({total_ms:.0f} ms, found={triage.box_found:.2f})",
        )

    async def try_fast_verify(
        self,
        goal: str,
        action_summary: str,
        post_frame: ScreenFrame | None,
    ) -> tuple[bool, float, str]:
        """Return `(skip_slow_reflect, elapsed_ms, note)` using d1-2B visual completion check."""
        if post_frame is None or not post_frame.jpeg_bytes:
            return False, 0.0, "no_frame"
        v = await self.systemone.verify_completion(goal, action_summary, post_frame.jpeg_bytes)
        if v is None:
            return False, 0.0, "decision_offline"
        if v.task_completed and v.completed_prob >= self.min_verify_prob and v.error_prob <= self.max_verify_error_prob:
            self.stats["verify_skips"] += 1
            return True, v.elapsed_ms, f"verified(p={v.completed_prob:.2f}, err={v.error_prob:.2f})"
        return False, v.elapsed_ms, f"escalate_reflect(p={v.completed_prob:.2f}, err={v.error_prob:.2f})"

    async def aclose(self) -> None:
        await self.systemone.aclose()
        await self.grounder.aclose()
