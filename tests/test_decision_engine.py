"""Unit tests for the 4-tier local decision & grounding engine."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from skydive_agent.actions.atspi_grounder import A11yControl
from skydive_agent.decision import (
    GROUNDGUI_DESKTOP_SYSTEM_PROMPT,
    SkydiveDecisionRouter,
    find_fuzzy_atspi_control,
    gpu_slot,
    match_hybrid_reflex,
    parse_groundgui_output,
)
from skydive_agent.decision.systemone_client import BoxDecision, TriageDecision, VerifyDecision, _parse_box
from skydive_agent.decision.grounder_client import GroundResult
from skydive_agent.types import ScreenFrame


def _dummy_frame() -> ScreenFrame:
    return ScreenFrame(seq=1, ts=0.0, width=960, height=402, jpeg_bytes=b"\xff\xd8\xff\xd9", display_bounds=(0, 0, 3440, 1440))


def test_parse_systemone_box_and_groundgui_output() -> None:
    parsed = _parse_box({"box": {"left": 0.2, "right": 0.4, "top": 0.1, "bottom": 0.3}, "found": 0.98})
    assert parsed is not None
    xn, yn, bbox, found = parsed
    assert (xn, yn) == (300, 200)
    assert found == 0.98
    assert bbox["left"] == 0.2

    assert _parse_box({"box": None, "found": 0.31}) is None

    gg = parse_groundgui_output('<tool_call>\n{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [764, 850]}}\n</tool_call>')
    assert gg == ("left_click", 764, 850)
    assert parse_groundgui_output("not json at all") is None
    assert "computer_use" in GROUNDGUI_DESKTOP_SYSTEM_PROMPT


def test_hybrid_reflex_matches_safe_and_rejects_compound() -> None:
    ws = match_hybrid_reflex("switch to workspace 3")
    assert ws is not None and ws.kind == "workspace" and ws.hypr_args == ("hyprctl", "dispatch", "workspace", "3")

    cl = match_hybrid_reflex("clear the overlay")
    assert cl is not None and cl.command_line == "clear"

    url = match_hybrid_reflex("open https://example.com")
    assert url is not None and url.command_line == 'open_url "https://example.com"'

    app = match_hybrid_reflex("open chromium")
    assert app is not None and app.command_line == 'open_app "chromium"'

    clients = [{"class": "chromium", "title": "Docs", "address": "0xabc123"}]
    foc = match_hybrid_reflex("focus browser", clients=clients)
    assert foc is not None and foc.hypr_args == ("hyprctl", "dispatch", "focuswindow", "address:0xabc123")

    # Compound / ambiguous requests MUST fall through to VLM/decision model.
    assert match_hybrid_reflex("open chromium and search cats") is None
    assert match_hybrid_reflex("switch to workspace 1 then click save") is None
    assert match_hybrid_reflex("focus foo", clients=[
        {"class": "foo", "title": "1", "address": "0x1"},
        {"class": "foo", "title": "2", "address": "0x2"},
    ]) is None


def test_fuzzy_atspi_control_exact_and_unique_partial() -> None:
    nodes = [
        A11yControl(name="Export CSV", role="push button", x=760, y=227, w=80, h=30),
        A11yControl(name="Cancel", role="push button", x=640, y=850, w=80, h=30),
        A11yControl(name="Save Draft", role="push button", x=200, y=850, w=80, h=30),
        A11yControl(name="Save Changes", role="push button", x=890, y=850, w=80, h=30),
    ]
    assert find_fuzzy_atspi_control("export csv", nodes) == nodes[0]
    assert find_fuzzy_atspi_control("export", nodes) == nodes[0]
    # Ambiguous partial ("save" matches two nodes) must return None.
    assert find_fuzzy_atspi_control("save", nodes) is None


class _FakeSystemOne:
    def __init__(self, triage: TriageDecision | None, verify: VerifyDecision | None = None) -> None:
        self.base_url = "http://127.0.0.1:18495"
        self.last_elapsed_ms = 189.0
        self._triage = triage
        self._verify = verify

    async def is_ready(self, *, max_age_s: float = 3.0) -> bool:
        return True

    async def triage_turn(self, *args, **kwargs):
        return self._triage

    async def locate_box(self, *args, **kwargs) -> BoxDecision | None:
        return None

    async def verify_completion(self, *args, **kwargs):
        return self._verify

    async def aclose(self) -> None:
        return None


class _FakeGrounder:
    def __init__(self, res: GroundResult | None = None) -> None:
        self.base_url = "http://127.0.0.1:18496"
        self.last_elapsed_ms = 350.0
        self._res = res
        self.called = 0

    async def is_ready(self, *, max_age_s: float = 3.0) -> bool:
        return True

    async def ground_action(self, *args, **kwargs):
        self.called += 1
        return self._res

    async def aclose(self) -> None:
        return None


def test_router_d1_direct_click_and_groundgui_fallback_and_verify() -> None:
    async def run() -> None:
        frame = _dummy_frame()

        # 1. Direct Tier 1 d1-2B box hit skips GroundGUI entirely
        g1 = _FakeGrounder(GroundResult(x_norm=100, y_norm=100, action="left_click", raw="", elapsed_ms=350.0))
        r1 = SkydiveDecisionRouter(
            systemone=_FakeSystemOne(
                TriageDecision("gui_click", 0.91, "safe", 0.95, True, 1.0, 764, 850, 0.99, 189.0),
                VerifyDecision(True, 0.94, False, 0.03, 180.0),
            ),
            grounder=g1,
        )
        p1 = await r1.try_fast_turn("Click the Delete Account button", frame, coord_space="normalized")
        assert p1.handled and p1.tier == "d1_box" and p1.command_lines == ["click 764 850"]
        assert g1.called == 0

        skip, _, _ = await r1.try_fast_verify("Click Export CSV", "click 764 850 -> OK", frame)
        assert skip is True

        # 2. Low d1-2B box confidence falls back to Tier 2 GroundGUI-8B
        g2 = _FakeGrounder(GroundResult(x_norm=500, y_norm=400, action="left_click", raw="", elapsed_ms=345.0))
        r2 = SkydiveDecisionRouter(
            systemone=_FakeSystemOne(
                TriageDecision("gui_click", 0.88, "safe", 0.92, True, 1.0, None, None, 0.30, 195.0),
                VerifyDecision(False, 0.40, True, 0.60, 182.0),
            ),
            grounder=g2,
        )
        p2 = await r2.try_fast_turn("Click the tiny gear icon", frame, coord_space="normalized")
        assert p2.handled and p2.tier == "groundgui" and p2.command_lines == ["click 500 400"]
        assert g2.called == 1

        skip2, _, _ = await r2.try_fast_verify("Click icon", "click 500 400 -> OK", frame)
        assert skip2 is False

        # 3. Proactive screen noise filtered to noop in Tier 1
        r3 = SkydiveDecisionRouter(
            systemone=_FakeSystemOne(TriageDecision("noop", 0.80, "safe", 0.99, False, 0.12, None, None, 0.0, 170.0)),
            grounder=_FakeGrounder(),
        )
        p3 = await r3.try_fast_turn("proactive", frame, is_proactive=True)
        assert p3.handled and p3.tier == "d1_noop" and p3.command_lines == ["noop"]

        # 4. CLI task gets HybridCUA router hint for Tier 3
        r4 = SkydiveDecisionRouter(
            systemone=_FakeSystemOne(TriageDecision("cli_task", 0.92, "safe", 0.97, True, 1.0, None, None, 0.0, 190.0)),
            grounder=_FakeGrounder(),
        )
        p4 = await r4.try_fast_turn("Show git status of my repo", frame)
        assert not p4.handled and "escalate" in p4.router_hint

    asyncio.run(run())


def test_gpu_slot_serializes_concurrent_coroutines() -> None:
    async def run() -> None:
        active = 0
        max_active = 0

        async def worker() -> None:
            nonlocal active, max_active
            async with gpu_slot():
                active += 1
                max_active = max(max_active, active)
                await asyncio.sleep(0.02)
                active -= 1

        await asyncio.gather(worker(), worker(), worker())
        assert max_active == 1

    asyncio.run(run())
