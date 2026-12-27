"""Smart reflection gating, token capping, and cancellable execution helpers."""
from __future__ import annotations

import asyncio
import re
from contextlib import contextmanager
from typing import Any, Awaitable, Iterator, TypeVar

T = TypeVar("T")

SMART_REFLECT_MAX_TOKENS = 768
MIN_REFLECT_MAX_TOKENS = 64

_PROGRESS_DONE_RE = re.compile(
    r"\b(started|in progress|level\s*1|round\s*1|opened|launched|loaded|ready to begin|now playing)\b",
    re.I,
)
_ONGOING_GOAL_RE = re.compile(
    r"\b(play|keep|watch|follow|track|match|hold|until|complete|finish|beat|win|solve|draw|monitor|continu|game|quiz|round|level|song|rhythm)\b",
    re.I,
)


def is_premature_done(step: int, done_text: str, goal: str) -> bool:
    """Return True if a fast `done` emission appears premature for an ongoing/multi-step task."""
    if step <= 3:
        return True
    done_s = (done_text or "").strip()
    goal_s = (goal or "").strip()
    if done_s and _PROGRESS_DONE_RE.search(done_s) and _ONGOING_GOAL_RE.search(goal_s):
        return True
    return False


def effective_reflect_max_tokens(reflect_mode: str, configured_max_tokens: int) -> int:
    """Return the token budget for slow reflection, capping smart mode to 512 tokens."""
    budget = max(MIN_REFLECT_MAX_TOKENS, int(configured_max_tokens))
    if (reflect_mode or "").strip().lower() == "smart":
        return min(budget, SMART_REFLECT_MAX_TOKENS)
    return budget


@contextmanager
def smart_reflect_token_guard(llm_cfg: Any, reflect_mode: str) -> Iterator[int]:
    """Temporarily cap `llm_cfg.reflect_max_tokens` when `reflect_mode == 'smart'`."""
    if llm_cfg is None or not hasattr(llm_cfg, "reflect_max_tokens"):
        yield effective_reflect_max_tokens(reflect_mode, SMART_REFLECT_MAX_TOKENS)
        return
    original = int(getattr(llm_cfg, "reflect_max_tokens", SMART_REFLECT_MAX_TOKENS))
    capped = effective_reflect_max_tokens(reflect_mode, original)
    if capped != original:
        llm_cfg.reflect_max_tokens = capped
    try:
        yield capped
    finally:
        if capped != original:
            llm_cfg.reflect_max_tokens = original


def should_trigger_slow_reflect(
    *,
    reflect_mode: str,
    fast_stopped: bool,
    in_reflex_burst: bool = False,
    fast_escalated: bool = False,
    had_error: bool = False,
    repeated_same_action: bool = False,
    cycle_len: int = 0,
    visual_diff_ratio: float | None = None,
    symbolic_constraint_update: bool = False,
    fast_emitted_done: bool = False,
    premature_done: bool = False,
    verify_ok: bool | None = None,
    empty_stop: bool = False,
    fast_gave_up_noop: bool = False,
    any_overlay_only: bool = False,
    proactive_pure_speech: bool = False,
) -> tuple[bool, str]:
    """Decide whether to invoke slow reflection and return `(should_reflect, reason)`."""
    if proactive_pure_speech:
        return False, "proactive_pure_speech"
    if any_overlay_only and not had_error and not fast_escalated:
        return False, "overlay_only"

    if visual_diff_ratio is not None and visual_diff_ratio >= 0.004:
        repeated_same_action = False
        cycle_len = 0

    hard_trigger = (
        fast_escalated
        or had_error
        or cycle_len > 0
        or repeated_same_action
        or symbolic_constraint_update
    )
    if in_reflex_burst and not hard_trigger:
        return False, "active_reflex_burst"
    if not fast_stopped and not (fast_escalated or had_error or symbolic_constraint_update):
        return False, "burst_active"

    if (reflect_mode or "").strip().lower() == "always":
        return True, "reflect_mode_always"
    if fast_escalated:
        return True, "escalate"
    if had_error:
        return True, "action_error"
    if cycle_len > 0 or repeated_same_action:
        return True, "cycle_or_stuck"
    if symbolic_constraint_update:
        return True, "symbolic_constraint_update"
    if fast_gave_up_noop:
        return True, "fast_noop"
    if empty_stop:
        return True, "empty_stop"
    if fast_emitted_done and premature_done:
        return True, "premature_done"
    if verify_ok is True:
        return False, "fast_verify_ok"
    if fast_emitted_done:
        return True, "unverified_completion"
    return False, "no_reflect_trigger"


async def run_cancellable_reflect(
    coro: Awaitable[T],
    cancel_event: asyncio.Event,
    *,
    reason: str = "cancelled_by_new_input",
) -> T:
    """Await a slow reflection coroutine, aborting immediately if `cancel_event` fires."""
    if cancel_event.is_set():
        # Close coroutine cleanly to avoid "coroutine was never awaited" warnings.
        if hasattr(coro, "close"):
            coro.close()  # type: ignore[union-attr]
        raise asyncio.CancelledError(reason)

    reflect_task: asyncio.Task[T] = asyncio.ensure_future(coro)
    cancel_task = asyncio.create_task(cancel_event.wait())
    try:
        done, pending = await asyncio.wait(
            {reflect_task, cancel_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if cancel_task in done and not reflect_task.done():
            reflect_task.cancel()
            await asyncio.gather(reflect_task, return_exceptions=True)
            raise asyncio.CancelledError(reason)
        if not cancel_task.done():
            cancel_task.cancel()
            await asyncio.gather(cancel_task, return_exceptions=True)
        return reflect_task.result()
    except asyncio.CancelledError:
        for t in (reflect_task, cancel_task):
            if not t.done():
                t.cancel()
        await asyncio.gather(reflect_task, cancel_task, return_exceptions=True)
        raise
