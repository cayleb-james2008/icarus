"""Black-box automated benchmark suite for Icarus vs ChatGPT Skydive."""
from __future__ import annotations

ALL_TASKS: tuple[str, ...] = (
    "cups",
    "penguin",
    "that",
    "chorus",
    "foley",
    "stop",
    "studio",
    "courier",
    "festival",
    "duet",
    "desk",
    "mask",
    "robot",
)

# Published ChatGPT Skydive per-task scores (0-1000 scale, Skydive-Arena leaderboard).
SKYDIVE_SCORES: dict[str, int] = {
    "cups": 768,
    "penguin": 716,
    "that": 994,
    "chorus": 430,
    "foley": 938,
    "stop": 972,
    "studio": 938,
    "courier": 1000,
    "festival": 982,
    "duet": 754,
    "desk": 989,
    "mask": 799,
    "robot": 311,
}

SKYDIVE_AVG: float = 814.7
