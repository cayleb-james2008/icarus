"""Deictic keyframe strip builder: window fetch, visual dedup, and timestamp badge stamping."""
from __future__ import annotations

import io
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..types import ScreenFrame

_THUMB_SIZE = (64, 36)
_DEFAULT_PRE_S = 4.0
_DEFAULT_POST_S = 0.25
_DEFAULT_MAX_FRAMES = 3
_DEFAULT_DEDUP_MAD = 4.0


def _gray_thumb_64x36(entry: Any) -> np.ndarray | None:
    """Return a `(36, 64)` float32 grayscale thumbnail for visual deduplication."""
    raw_thumb = getattr(entry, "thumb", None)
    if raw_thumb is not None:
        arr = np.asarray(raw_thumb, dtype=np.float32)
        if arr.ndim == 2 and arr.shape == (_THUMB_SIZE[1], _THUMB_SIZE[0]):
            return arr
        if arr.ndim == 3 and arr.shape[:2] == (_THUMB_SIZE[1], _THUMB_SIZE[0]):
            return np.mean(arr, axis=2, dtype=np.float32)
    frame = getattr(entry, "frame", None)
    jpeg_bytes = getattr(frame, "jpeg_bytes", None)
    if jpeg_bytes:
        try:
            with Image.open(io.BytesIO(jpeg_bytes)) as img:
                gray = img.convert("L").resize(_THUMB_SIZE, Image.Resampling.BILINEAR)
                return np.asarray(gray, dtype=np.float32)
        except Exception:
            pass
    if raw_thumb is not None:
        arr = np.asarray(raw_thumb, dtype=np.float32)
        if arr.ndim == 3:
            arr = np.mean(arr, axis=2, dtype=np.float32)
        if arr.ndim == 2 and arr.size > 0:
            try:
                pil_img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L")
                return np.asarray(pil_img.resize(_THUMB_SIZE, Image.Resampling.BILINEAR), dtype=np.float32)
            except Exception:
                return None
    return None


def _is_visually_distinct(
    thumb: np.ndarray | None,
    reference: np.ndarray | None,
    threshold: float,
) -> bool:
    if thumb is None or reference is None or thumb.shape != reference.shape:
        return True
    return float(np.mean(np.abs(thumb - reference))) >= threshold


def format_deictic_label(dt_s: float, *, is_onset: bool = False) -> str:
    """Format a compact relative timestamp badge label."""
    if is_onset or abs(dt_s) < 0.05:
        return "ONSET 0.0s"
    return f"{dt_s:+.1f}s"


def _load_badge_font(height: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_size = max(12, min(28, int(round(height * 0.028))))
    try:
        return ImageFont.load_default(size=font_size)
    except TypeError:
        return ImageFont.load_default()


def stamp_timestamp_badge(
    frame: ScreenFrame,
    label: str,
    *,
    is_onset: bool = False,
    jpeg_quality: int = 85,
    max_edge: int | None = None,
) -> ScreenFrame:
    """Return a copy of `frame` with a high-contrast top-left timestamp badge stamped onto its JPEG."""
    with Image.open(io.BytesIO(frame.jpeg_bytes)) as raw:
        img = raw.convert("RGB")
    if max_edge is not None and max_edge > 0 and max(img.width, img.height) > max_edge:
        scale = max_edge / float(max(img.width, img.height))
        img = img.resize(
            (max(1, int(round(img.width * scale))), max(1, int(round(img.height * scale)))),
            Image.Resampling.LANCZOS,
        )
    draw = ImageDraw.Draw(img)
    font = _load_badge_font(img.height)
    pad_x, pad_y = 8, 5
    margin = 8
    bbox = draw.textbbox((0, 0), label, font=font)
    text_w = max(1, bbox[2] - bbox[0])
    text_h = max(1, bbox[3] - bbox[1])
    box = (margin, margin, margin + text_w + pad_x * 2, margin + text_h + pad_y * 2)
    border_color = (255, 210, 0) if is_onset else (240, 240, 240)
    text_color = (255, 224, 64) if is_onset else (255, 255, 255)
    draw.rectangle(box, fill=(10, 10, 14), outline=border_color, width=2)
    draw.text((box[0] + pad_x, box[1] + pad_y - bbox[1]), label, fill=text_color, font=font)

    out = io.BytesIO()
    img.save(out, format="JPEG", quality=int(jpeg_quality))
    return ScreenFrame(
        jpeg_bytes=out.getvalue(),
        width=img.width,
        height=img.height,
        seq=frame.seq,
        ts=frame.ts,
        mime_type="image/jpeg",
        saved_path=None,
        display_bounds=frame.display_bounds,
        display_id=frame.display_id,
    )


def select_distinct_deictic_entries(
    entries: list[Any],
    onset_mono: float,
    *,
    max_frames: int = _DEFAULT_MAX_FRAMES,
    dedup_mad: float = _DEFAULT_DEDUP_MAD,
) -> list[tuple[Any, str, bool]]:
    """Deduplicate frames across a window while always prioritizing the onset frame."""
    valid = [e for e in entries if getattr(e, "frame", None) is not None]
    if not valid:
        return []
    limit = max(1, int(max_frames))
    onset_entry = min(valid, key=lambda e: abs(float(e.t_mono) - onset_mono))
    onset_t = float(onset_entry.t_mono)
    onset_thumb = _gray_thumb_64x36(onset_entry)

    if limit == 1:
        return [(onset_entry, format_deictic_label(onset_t - onset_mono, is_onset=True), True)]

    preceding: list[tuple[Any, np.ndarray | None]] = []
    last_kept_thumb: np.ndarray | None = None
    for entry in sorted(valid, key=lambda e: float(e.t_mono)):
        if float(entry.t_mono) >= onset_t or entry is onset_entry:
            continue
        thumb = _gray_thumb_64x36(entry)
        if not _is_visually_distinct(thumb, onset_thumb, dedup_mad):
            continue
        if last_kept_thumb is not None and not _is_visually_distinct(thumb, last_kept_thumb, dedup_mad):
            continue
        preceding.append((entry, thumb))
        last_kept_thumb = thumb

    max_prev = limit - 1
    if len(preceding) > max_prev:
        if max_prev == 1:
            chosen_prev = [preceding[0][0]]
        else:
            idxs = np.linspace(0, len(preceding) - 1, num=max_prev)
            picked: list[Any] = []
            seen: set[int] = set()
            for raw_idx in idxs:
                idx = int(round(float(raw_idx)))
                if idx not in seen:
                    seen.add(idx)
                    picked.append(preceding[idx][0])
            chosen_prev = picked
    else:
        chosen_prev = [e for e, _ in preceding]

    selected: list[tuple[Any, str, bool]] = []
    for entry in chosen_prev:
        dt = float(entry.t_mono) - onset_mono
        selected.append((entry, format_deictic_label(dt, is_onset=False), False))
    selected.append((onset_entry, format_deictic_label(onset_t - onset_mono, is_onset=True), True))
    return selected


def build_deictic_strip(
    frame_ring: Any,
    onset_mono: float | None,
    *,
    pre_s: float = _DEFAULT_PRE_S,
    post_s: float = _DEFAULT_POST_S,
    max_frames: int = _DEFAULT_MAX_FRAMES,
    dedup_mad: float = _DEFAULT_DEDUP_MAD,
) -> list[tuple[ScreenFrame, str]]:
    """Pull frames across `[onset_mono - 4.0, onset_mono + 0.25]`, dedup, and stamp timestamp badges."""
    if frame_ring is None or onset_mono is None:
        return []
    target = float(onset_mono)
    try:
        entries = frame_ring.window(target - float(pre_s), target + float(post_s), max_frames=240)
    except Exception:
        return []
    selected = select_distinct_deictic_entries(
        list(entries or ()),
        target,
        max_frames=max_frames,
        dedup_mad=dedup_mad,
    )
    out: list[tuple[ScreenFrame, str]] = []
    for entry, label, is_onset in selected:
        frame = entry.frame
        if isinstance(frame, ScreenFrame) and frame.jpeg_bytes:
            try:
                stamped = stamp_timestamp_badge(
                    frame,
                    label,
                    is_onset=is_onset,
                    jpeg_quality=85 if is_onset else 75,
                    max_edge=None if is_onset else 640,
                )
            except Exception:
                stamped = frame
            out.append((stamped, label))
        elif frame is not None:
            out.append((frame, label))
    return out
