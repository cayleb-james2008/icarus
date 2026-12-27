"""Cairo shape primitives, eased animations, and cursors for the click-through overlay."""
from __future__ import annotations

import math, time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
try:
    import cairo  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - system python3 provides pycairo
    cairo = None  # type: ignore[assignment]
if TYPE_CHECKING:
    import cairo  # noqa: F401

_COLORS: dict[str, tuple[float, float, float]] = {
    "cyan": (0.22, 0.74, 0.97), "sky": (0.22, 0.74, 0.97), "blue": (0.22, 0.74, 0.97),
    "emerald": (0.20, 0.83, 0.60), "mint": (0.20, 0.83, 0.60), "green": (0.20, 0.83, 0.60),
    "amber": (0.98, 0.75, 0.14), "gold": (0.98, 0.75, 0.14), "yellow": (0.98, 0.75, 0.14),
    "rose": (0.97, 0.44, 0.44), "red": (0.97, 0.44, 0.44), "orange": (0.98, 0.57, 0.24),
    "violet": (0.65, 0.55, 0.98), "purple": (0.65, 0.55, 0.98), "white": (0.95, 0.96, 0.97),
}


def rgb(name: str | None) -> tuple[float, float, float]:
    s = (name or "cyan").strip().lower()
    if s in _COLORS: return _COLORS[s]
    if s.startswith("#") and len(s) == 7:
        try: return (int(s[1:3], 16) / 255.0, int(s[3:5], 16) / 255.0, int(s[5:7], 16) / 255.0)
        except ValueError: pass
    return _COLORS["cyan"]


def ease_out_cubic(t: float) -> float: return 1.0 - (1.0 - max(0.0, min(1.0, t))) ** 3


def ease_out_back(t: float) -> float:
    x = max(0.0, min(1.0, t)); return 1.0 + 2.70158 * ((x - 1.0) ** 3) + 1.70158 * ((x - 1.0) ** 2)


def round_rect(cr: cairo.Context, x: float, y: float, w: float, h: float, r: float) -> None:
    rad = max(0.0, min(r, w / 2.0, h / 2.0))
    cr.new_sub_path()
    cr.arc(x + w - rad, y + rad, rad, -math.pi / 2, 0)
    cr.arc(x + w - rad, y + h - rad, rad, 0, math.pi / 2)
    cr.arc(x + rad, y + h - rad, rad, math.pi / 2, math.pi)
    cr.arc(x + rad, y + rad, rad, math.pi, 3 * math.pi / 2)
    cr.close_path()


def _stroke_poly(cr: cairo.Context, pts: list[tuple[float, float]]) -> None:
    cr.move_to(*pts[0])
    for px, py in pts[1:]:
        cr.line_to(px, py)
    cr.stroke()


def ink_to_overlay_event(d: dict[str, Any]) -> dict[str, Any] | None:
    """Normalize any `/v1/session` `ink.draw` payload into an overlay event dict."""
    shape, p = str(d.get("shape") or "").lower(), d.get("params") or {}
    if shape == "clear":
        return {"kind": "clear"}
    base: dict[str, Any] = {"color": str(d.get("color") or "cyan"), "width": float(p.get("width", d.get("width", 3.0)))}
    if d.get("ttl_ms") is not None:
        base["ttl_s"] = max(0.5, float(d["ttl_ms"]) / 1000.0)
    pts = [(float(pt[0]), float(pt[1])) for pt in (p.get("norm_points") or []) if len(pt) >= 2]
    if shape == "caption":
        return {**base, "kind": "caption", "text": str(p.get("text") or "")}
    if shape == "label":
        return {**base, "kind": "label", "x": float(p.get("nx", p.get("x", 0.5))), "y": float(p.get("ny", p.get("y", 0.5))), "text": str(p.get("text") or "")}
    if shape == "badge":
        return {**base, "kind": "badge", "x": float(p.get("nx", p.get("x", 0.5))), "y": float(p.get("ny", p.get("y", 0.5))), "number": p.get("number"), "text": str(p.get("text") or "")}
    if shape in ("pen", "marker"):
        return {**base, "kind": shape, "points": pts} if len(pts) >= 2 else None
    if shape == "arrow":
        if len(pts) >= 2:
            return {**base, "kind": "arrow", "points": pts}
        return {**base, "kind": "arrow", "x": float(p.get("nx", p.get("x", 0.3))), "y": float(p.get("ny", p.get("y", 0.3))), "w": float(p.get("nw", p.get("w", 0.15))), "h": float(p.get("nh", p.get("h", 0.12)))}
    if shape in ("circle", "ellipse", "box", "spotlight"):
        if pts:
            xs, ys = [q[0] for q in pts], [q[1] for q in pts]
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
            if shape in ("circle", "ellipse"):
                return {**base, "kind": shape, "x": (x0 + x1) / 2.0, "y": (y0 + y1) / 2.0, "w": max(0.02, (x1 - x0) / 2.0), "h": max(0.02, (y1 - y0) / 2.0), "angle": float(p.get("angle", 0.0))}
            if shape == "spotlight":
                return {**base, "kind": "spotlight", "x": (x0 + x1) / 2.0, "y": (y0 + y1) / 2.0, "w": max(0.04, x1 - x0), "h": max(0.04, y1 - y0)}
            return {**base, "kind": "box", "x": x0, "y": y0, "w": max(0.02, x1 - x0), "h": max(0.02, y1 - y0)}
        return {**base, "kind": shape, "x": float(p.get("nx", p.get("x", 0.5))), "y": float(p.get("ny", p.get("y", 0.5))), "w": float(p.get("nw", p.get("w", p.get("rx", p.get("r", 0.08))))), "h": float(p.get("nh", p.get("h", p.get("ry", 0.08)))), "angle": float(p.get("angle", 0.0))}
    return None


@dataclass
class Annotation:
    kind: str  # pen|marker|box|circle|ellipse|arrow|spotlight|badge|label|caption
    points: list[tuple[float, float]] = field(default_factory=list)
    x: float = 0.0; y: float = 0.0; w: float = 0.0; h: float = 0.0; angle: float = 0.0
    text: str = ""; number: int | None = None; color: str = "cyan"
    width: float = 3.0; glow: bool = True
    created_at: float = field(default_factory=time.monotonic)
    ttl_s: float = 8.0; draw_s: float = 0.32


@dataclass
class ClickRipple:
    x: float; y: float; color: str = "cyan"
    created_at: float = field(default_factory=time.monotonic); duration_s: float = 0.55


@dataclass
class CursorTrailPoint:
    x: float; y: float; ts: float = field(default_factory=time.monotonic)


def draw_annotation(cr: cairo.Context, a: Annotation, w: int, h: int, now: float) -> None:
    age = max(0.0, now - a.created_at)
    alpha = min(1.0, max(0.0, (a.ttl_s - age) / 1.0)) * min(1.0, age / 0.10 if age < 0.10 else 1.0)
    p, pop, (r, g, b), k = ease_out_cubic(age / max(0.05, a.draw_s)), ease_out_back(age / max(0.05, a.draw_s * 0.85)), rgb(a.color), a.kind
    if k == "spotlight": _draw_spotlight(cr, a, w, h, r, g, b, alpha, p)
    elif k in ("pen", "marker") and len(a.points) >= 2: _draw_stroke(cr, a, w, h, r, g, b, alpha, p)
    elif k == "box": _draw_box(cr, a, w, h, r, g, b, alpha, p)
    elif k == "circle": _draw_circle(cr, a, w, h, r, g, b, alpha, p)
    elif k == "ellipse": _draw_ellipse(cr, a, w, h, r, g, b, alpha, p)
    elif k == "arrow": _draw_arrow(cr, a, w, h, r, g, b, alpha, p)
    elif k == "badge": _draw_badge(cr, a, w, h, r, g, b, alpha, pop)
    elif k == "label" and a.text: _draw_label(cr, a, w, h, r, g, b, alpha, p)
    elif k == "caption" and a.text: _draw_caption(cr, a, w, h, alpha, p)


def _draw_spotlight(cr: cairo.Context, a: Annotation, w: int, h: int, r: float, g: float, b: float, alpha: float, p: float) -> None:
    bw, bh = max(44.0, a.w * w), max(34.0, a.h * h)
    bx, by = a.x * w - bw / 2.0, a.y * h - bh / 2.0
    cr.save(); cr.set_fill_rule(cairo.FILL_RULE_EVEN_ODD); cr.rectangle(0, 0, w, h)
    round_rect(cr, bx, by, bw, bh, 14.0); cr.set_source_rgba(0.03, 0.04, 0.06, 0.56 * alpha * p); cr.fill(); cr.restore()
    if a.glow:
        round_rect(cr, bx - 2.0, by - 2.0, bw + 4.0, bh + 4.0, 16.0)
        cr.set_source_rgba(r, g, b, 0.22 * alpha * p); cr.set_line_width(6.0); cr.stroke()
    round_rect(cr, bx, by, bw, bh, 14.0); cr.set_source_rgba(r, g, b, 0.90 * alpha * p); cr.set_line_width(2.0); cr.stroke()


def _draw_box(cr: cairo.Context, a: Annotation, w: int, h: int, r: float, g: float, b: float, alpha: float, p: float) -> None:
    bx, by, bw, bh = a.x * w, a.y * h, max(28.0, a.w * w), max(28.0, a.h * h)
    if a.glow:
        round_rect(cr, bx - 1.5, by - 1.5, bw + 3.0, bh + 3.0, 13.5)
        cr.set_source_rgba(r, g, b, 0.20 * alpha * p); cr.set_line_width(a.width + 5.0); cr.stroke()
    round_rect(cr, bx, by, bw, bh, 12.0); cr.set_source_rgba(r, g, b, 0.11 * alpha * p); cr.fill_preserve()
    cr.set_source_rgba(r, g, b, 0.94 * alpha * p); cr.set_line_width(max(1.8, a.width)); cr.stroke()


def _draw_circle(cr: cairo.Context, a: Annotation, w: int, h: int, r: float, g: float, b: float, alpha: float, p: float) -> None:
    cx, cy, rad, sweep = a.x * w, a.y * h, max(20.0, a.w * min(w, h)), math.tau * max(0.05, p)
    cr.set_line_cap(cairo.LINE_CAP_ROUND)
    cr.new_path(); cr.set_source_rgba(r, g, b, 0.10 * alpha * p); cr.arc(cx, cy, rad, 0, math.tau); cr.fill()
    if a.glow:
        cr.new_path(); cr.set_source_rgba(r, g, b, 0.22 * alpha); cr.set_line_width(a.width + 6.0); cr.arc(cx, cy, rad, -math.pi / 2, -math.pi / 2 + sweep); cr.stroke()
    cr.new_path(); cr.set_source_rgba(r, g, b, 0.95 * alpha); cr.set_line_width(max(2.0, a.width)); cr.arc(cx, cy, rad, -math.pi / 2, -math.pi / 2 + sweep); cr.stroke()


def _draw_ellipse(cr: cairo.Context, a: Annotation, w: int, h: int, r: float, g: float, b: float, alpha: float, p: float) -> None:
    cx, cy, rx, ry, ang, sweep = a.x * w, a.y * h, max(22.0, a.w * w), max(16.0, a.h * h), math.radians(a.angle), math.tau * max(0.05, p)
    def _path(end: float) -> None:
        cr.save(); cr.translate(cx, cy); cr.rotate(ang); cr.scale(rx, ry); cr.new_path(); cr.arc(0, 0, 1.0, -math.pi / 2, -math.pi / 2 + end); cr.restore()
    cr.set_line_cap(cairo.LINE_CAP_ROUND); _path(math.tau); cr.set_source_rgba(r, g, b, 0.10 * alpha * p); cr.fill()
    if a.glow:
        _path(sweep); cr.set_source_rgba(r, g, b, 0.22 * alpha); cr.set_line_width(a.width + 6.0); cr.stroke()
    _path(sweep); cr.set_source_rgba(r, g, b, 0.96 * alpha); cr.set_line_width(max(2.2, a.width)); cr.stroke()


def _draw_arrow(cr: cairo.Context, a: Annotation, w: int, h: int, r: float, g: float, b: float, alpha: float, p: float) -> None:
    x0, y0 = (a.points[0][0] * w, a.points[0][1] * h) if len(a.points) >= 2 else (a.x * w, a.y * h)
    x1, y1 = (a.points[-1][0] * w, a.points[-1][1] * h) if len(a.points) >= 2 else ((a.x + a.w) * w, (a.y + a.h) * h)
    dx, dy = x1 - x0, y1 - y0
    dist = math.hypot(dx, dy)
    if dist < 4.0: return
    curve = min(44.0, dist * 0.16)
    cx, cy = (x0 + x1) * 0.5 - (dy / dist) * curve, (y0 + y1) * 0.5 + (dx / dist) * curve
    pts = [((1 - t) ** 2 * x0 + 2 * (1 - t) * t * cx + t**2 * x1, (1 - t) ** 2 * y0 + 2 * (1 - t) * t * cy + t**2 * y1) for t in (i / 28 for i in range(max(1, int(round(28 * p))) + 1))]
    cr.set_line_cap(cairo.LINE_CAP_ROUND); cr.set_line_join(cairo.LINE_JOIN_ROUND)
    if a.glow:
        cr.set_source_rgba(r, g, b, 0.24 * alpha); cr.set_line_width(a.width + 7.0); _stroke_poly(cr, pts)
    cr.set_source_rgba(r, g, b, 0.96 * alpha); cr.set_line_width(max(2.6, a.width)); _stroke_poly(cr, pts)
    tx, ty = pts[-1]; px, py = pts[-2]
    ang, head = math.atan2(ty - py, tx - px), 15.0 + a.width * 1.1
    cr.new_path(); cr.move_to(tx, ty)
    for da, k in ((-0.48, 1.0), (0.0, 0.62), (0.48, 1.0)): cr.line_to(tx - head * k * math.cos(ang + da), ty - head * k * math.sin(ang + da))
    cr.close_path(); cr.set_source_rgba(r, g, b, 0.98 * alpha); cr.fill()


def _draw_stroke(cr: cairo.Context, a: Annotation, w: int, h: int, r: float, g: float, b: float, alpha: float, p: float) -> None:
    pts = [(px * w, py * h) for px, py in a.points[:max(2, int(round(len(a.points) * p)))]]
    cr.set_line_cap(cairo.LINE_CAP_ROUND); cr.set_line_join(cairo.LINE_JOIN_ROUND)
    if a.kind == "marker":
        cr.set_line_width(max(12.0, a.width * 3.8)); cr.set_source_rgba(r, g, b, 0.30 * alpha); _stroke_poly(cr, pts); return
    if a.glow:
        cr.set_source_rgba(r, g, b, 0.18 * alpha); cr.set_line_width(a.width + 5.0); _stroke_poly(cr, pts)
    n = max(1, len(pts) - 1)
    for i in range(n):
        cr.set_line_width(max(1.2, a.width * (0.55 + 0.45 * math.sin((i / n) * math.pi))))
        cr.set_source_rgba(r, g, b, 0.94 * alpha); cr.move_to(*pts[i]); cr.line_to(*pts[i + 1]); cr.stroke()


def _draw_badge(cr: cairo.Context, a: Annotation, w: int, h: int, r: float, g: float, b: float, alpha: float, pop: float) -> None:
    lbl = str(a.number) if a.number is not None else (a.text or "1")
    rad = 15.0 if len(lbl) <= 2 else 18.0
    cr.save(); cr.translate(a.x * w, a.y * h); cr.scale(max(0.3, pop), max(0.3, pop))
    cr.new_path(); cr.set_source_rgba(0, 0, 0, 0.40 * alpha); cr.arc(0, 2.5, rad + 1.0, 0, math.tau); cr.fill()
    cr.new_path(); cr.set_source_rgba(r, g, b, 0.96 * alpha); cr.arc(0, 0, rad, 0, math.tau); cr.fill_preserve()
    cr.set_source_rgba(1.0, 1.0, 1.0, 0.85 * alpha); cr.set_line_width(2.0); cr.stroke()
    cr.select_font_face("Geist Mono", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    cr.set_font_size(14.0 if len(lbl) <= 2 else 12.0); ext = cr.text_extents(lbl)
    cr.set_source_rgba(0.05, 0.06, 0.09, 0.98 * alpha)
    cr.move_to(-ext.width / 2.0 - ext.x_bearing, -ext.height / 2.0 - ext.y_bearing); cr.show_text(lbl); cr.restore()


def _draw_label(cr: cairo.Context, a: Annotation, w: int, h: int, r: float, g: float, b: float, alpha: float, p: float) -> None:
    cr.select_font_face("Geist", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL); cr.set_font_size(13.5); ext = cr.text_extents(a.text)
    bw, bh = ext.width + 39.0, max(28.0, ext.height + 14.0)
    bx, by = max(12.0, min(w - bw - 12.0, a.x * w - bw / 2.0)), max(12.0, min(h - bh - 12.0, a.y * h + (1.0 - p) * 6.0 - bh - 10.0))
    round_rect(cr, bx, by + 2.0, bw, bh, bh / 2.0); cr.set_source_rgba(0, 0, 0, 0.34 * alpha); cr.fill()
    round_rect(cr, bx, by, bw, bh, bh / 2.0); cr.set_source_rgba(0.06, 0.07, 0.10, 0.90 * alpha); cr.fill_preserve()
    cr.set_source_rgba(1.0, 1.0, 1.0, 0.15 * alpha); cr.set_line_width(1.0); cr.stroke()
    cr.new_path(); cr.set_source_rgba(r, g, b, 0.96 * alpha); cr.arc(bx + 16.0, by + bh / 2.0, 3.6, 0, math.tau); cr.fill()
    cr.set_source_rgba(0.95, 0.96, 0.98, alpha); cr.move_to(bx + 26.0, by + bh / 2.0 - ext.height / 2.0 - ext.y_bearing); cr.show_text(a.text)


def _draw_caption(cr: cairo.Context, a: Annotation, w: int, h: int, alpha: float, p: float) -> None:
    txt = a.text.strip()[:117] + "…" if len(a.text.strip()) > 120 else a.text.strip()
    cr.select_font_face("Geist", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL); cr.set_font_size(15.0); ext = cr.text_extents(txt)
    bw, bh = min(w - 80.0, ext.width + 40.0), max(42.0, ext.height + 22.0)
    bx, by = (w - bw) / 2.0, h - bh - 92.0 + (1.0 - p) * 10.0
    round_rect(cr, bx, by + 4.0, bw, bh, bh / 2.0); cr.set_source_rgba(0, 0, 0, 0.42 * alpha); cr.fill()
    round_rect(cr, bx, by, bw, bh, bh / 2.0); cr.set_source_rgba(0.06, 0.07, 0.10, 0.86 * alpha); cr.fill_preserve()
    cr.set_source_rgba(1.0, 1.0, 1.0, 0.16 * alpha); cr.set_line_width(1.1); cr.stroke()
    cr.set_source_rgba(0.96, 0.97, 0.99, 0.98 * alpha); cr.move_to(bx + (bw - ext.width) / 2.0 - ext.x_bearing, by + bh / 2.0 - ext.height / 2.0 - ext.y_bearing); cr.show_text(txt)


def draw_ripple(cr: cairo.Context, r: ClickRipple, w: int, h: int, now: float) -> None:
    p, col, cx, cy = max(0.0, min(1.0, (now - r.created_at) / r.duration_s)), rgb(r.color), r.x * w, r.y * h
    cr.new_path(); cr.set_source_rgba(*col, (1.0 - p) * 0.78); cr.set_line_width(2.4 * (1.0 - p * 0.45)); cr.arc(cx, cy, 8.0 + ease_out_cubic(p) * 38.0, 0, math.tau); cr.stroke()
    if p > 0.12:
        p2 = (p - 0.12) / 0.88; cr.new_path(); cr.set_source_rgba(*col, (1.0 - p2) * 0.42); cr.set_line_width(1.4); cr.arc(cx, cy, 6.0 + ease_out_cubic(p2) * 24.0, 0, math.tau); cr.stroke()


def draw_cursor_trail(cr: cairo.Context, trail: list[CursorTrailPoint], w: int, h: int, now: float) -> None:
    if len(trail) < 2: return
    cr.set_line_cap(cairo.LINE_CAP_ROUND)
    for i in range(1, len(trail)):
        fade = max(0.0, 1.0 - max(0.0, now - trail[i].ts) / 0.45)
        if fade > 0.01:
            cr.set_source_rgba(0.22, 0.74, 0.97, fade * 0.40); cr.set_line_width(2.0 + fade * 3.5); cr.move_to(trail[i - 1].x * w, trail[i - 1].y * h); cr.line_to(trail[i].x * w, trail[i].y * h); cr.stroke()


def draw_cursor(cr: cairo.Context, x: float, y: float) -> None:
    cr.save(); cr.translate(x, y); cr.new_path(); cr.set_source_rgba(0.22, 0.74, 0.97, 0.25); cr.arc(0, 0, 7.0, 0, math.tau); cr.fill()
    for fill, pts in (((0, 0, 0, 0.38), ((1.5, 2.0), (1.5, 22.0), (7.0, 17.5), (11.5, 25.5), (14.5, 24.0), (10.0, 16.0), (17.0, 15.5))), ((0.95, 0.96, 0.97, 0.98), ((0, 0), (0, 20), (5.5, 15.5), (10, 23.5), (13, 22), (8.5, 14), (15.5, 13.5)))):
        cr.move_to(*pts[0])
        for px, py in pts[1:]: cr.line_to(px, py)
        cr.close_path(); cr.set_source_rgba(*fill)
        if fill[3] > 0.9: cr.fill_preserve(); cr.set_source_rgba(0.06, 0.07, 0.09, 0.95); cr.set_line_width(1.4); cr.stroke()
        else: cr.fill()
    cr.restore()
