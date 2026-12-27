"""Native GTK3 Layer-Shell click-through overlay renderer (lazy-mapped when active)."""
from __future__ import annotations

import math, time
from dataclasses import dataclass, field
from typing import Any

import cairo, gi

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
gi.require_version("GtkLayerShell", "0.1")
from gi.repository import GLib, Gtk, GtkLayerShell  # noqa: E402

_COLORS: dict[str, tuple[float, float, float]] = {
    "cyan": (0.22, 0.74, 0.97),
    "sky": (0.22, 0.74, 0.97),
    "blue": (0.22, 0.74, 0.97),
    "emerald": (0.20, 0.83, 0.60),
    "mint": (0.20, 0.83, 0.60),
    "amber": (0.98, 0.75, 0.14),
    "gold": (0.98, 0.75, 0.14),
    "rose": (0.97, 0.44, 0.44),
    "red": (0.97, 0.44, 0.44),
    "white": (0.95, 0.96, 0.97),
}


def _rgb(name: str | None) -> tuple[float, float, float]:
    s = (name or "cyan").strip().lower()
    if s in _COLORS:
        return _COLORS[s]
    if s.startswith("#") and len(s) == 7:
        try:
            return (int(s[1:3], 16) / 255.0, int(s[3:5], 16) / 255.0, int(s[5:7], 16) / 255.0)
        except ValueError:
            pass
    return _COLORS["cyan"]


@dataclass
class Annotation:
    kind: str  # pen | marker | box | circle | label
    points: list[tuple[float, float]] = field(default_factory=list)
    x: float = 0.0
    y: float = 0.0
    w: float = 0.0
    h: float = 0.0
    text: str = ""
    color: str = "cyan"
    width: float = 3.0
    created_at: float = field(default_factory=time.monotonic)
    ttl_s: float = 8.0


@dataclass
class ClickRipple:
    x: float
    y: float
    created_at: float = field(default_factory=time.monotonic)
    duration_s: float = 0.5
    color: str = "cyan"


class SkydiveOverlayWindow(Gtk.Window):
    """Fullscreen transparent click-through overlay with virtual cursor & ink."""

    def __init__(self) -> None:
        super().__init__(type=Gtk.WindowType.TOPLEVEL, title="Skydive Overlay")
        self.set_decorated(False)
        self.set_app_paintable(True)
        self.set_accept_focus(False)
        screen = self.get_screen()
        visual = screen.get_rgba_visual() if screen else None
        if visual is not None:
            self.set_visual(visual)

        GtkLayerShell.init_for_window(self)
        GtkLayerShell.set_layer(self, GtkLayerShell.Layer.OVERLAY)
        GtkLayerShell.set_namespace(self, "skydive-overlay")
        GtkLayerShell.set_exclusive_zone(self, -1)
        GtkLayerShell.set_keyboard_mode(self, GtkLayerShell.KeyboardMode.NONE)
        for edge in (
            GtkLayerShell.Edge.TOP,
            GtkLayerShell.Edge.BOTTOM,
            GtkLayerShell.Edge.LEFT,
            GtkLayerShell.Edge.RIGHT,
        ):
            GtkLayerShell.set_anchor(self, edge, True)

        self._area = Gtk.DrawingArea()
        self._area.connect("draw", self._on_draw)
        self.add(self._area)

        self._annotations: list[Annotation] = []
        self._ripples: list[ClickRipple] = []
        self._cursor_visible = False
        self._cur_x = self._cur_y = self._tgt_x = self._tgt_y = 0.5
        self._cursor_last_ts = 0.0

        self._visible = False
        self._tick_id: int | None = None

        self.connect("realize", self._apply_click_through)
        self.connect("map-event", self._apply_click_through)
        self.connect("size-allocate", self._apply_click_through)

    def _apply_click_through(self, *_args: Any) -> bool:
        empty = cairo.Region()
        self.input_shape_combine_region(empty)
        self._area.input_shape_combine_region(empty)
        win = self.get_window()
        if win is not None:
            win.input_shape_combine_region(empty, 0, 0)
        awin = self._area.get_window()
        if awin is not None:
            awin.input_shape_combine_region(empty, 0, 0)
        return False

    def _ensure_visible(self) -> None:
        if not self._visible:
            self._visible = True
            self.show_all()
            self._apply_click_through()
        if self._tick_id is None:
            self._tick_id = GLib.timeout_add(16, self._tick)
        self._area.queue_draw()

    def _hide_if_idle(self) -> bool:
        if self._annotations or self._ripples or self._cursor_visible:
            return False
        if self._tick_id is not None:
            GLib.source_remove(self._tick_id)
            self._tick_id = None
        if self._visible:
            self._visible = False
            self.hide()
        return True

    def move_cursor(self, nx: float, ny: float) -> None:
        self._tgt_x = max(0.0, min(1.0, float(nx)))
        self._tgt_y = max(0.0, min(1.0, float(ny)))
        if not self._cursor_visible:
            self._cur_x, self._cur_y = self._tgt_x, self._tgt_y
        self._cursor_visible = True
        self._cursor_last_ts = time.monotonic()
        self._ensure_visible()

    def add_ripple(self, nx: float, ny: float, color: str = "cyan") -> None:
        self._ripples.append(ClickRipple(x=max(0.0, min(1.0, float(nx))), y=max(0.0, min(1.0, float(ny))), color=color))
        self.move_cursor(nx, ny)

    def add_annotation(self, ann: Annotation) -> None:
        self._annotations.append(ann)
        if len(self._annotations) > 80:
            self._annotations = self._annotations[-80:]
        self._ensure_visible()

    def clear_all(self) -> None:
        self._annotations.clear()
        self._ripples.clear()
        self._cursor_visible = False
        self._area.queue_draw()
        self._hide_if_idle()

    def _tick(self) -> bool:
        now = time.monotonic()
        dirty = bool(self._ripples or self._annotations)
        if self._cursor_visible:
            dx, dy = self._tgt_x - self._cur_x, self._tgt_y - self._cur_y
            if abs(dx) > 0.0002 or abs(dy) > 0.0002:
                self._cur_x += dx * 0.34
                self._cur_y += dy * 0.34
                dirty = True
            if now - self._cursor_last_ts > 10.0:
                self._cursor_visible = False
                dirty = True
        self._annotations = [a for a in self._annotations if (now - a.created_at) < a.ttl_s]
        self._ripples = [r for r in self._ripples if (now - r.created_at) < r.duration_s]
        if not (self._annotations or self._ripples or self._cursor_visible):
            self._tick_id = None
            if self._visible:
                self._visible = False
                self.hide()
            return False
        if dirty:
            self._area.queue_draw()
        return True

    def _on_draw(self, widget: Gtk.DrawingArea, cr: cairo.Context) -> bool:
        w, h = widget.get_allocated_width(), widget.get_allocated_height()
        cr.set_operator(cairo.OPERATOR_SOURCE)
        cr.set_source_rgba(0, 0, 0, 0)
        cr.paint()
        cr.set_operator(cairo.OPERATOR_OVER)
        now = time.monotonic()

        for a in self._annotations:
            alpha = min(1.0, max(0.0, (a.ttl_s - (now - a.created_at)) / 1.2))
            self._draw_annotation(cr, a, w, h, alpha)

        for r in self._ripples:
            p = (now - r.created_at) / r.duration_s
            col = _rgb(r.color)
            cr.set_source_rgba(col[0], col[1], col[2], (1.0 - p) * 0.72)
            cr.set_line_width(2.2 * (1.0 - p * 0.45))
            cr.arc(r.x * w, r.y * h, 7.0 + p * 36.0, 0, math.tau)
            cr.stroke()

        if self._cursor_visible:
            self._draw_cursor(cr, self._cur_x * w, self._cur_y * h)
        return False

    def _draw_annotation(self, cr: cairo.Context, a: Annotation, w: int, h: int, alpha: float) -> None:
        r, g, b = _rgb(a.color)
        if a.kind in ("pen", "marker") and len(a.points) >= 2:
            cr.set_line_cap(cairo.LINE_CAP_ROUND)
            cr.set_line_join(cairo.LINE_JOIN_ROUND)
            cr.set_line_width(a.width * (3.5 if a.kind == "marker" else 1.0))
            cr.set_source_rgba(r, g, b, (0.32 if a.kind == "marker" else 0.92) * alpha)
            cr.move_to(a.points[0][0] * w, a.points[0][1] * h)
            for px, py in a.points[1:]:
                cr.line_to(px * w, py * h)
            cr.stroke()
        elif a.kind == "box":
            bx, by, bw, bh = a.x * w, a.y * h, max(28.0, a.w * w), max(28.0, a.h * h)
            self._round_rect(cr, bx, by, bw, bh, 12.0)
            cr.set_source_rgba(r, g, b, 0.10 * alpha)
            cr.fill_preserve()
            cr.set_source_rgba(r, g, b, 0.92 * alpha)
            cr.set_line_width(2.0)
            cr.stroke()
        elif a.kind == "circle":
            rad = max(20.0, a.w * min(w, h))
            cr.set_source_rgba(r, g, b, 0.10 * alpha)
            cr.arc(a.x * w, a.y * h, rad, 0, math.tau)
            cr.fill_preserve()
            cr.set_source_rgba(r, g, b, 0.92 * alpha)
            cr.set_line_width(2.2)
            cr.stroke()
        elif a.kind == "label" and a.text:
            lx, ly = a.x * w, a.y * h
            cr.select_font_face("Geist", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
            cr.set_font_size(13.0)
            ext = cr.text_extents(a.text)
            pad_x, pad_y = 12.0, 6.0
            bw, bh = ext.width + pad_x * 2, ext.height + pad_y * 2
            bx = max(12.0, min(w - bw - 12.0, lx - bw / 2.0))
            by = max(12.0, min(h - bh - 12.0, ly - bh - 10.0))
            self._round_rect(cr, bx, by, bw, bh, bh / 2.0)
            cr.set_source_rgba(0.06, 0.07, 0.09, 0.90 * alpha)
            cr.fill_preserve()
            cr.set_source_rgba(1.0, 1.0, 1.0, 0.14 * alpha)
            cr.set_line_width(1.0)
            cr.stroke()
            cr.set_source_rgba(0.95, 0.96, 0.97, alpha)
            cr.move_to(bx + pad_x, by + pad_y + ext.height - 1.5)
            cr.show_text(a.text)

    def _draw_cursor(self, cr: cairo.Context, x: float, y: float) -> None:
        cr.save()
        cr.translate(x, y)
        # Subtle shadow
        cr.set_source_rgba(0, 0, 0, 0.35)
        cr.move_to(1.5, 2.0)
        cr.line_to(1.5, 22.0)
        cr.line_to(7.0, 17.5)
        cr.line_to(11.5, 25.5)
        cr.line_to(14.5, 24.0)
        cr.line_to(10.0, 16.0)
        cr.line_to(17.0, 15.5)
        cr.close_path()
        cr.fill()
        # Sleek crisp Skydive arrow tip at (0, 0)
        cr.move_to(0, 0)
        cr.line_to(0, 20)
        cr.line_to(5.5, 15.5)
        cr.line_to(10, 23.5)
        cr.line_to(13, 22)
        cr.line_to(8.5, 14)
        cr.line_to(15.5, 13.5)
        cr.close_path()
        cr.set_source_rgba(0.95, 0.96, 0.97, 0.98)
        cr.fill_preserve()
        cr.set_source_rgba(0.06, 0.07, 0.09, 0.95)
        cr.set_line_width(1.4)
        cr.stroke()
        cr.restore()

    @staticmethod
    def _round_rect(cr: cairo.Context, x: float, y: float, w: float, h: float, r: float) -> None:
        r = min(r, w / 2.0, h / 2.0)
        cr.new_sub_path()
        cr.arc(x + w - r, y + r, r, -math.pi / 2, 0)
        cr.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
        cr.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
        cr.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
        cr.close_path()
