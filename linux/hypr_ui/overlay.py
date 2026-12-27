"""Native GTK3 Layer-Shell click-through overlay renderer (lazy-mapped when active)."""
from __future__ import annotations

import time
from typing import Any

import cairo
import gi

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
gi.require_version("GtkLayerShell", "0.1")
from gi.repository import GLib, Gtk, GtkLayerShell  # noqa: E402

from overlay_shapes import (  # noqa: E402
    Annotation,
    ClickRipple,
    CursorTrailPoint,
    draw_annotation,
    draw_cursor,
    draw_cursor_trail,
    draw_ripple,
)

__all__ = ["Annotation", "ClickRipple", "CursorTrailPoint", "SkydiveOverlayWindow"]


class SkydiveOverlayWindow(Gtk.Window):
    """Fullscreen transparent click-through overlay with virtual cursor, trail & shapes."""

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
        self._trail: list[CursorTrailPoint] = []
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
        if self._annotations or self._ripples or self._trail or self._cursor_visible:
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
            self._trail.clear()
        self._cursor_visible = True
        self._cursor_last_ts = time.monotonic()
        self._ensure_visible()

    def add_ripple(self, nx: float, ny: float, color: str = "cyan") -> None:
        cx = max(0.0, min(1.0, float(nx)))
        cy = max(0.0, min(1.0, float(ny)))
        self._ripples.append(ClickRipple(x=cx, y=cy, color=color))
        self.move_cursor(cx, cy)

    def add_annotation(self, ann: Annotation) -> None:
        if ann.kind == "caption":
            self._annotations = [a for a in self._annotations if a.kind != "caption"]
        self._annotations.append(ann)
        if len(self._annotations) > 80:
            self._annotations = self._annotations[-80:]
        self._ensure_visible()

    def clear_all(self) -> None:
        self._annotations.clear()
        self._ripples.clear()
        self._trail.clear()
        self._cursor_visible = False
        self._area.queue_draw()
        self._hide_if_idle()

    def _tick(self) -> bool:
        now = time.monotonic()
        dirty = bool(self._ripples or self._annotations or self._trail)
        if self._cursor_visible:
            dx, dy = self._tgt_x - self._cur_x, self._tgt_y - self._cur_y
            if abs(dx) > 0.0002 or abs(dy) > 0.0002:
                self._cur_x += dx * 0.34
                self._cur_y += dy * 0.34
                self._trail.append(CursorTrailPoint(x=self._cur_x, y=self._cur_y, ts=now))
                if len(self._trail) > 22:
                    self._trail = self._trail[-22:]
                dirty = True
            if now - self._cursor_last_ts > 10.0:
                self._cursor_visible = False
                dirty = True
        self._annotations = [a for a in self._annotations if (now - a.created_at) < a.ttl_s]
        self._ripples = [r for r in self._ripples if (now - r.created_at) < r.duration_s]
        self._trail = [t for t in self._trail if (now - t.ts) < 0.45]
        if not (self._annotations or self._ripples or self._trail or self._cursor_visible):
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

        # Draw spotlights first so other highlights pop above the vignette.
        for a in self._annotations:
            if a.kind == "spotlight":
                draw_annotation(cr, a, w, h, now)
        for a in self._annotations:
            if a.kind not in ("spotlight", "caption"):
                draw_annotation(cr, a, w, h, now)
        for r in self._ripples:
            draw_ripple(cr, r, w, h, now)
        if self._trail:
            draw_cursor_trail(cr, self._trail, w, h, now)
        if self._cursor_visible:
            draw_cursor(cr, self._cur_x * w, self._cur_y * h)
        for a in self._annotations:
            if a.kind == "caption":
                draw_annotation(cr, a, w, h, now)
        return False
