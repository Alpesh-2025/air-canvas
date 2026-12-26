"""Composites camera frame + canvas + toolbar + HUD into the final image."""
from dataclasses import dataclass, field
from typing import Optional

import config
from core.gestures import Gesture
from core.hand_tracker import HandResult
from core.state_machine import Mode, Update
from drawing.canvas import Canvas
from drawing.toolbar import Toolbar
from ui import hud


@dataclass
class HandView:
    slot: int
    hand: HandResult
    fingers: tuple
    gesture: Optional[Gesture]   # debounced app-control gesture
    sign: Optional[str]          # debounced sign name
    update: Update
    cursor: Optional[tuple]
    confidence: Optional[float] = None   # model confidence; None when rules are used

    @property
    def mode(self) -> Mode:
        return self.update.mode


@dataclass
class RecordView:
    labels: list
    current: int                 # index of the sign being trained
    counts: dict                 # sign -> samples recorded so far
    takes: dict                  # sign -> takes recorded so far
    phase: str                   # "ready" (countdown) or "record"
    remaining: float             # seconds left in this phase
    take: int                    # 1-based take number for the current sign
    takes_total: int
    missed_hand: bool            # last take saw no hand and is being repeated
    hands_visible: bool


@dataclass
class View:
    hands: list                  # HandView for each visible hand
    brush_color: Optional[tuple]
    brush_label: str
    brush_size: int
    fps: float
    show_debug: bool
    logging: bool
    message: str
    sign_source: str = "rules"
    record: Optional[RecordView] = None


def render(frame, canvas: Canvas, toolbar: Toolbar, view: View):
    out = canvas.overlay(frame)
    for hv in view.hands:
        color = config.HAND_COLORS[hv.slot % len(config.HAND_COLORS)]
        hud.draw_skeleton(out, hv.hand.pixels, color)
        if view.show_debug:
            hud.draw_debug(out, hv.hand)
        hud.draw_fingertip_dots(out, hv.hand.pixels)
    toolbar.draw(out)
    if view.hands:
        hud.draw_fingertip_legend(out, view.hands)
    if view.record is not None:
        hud.draw_record_panel(out, view.record)
    for hv in view.hands:
        if hv.cursor is not None:
            hud.draw_cursor(out, hv.cursor, hv.mode, view.brush_color, view.brush_size)
        if view.record is None:       # during training the prompt replaces the labels
            hud.draw_sign_label(out, hv)   # after the panels, so they never hide it

    pending = [hv.update for hv in view.hands if hv.mode is Mode.CLEAR_PENDING]
    if pending:
        hud.draw_clear_progress(out, max(u.clear_progress for u in pending),
                                any(u.clear_done for u in pending))
    hud.draw_status(out, view)
    hud.draw_help(out, view.record is not None)
    if view.message:
        hud.draw_message(out, view.message)
    return out
