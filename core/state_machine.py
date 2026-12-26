"""Turns the stable gesture into an app mode and actions."""
from dataclasses import dataclass
from enum import Enum

import config
from core.gestures import Gesture


class Mode(str, Enum):
    NO_HAND = "NO HAND"
    IDLE = "IDLE"
    DRAW = "DRAW"
    SELECT = "SELECT"
    PAUSED = "PAUSED"
    CLEAR_PENDING = "CLEAR"


GESTURE_TO_MODE = {
    Gesture.FIST: Mode.PAUSED,
    Gesture.POINT: Mode.DRAW,
    Gesture.TWO: Mode.SELECT,
    Gesture.OPEN: Mode.CLEAR_PENDING,
    Gesture.OTHER: Mode.IDLE,
}


@dataclass
class Update:
    mode: Mode
    changed: bool           # mode differs from last frame: lift the pen
    clear_progress: float   # 0..1 while holding the open palm
    clear_now: bool         # True on exactly one frame when the hold completes
    clear_done: bool        # canvas was cleared during this hold


class StateMachine:
    def __init__(self, clear_hold=config.CLEAR_HOLD_SECONDS):
        self.clear_hold = clear_hold
        self.mode = Mode.NO_HAND
        self._clear_started = 0.0
        self._cleared = False

    def update(self, gesture, now: float) -> Update:
        new = Mode.NO_HAND if gesture is None else GESTURE_TO_MODE[gesture]
        changed = new != self.mode
        self.mode = new

        progress, clear_now = 0.0, False
        if new is Mode.CLEAR_PENDING:
            if changed:
                self._clear_started = now
                self._cleared = False
            if not self._cleared:
                progress = min(1.0, (now - self._clear_started) / self.clear_hold)
                if progress >= 1.0:
                    clear_now = True
                    self._cleared = True   # fire once; must leave and re-enter to clear again
        return Update(new, changed, progress, clear_now, new is Mode.CLEAR_PENDING and self._cleared)
