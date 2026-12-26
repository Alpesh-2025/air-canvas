"""Finger up/down detection, gesture classification and debouncing."""
from enum import Enum

import config
from core.geometry import FINGERS, INDEX, PINKY, THUMB, WRIST, angle, distance, palm_size

FINGER_NAMES = ("Thumb", "Index", "Middle", "Ring", "Pinky")


class Gesture(str, Enum):
    FIST = "Fist"
    POINT = "Point"
    TWO = "Two fingers"
    OPEN = "Open palm"
    OTHER = "Other"


def finger_angles(world) -> list:
    """Angle at the PIP joint (knuckle - PIP - tip) for index, middle, ring, pinky."""
    return [angle(world[mcp], world[pip], world[tip]) for mcp, pip, _dip, tip in FINGERS]


def thumb_metrics(world) -> tuple:
    """(reach, spread) used by thumb_up; shown in the debug overlay for tuning.

    reach:  tip-to-pinky-knuckle distance / IP-joint-to-pinky-knuckle distance
    spread: tip-to-index-knuckle distance in palm lengths
    """
    _cmc, _mcp, ip, tip = THUMB
    pinky_base = world[PINKY[0]]
    reach = distance(world[tip], pinky_base) / (distance(world[ip], pinky_base) + 1e-9)
    spread = distance(world[tip], world[INDEX[0]]) / (palm_size(world) + 1e-9)
    return reach, spread


def thumb_up(world, was_up=False) -> bool:
    """Thumb extended. Looser thresholds once it is already out, so it does not flicker."""
    reach, spread = thumb_metrics(world)
    if was_up:
        return reach > config.THUMB_REACH_RATIO_DOWN and spread > config.THUMB_SPREAD_DOWN
    return reach > config.THUMB_REACH_RATIO and spread > config.THUMB_SPREAD


def fingers_up(world, previous=None) -> tuple:
    """(thumb, index, middle, ring, pinky) as booleans.

    `world` is the (21, 3) world-landmark array. Pass last frame's result as
    `previous` for hysteresis, so a finger near the threshold does not flicker.
    """
    states = [thumb_up(world, was_up=bool(previous[0]) if previous is not None else False)]
    for i, (finger, pip_angle) in enumerate(zip(FINGERS, finger_angles(world))):
        _mcp, pip, _dip, tip = finger
        # A curled fingertip folds back toward the wrist.
        reaches = distance(world[WRIST], world[tip]) > distance(world[WRIST], world[pip])
        was_up = bool(previous[i + 1]) if previous is not None else False
        threshold = config.FINGER_DOWN_ANGLE if was_up else config.FINGER_UP_ANGLE
        states.append(reaches and pip_angle > threshold)
    return tuple(states)


def classify_gesture(fingers) -> Gesture:
    """Map finger states to an app-control gesture, in priority order.

    The thumb is ignored here: it is the least reliable finger to detect and
    people hold it in different ways. Named signs that do use the thumb
    (thumbs up, call me, ...) are recognized separately in core/signs.py.
    """
    _thumb, index, middle, ring, pinky = fingers
    if not (index or middle or ring or pinky):
        return Gesture.FIST
    # One finger up. MediaPipe sometimes labels a lone raised index as the
    # middle finger, so either counts as pointing.
    if index != middle and not (ring or pinky):
        return Gesture.POINT
    if index and middle and not (ring or pinky):
        return Gesture.TWO
    if index and middle and ring and pinky:
        return Gesture.OPEN
    return Gesture.OTHER


def gesture_for_sign(label: str) -> Gesture:
    """App-control gesture for a named sign (used when the trained model is active)."""
    name = config.SIGN_TO_GESTURE.get(label)
    return Gesture[name] if name else Gesture.OTHER


class GestureDebouncer:
    """Only report a gesture after it has been seen for `frames` frames in a row.

    Losing the hand (None) is reported immediately so the pen lifts at once.
    """

    def __init__(self, frames=config.DEBOUNCE_FRAMES):
        self.frames = frames
        self.stable = None
        self._candidate = None
        self._count = 0

    def update(self, gesture):
        if gesture is None:
            self.stable = self._candidate = None
            self._count = 0
            return None
        if gesture == self._candidate:
            self._count += 1
        else:
            self._candidate = gesture
            self._count = 1
        if self._count >= self.frames:
            self.stable = gesture
        return self.stable
