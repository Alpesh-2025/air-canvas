"""Named hand signs (thumbs up, peace, OK, rock, ...) for display.

Separate from the app-control gestures in core/gestures.py: signs may depend
on the thumb and on where it points, controls do not.
"""
from enum import Enum

import numpy as np

import config
from core.geometry import INDEX, THUMB, distance, palm_size
from core.gestures import finger_angles


class Sign(str, Enum):
    FIST = "Fist"
    THUMBS_UP = "Thumbs up"
    THUMBS_DOWN = "Thumbs down"
    THUMB_OUT = "Thumb out"
    POINT = "Pointing"
    L_SHAPE = "L shape"
    PEACE = "Peace"
    THREE = "Three"
    FOUR = "Four"
    OPEN = "Open palm"
    ROCK = "Rock"
    LOVE = "I love you"
    CALL = "Call me"
    OK = "OK"
    PINCH = "Pinch"
    UNKNOWN = "Unknown"


# (thumb, index, middle, ring, pinky) -> sign
PATTERNS = {
    (0, 0, 0, 0, 0): Sign.FIST,
    (0, 1, 0, 0, 0): Sign.POINT,
    (0, 0, 1, 0, 0): Sign.POINT,   # lone raised index mislabelled as middle by MediaPipe
    (1, 1, 0, 0, 0): Sign.L_SHAPE,
    (0, 1, 1, 0, 0): Sign.PEACE,
    (0, 1, 1, 1, 0): Sign.THREE,
    (1, 1, 1, 0, 0): Sign.THREE,
    (0, 1, 1, 1, 1): Sign.FOUR,
    (1, 1, 1, 1, 1): Sign.OPEN,
    (0, 1, 0, 0, 1): Sign.ROCK,
    (1, 1, 0, 0, 1): Sign.LOVE,
    (1, 0, 0, 0, 1): Sign.CALL,
}


def touch_ratio(world) -> float:
    """Thumb tip to index tip, in palm lengths."""
    return distance(world[THUMB[3]], world[INDEX[3]]) / (palm_size(world) + 1e-9)


def thumb_vertical(pixels):
    """Sign.THUMBS_UP / THUMBS_DOWN if the thumb clearly points up/down on screen, else None.

    Judged in the image, not with the 3D thumb rule: the thumb must point
    vertically, run knuckle -> joint -> tip in that order, and its tip must be
    beyond every point of the other four fingers.
    """
    p = np.asarray(pixels, dtype=float)
    mcp, ip, tip = p[THUMB[1]], p[THUMB[2]], p[THUMB[3]]
    dx, dy = tip - mcp
    if abs(dy) <= abs(dx) * config.THUMB_VERTICAL_SLOPE:
        return None
    clearance = config.THUMB_CLEARANCE * (np.linalg.norm(p[0] - p[9]) + 1e-9)
    finger_y = p[INDEX[0]:, 1]          # landmarks 5..20: all four fingers
    if dy < 0 and tip[1] < ip[1] < mcp[1] and tip[1] < finger_y.min() - clearance:
        return Sign.THUMBS_UP
    if dy > 0 and tip[1] > ip[1] > mcp[1] and tip[1] > finger_y.max() + clearance:
        return Sign.THUMBS_DOWN
    return None


def recognize_sign(world, pixels, fingers) -> Sign:
    """`world`: (21, 3) world landmarks, `pixels`: (21, 2), `fingers`: fingers_up() result."""
    thumb, index, middle, ring, pinky = fingers
    touching = touch_ratio(world) < config.TOUCH_RATIO
    if touching and middle and ring and pinky:
        return Sign.OK
    if (touching and not (middle or ring or pinky)
            and finger_angles(world)[0] > config.PINCH_MIN_INDEX_ANGLE):
        return Sign.PINCH
    if not (index or middle or ring or pinky):
        vertical = thumb_vertical(pixels)
        if vertical is not None:
            return vertical
        return Sign.THUMB_OUT if thumb else Sign.FIST
    return PATTERNS.get(tuple(int(f) for f in fingers), Sign.UNKNOWN)
