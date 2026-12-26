"""Landmark ids and small geometry helpers."""
import numpy as np

WRIST = 0
THUMB = (1, 2, 3, 4)        # CMC, MCP, IP, TIP
INDEX = (5, 6, 7, 8)        # MCP, PIP, DIP, TIP
MIDDLE = (9, 10, 11, 12)
RING = (13, 14, 15, 16)
PINKY = (17, 18, 19, 20)
FINGERS = (INDEX, MIDDLE, RING, PINKY)


def distance(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))


def angle(a, b, c) -> float:
    """Angle at b in degrees between rays b->a and b->c (180 = straight)."""
    a, b, c = (np.asarray(p, dtype=float) for p in (a, b, c))
    ba, bc = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def palm_size(points) -> float:
    """Wrist to middle-finger knuckle: a scale that does not depend on distance to camera."""
    return distance(points[WRIST], points[MIDDLE[0]])


def midpoint(a, b) -> tuple:
    return (int(round((a[0] + b[0]) / 2)), int(round((a[1] + b[1]) / 2)))
