"""Builds synthetic 21-point world-landmark hands for tests (metres, y points down)."""
import numpy as np

from core.hand_tracker import HandResult

UP = np.array([0.0, -1.0, 0.0])
BASES = [(-0.025, -0.08, 0.0), (0.0, -0.085, 0.0), (0.02, -0.08, 0.0), (0.04, -0.07, 0.0)]
SEGMENTS = (0.035, 0.025, 0.02)


def _bent(pip_angle: float) -> np.ndarray:
    """Direction of the finger past the PIP joint so the PIP angle equals pip_angle."""
    tilt = np.radians(180.0 - pip_angle)          # 0 = straight, 90 = right angle
    return np.array([0.0, -np.cos(tilt), np.sin(tilt)])   # bends toward the palm (+z)


def _finger(base, pip_angle: float):
    mcp = np.array(base)
    pip = mcp + SEGMENTS[0] * UP
    d = _bent(pip_angle)
    dip = pip + SEGMENTS[1] * d
    tip = dip + SEGMENTS[2] * d
    return [mcp, pip, dip, tip]


def _curled(base):
    """Fully curled finger: up, then toward the palm, then back down."""
    mcp = np.array(base)
    pip = mcp + SEGMENTS[0] * UP
    dip = pip + SEGMENTS[1] * np.array([0.0, 0.0, 1.0])
    tip = dip + SEGMENTS[2] * np.array([0.0, 1.0, 0.0])
    return [mcp, pip, dip, tip]


def _thumb(extended: bool):
    cmc = np.array([-0.02, -0.02, 0.0])
    out = np.array([-0.894, -0.447, 0.0])
    mcp = cmc + 0.03 * out
    if extended:
        ip = mcp + 0.03 * out
        tip = ip + 0.025 * out
    else:  # folded across the palm
        ip = mcp + 0.025 * np.array([0.958, -0.287, 0.0])
        tip = ip + 0.02 * np.array([1.0, 0.0, 0.0])
    return [cmc, mcp, ip, tip]


def make_hand(thumb=False, index=False, middle=False, ring=False, pinky=False) -> np.ndarray:
    """Each finger is True (straight), False (curled) or a PIP angle in degrees."""
    points = [np.zeros(3)] + _thumb(thumb)
    for base, state in zip(BASES, (index, middle, ring, pinky)):
        if state is True:
            points += _finger(base, 180.0)
        elif state is False:
            points += _curled(base)
        else:
            points += _finger(base, float(state))
    return np.array(points)


def rotation(x_deg=0.0, y_deg=0.0, z_deg=0.0) -> np.ndarray:
    x, y, z = np.radians([x_deg, y_deg, z_deg])
    rx = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rz = np.array([[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]])
    return rz @ ry @ rx


def make_result(world: np.ndarray, width=1280, height=720, x_shift=0) -> HandResult:
    """Fake HandResult: projects the world hand into the image (shifted by x_shift px)."""
    # Scale 2000 px/m keeps the fingertips below the toolbar.
    pixels = np.column_stack((width / 2 + x_shift + world[:, 0] * 2000,
                              height * 0.75 + world[:, 1] * 2000)).round().astype(int)
    norm = np.column_stack((pixels[:, 0] / width, pixels[:, 1] / height, world[:, 2]))
    return HandResult(pixels, norm.astype(np.float32), world.astype(np.float32), "Right", 0.99)
