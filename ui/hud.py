"""On-screen overlays: skeleton, fingertip dots, sign labels, coordinates, status."""
import cv2
import numpy as np

import config
from core.gestures import FINGER_NAMES, finger_angles, thumb_metrics
from core.hand_tracker import HAND_CONNECTIONS
from core.signs import thumb_vertical, touch_ratio
from core.state_machine import Mode

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE = (255, 255, 255)
GRAY = (140, 140, 140)
GREEN = (0, 220, 0)
RED = (0, 0, 255)
YELLOW = (0, 255, 255)


def put_text(img, text, org, scale=0.55, color=WHITE, thickness=1):
    """Text with a dark outline so it stays readable on any background."""
    org = (int(org[0]), int(org[1]))
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thickness, cv2.LINE_AA)


def darken(img, x1, y1, x2, y2, amount=0.45):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 > x1 and y2 > y1:
        roi = img[y1:y2, x1:x2]
        roi[:] = (roi * amount).astype(np.uint8)


def hand_color(slot):
    return config.HAND_COLORS[slot % len(config.HAND_COLORS)]


def draw_skeleton(img, pixels, color=(220, 220, 220)):
    for a, b in HAND_CONNECTIONS:
        cv2.line(img, tuple(int(v) for v in pixels[a]), tuple(int(v) for v in pixels[b]),
                 color, 2, cv2.LINE_AA)
    for p in pixels:
        cv2.circle(img, (int(p[0]), int(p[1])), 4, (90, 90, 90), -1, cv2.LINE_AA)


def draw_fingertip_dots(img, pixels):
    for idx, (_name, color) in config.FINGERTIPS.items():
        x, y = (int(v) for v in pixels[idx])
        cv2.circle(img, (x, y), 11, WHITE, -1, cv2.LINE_AA)
        cv2.circle(img, (x, y), 8, color, -1, cv2.LINE_AA)


def draw_sign_label(img, hv):
    """Big label above the hand: which sign it makes and how many fingers are up."""
    w = img.shape[1]
    pixels = hv.hand.pixels
    sign = hv.sign or "..."
    extra = f"{hv.confidence:.0%}" if hv.confidence is not None else f"[{sum(hv.fingers)}]"
    text = f"{hv.hand.handedness}: {sign}  {extra}"
    (tw, th), _ = cv2.getTextSize(text, FONT, 0.8, 2)
    x = min(max(int(pixels[:, 0].min()), 8), w - tw - 14)
    y = max(int(pixels[:, 1].min()) - 22, config.TOOLBAR_HEIGHT + th + 14)
    cv2.rectangle(img, (x - 6, y - th - 8), (x + tw + 6, y + 8), (30, 30, 30), -1)
    cv2.rectangle(img, (x - 6, y - th - 8), (x + tw + 6, y + 8), hand_color(hv.slot), 2)
    put_text(img, text, (x, y), 0.8, YELLOW, 2)


def draw_fingertip_legend(img, hand_views):
    """Live pixel coordinates of every fingertip, one block per hand."""
    w = img.shape[1]
    x0, line = w - 215, 22
    y = config.TOOLBAR_HEIGHT + 28
    rows = len(hand_views) * (len(config.FINGERTIPS) + 1)
    darken(img, x0 - 12, y - 20, w, y + rows * line - 12)
    for hv in hand_views:
        put_text(img, f"{hv.hand.handedness} hand", (x0, y), 0.5, hand_color(hv.slot))
        y += line
        for idx, (name, color) in config.FINGERTIPS.items():
            px, py = (int(v) for v in hv.hand.pixels[idx])
            cv2.circle(img, (x0 + 6, y - 5), 7, color, -1, cv2.LINE_AA)
            put_text(img, f"{name:<6} ({px:4d}, {py:4d})", (x0 + 22, y), 0.5)
            y += line


def draw_debug(img, hand):
    """Numbers behind each decision, colored against their thresholds."""
    for pip, value in zip((6, 10, 14, 18), finger_angles(hand.world)):
        color = (GREEN if value > config.FINGER_UP_ANGLE
                 else RED if value < config.FINGER_DOWN_ANGLE else YELLOW)
        x, y = (int(v) for v in hand.pixels[pip])
        put_text(img, f"{value:.0f}", (x - 42, y), 0.5, color)
    reach, spread = thumb_metrics(hand.world)
    x, y = (int(v) for v in hand.pixels[3])
    put_text(img, f"reach {reach:.2f} (>{config.THUMB_REACH_RATIO})",
             (x - 90, y + 28), 0.45, GREEN if reach > config.THUMB_REACH_RATIO else RED)
    put_text(img, f"spread {spread:.2f} (>{config.THUMB_SPREAD})",
             (x - 90, y + 46), 0.45, GREEN if spread > config.THUMB_SPREAD else RED)
    vertical = thumb_vertical(hand.pixels)
    put_text(img, f"on screen: {vertical.value if vertical else 'not vertical'}",
             (x - 90, y + 64), 0.45, GREEN if vertical else GRAY)
    touch = touch_ratio(hand.world)
    x, y = (int(v) for v in hand.pixels[8])
    put_text(img, f"touch {touch:.2f} (<{config.TOUCH_RATIO})", (x + 14, y + 22), 0.45,
             GREEN if touch < config.TOUCH_RATIO else GRAY)


def draw_cursor(img, point, mode, color, size):
    if mode is Mode.SELECT:
        cv2.circle(img, point, 14, WHITE, 2, cv2.LINE_AA)
        cv2.circle(img, point, 3, WHITE, -1, cv2.LINE_AA)
    elif color is None:  # eraser
        cv2.circle(img, point, size // 2, WHITE, 2, cv2.LINE_AA)
    else:
        cv2.circle(img, point, max(3, size // 2), color, -1, cv2.LINE_AA)
        cv2.circle(img, point, max(3, size // 2) + 2, WHITE, 1, cv2.LINE_AA)


def draw_clear_progress(img, progress, done):
    """Just below the toolbar, so it does not cover the hand or its label."""
    w = img.shape[1]
    bw, bh = 320, 18
    x, y = (w - bw) // 2, config.TOOLBAR_HEIGHT + 45
    darken(img, x - 12, y - 36, x + bw + 12, y + bh + 10)
    text = "Cleared! Lower your hand" if done else "Hold open palm to clear"
    put_text(img, text, (x, y - 12), 0.7)
    cv2.rectangle(img, (x, y), (x + bw, y + bh), WHITE, 2)
    filled = bw if done else int(bw * progress)
    cv2.rectangle(img, (x, y), (x + filled, y + bh), RED, -1)


def draw_status(img, view):
    h, w = img.shape[:2]
    line, x = 24, 12
    n_rows = 3 + max(1, 2 * len(view.hands))
    y = h - 40 - (n_rows - 1) * line
    darken(img, 0, y - 22, 380, h - 30)

    put_text(img, f"FPS: {view.fps:.0f}   Hands: {len(view.hands)}", (x, y))
    y += line
    put_text(img, f"Signs: {view.sign_source}", (x, y), 0.5, (200, 200, 200))
    y += line
    if not view.hands:
        put_text(img, "No hand - show your hand to the camera", (x, y), 0.5, GRAY)
        y += line
    for hv in view.hands:
        put_text(img, f"{hv.hand.handedness}: {hv.sign or '...'} | {hv.mode.value}",
                 (x, y), 0.55, hand_color(hv.slot))
        y += line
        put_text(img, "Fingers:", (x + 18, y), 0.5)
        for i, name in enumerate(FINGER_NAMES):
            put_text(img, name[0], (x + 100 + i * 24, y), 0.6, GREEN if hv.fingers[i] else GRAY, 2)
        put_text(img, f"= {sum(hv.fingers)}", (x + 230, y), 0.55)
        y += line

    if view.brush_color is None:
        put_text(img, f"Tool: Eraser ({config.ERASER_SIZE})", (x, y))
    else:
        put_text(img, f"Brush: {view.brush_label} ({view.brush_size})", (x, y))
        cv2.circle(img, (x + 230, y - 6), 9, view.brush_color, -1, cv2.LINE_AA)
    if view.logging:
        cv2.circle(img, (w - 70, h - 50), 8, RED, -1, cv2.LINE_AA)
        put_text(img, "REC", (w - 55, h - 44), 0.55, RED)


def draw_help(img, recording=False):
    h, w = img.shape[:2]
    if recording:
        text = "GUIDED TRAINING:  n skip this sign | r stop | q quit"
    else:
        text = ("Keys (click this window first): q quit | s save | c clear | [ ] brush | "
                "r train signs | t retrain | l log | d debug")
    darken(img, 0, h - 28, w, h)
    put_text(img, text, (12, h - 9), 0.5, YELLOW if recording else (200, 200, 200))


def draw_message(img, text):
    """Toast above the help bar, right of the status panel."""
    h, w = img.shape[:2]
    (tw, th), _ = cv2.getTextSize(text, FONT, 0.65, 2)
    x = max((w - tw) // 2, 395)
    darken(img, x - 10, h - 72 - th, x + tw + 10, h - 56)
    put_text(img, text, (x, h - 64), 0.65, YELLOW, 2)


def draw_record_panel(img, rec):
    """Guided training: sign list with progress on the left, big prompt at the top."""
    w = img.shape[1]
    current = min(rec.current, len(rec.labels) - 1)   # never index past the last sign
    x0, line = 12, 22
    y = config.TOOLBAR_HEIGHT + 30
    darken(img, 0, y - 22, 330, y + line * (len(rec.labels) + 1))
    put_text(img, f"TRAINING  sign {current + 1} of {len(rec.labels)}", (x0, y), 0.5, RED)
    for i, label in enumerate(rec.labels):
        y += line
        selected = i == current
        count, takes = rec.counts.get(label, 0), rec.takes.get(label, 0)
        color = YELLOW if selected else (GREEN if count else GRAY)
        put_text(img, f"{'>' if selected else ' '} {label}", (x0, y), 0.5, color, 2 if selected else 1)
        put_text(img, f"{count:4d} / {takes}", (x0 + 200, y), 0.5, color)

    label = rec.labels[current]
    bw, bh = 460, 18
    x, by = (w - bw) // 2, config.TOOLBAR_HEIGHT + 78
    darken(img, x - 14, by - 72, x + bw + 14, by + bh + 34)
    put_text(img, f"Show: {label}", (x, by - 38), 1.0, YELLOW, 2)
    put_text(img, f"take {rec.take}/{rec.takes_total}", (x + bw - 95, by - 38), 0.55)
    if rec.phase == "ready":
        status, color = f"Get ready... {rec.remaining:.0f}", WHITE
        done = 1 - rec.remaining / config.READY_SECONDS
    else:
        status, color = f"RECORDING {rec.remaining:.1f}s - move your hand a little", RED
        done = 1 - rec.remaining / config.RECORD_SECONDS
    put_text(img, status, (x, by - 8), 0.6, color, 2)
    cv2.rectangle(img, (x, by), (x + bw, by + bh), WHITE, 2)
    cv2.rectangle(img, (x, by), (x + int(bw * max(0.0, done)), by + bh), color, -1)
    if not rec.hands_visible:
        put_text(img, "No hand visible - hold your hand in view", (x, by + bh + 24), 0.6, RED, 2)
    elif rec.missed_hand and rec.phase == "ready":
        put_text(img, "Last take saw no hand - repeating it", (x, by + bh + 24), 0.6, RED, 2)
