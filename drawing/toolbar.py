"""Color/eraser buttons across the top, selected by hovering two fingers."""
from dataclasses import dataclass

import cv2
import numpy as np

import config


@dataclass
class Button:
    label: str
    color: tuple  # BGR, or None for the eraser
    x1: int
    y1: int
    x2: int
    y2: int

    def contains(self, point) -> bool:
        return self.x1 <= point[0] <= self.x2 and self.y1 <= point[1] <= self.y2


class Toolbar:
    def __init__(self, width: int, items=config.TOOLBAR_ITEMS,
                 height=config.TOOLBAR_HEIGHT, hover_seconds=config.TOOLBAR_HOVER_SECONDS):
        self.height = height
        self.hover_seconds = hover_seconds
        margin = 10
        bw = (width - margin * (len(items) + 1)) / len(items)
        self.buttons = [
            Button(label, color,
                   int(margin + i * (bw + margin)), margin,
                   int(margin + i * (bw + margin) + bw), height - margin)
            for i, (label, color) in enumerate(items)
        ]
        self.selected = 0
        self._hover = {}   # hand key -> [button index or None, start time, progress]

    @property
    def color(self):
        return self.buttons[self.selected].color

    @property
    def label(self) -> str:
        return self.buttons[self.selected].label

    @property
    def is_eraser(self) -> bool:
        return self.color is None

    def contains(self, point) -> bool:
        return point[1] < self.height

    def hover(self, point, now: float, key=0):
        """Track one hand's cursor; select a button after hovering on it long enough."""
        index = next((i for i, b in enumerate(self.buttons) if b.contains(point)), None)
        state = self._hover.get(key)
        if state is None or state[0] != index:
            state = self._hover[key] = [index, now, 0.0]
        if index is None or index == self.selected:
            state[2] = 0.0
            return
        state[2] = min(1.0, (now - state[1]) / self.hover_seconds)
        if state[2] >= 1.0:
            self.selected = index
            state[2] = 0.0

    def hover_progress(self, key=0) -> float:
        state = self._hover.get(key)
        return state[2] if state else 0.0

    def reset_hover(self, key=None):
        if key is None:
            self._hover.clear()
        else:
            self._hover.pop(key, None)

    def draw(self, frame):
        band = frame[:self.height]
        band[:] = (band * 0.35).astype(np.uint8)
        for i, b in enumerate(self.buttons):
            fill = (60, 60, 60) if b.color is None else b.color
            cv2.rectangle(frame, (b.x1, b.y1), (b.x2, b.y2), fill, -1)
            text_color = (0, 0, 0) if b.color is not None and sum(b.color) > 400 else (255, 255, 255)
            (tw, th), _ = cv2.getTextSize(b.label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.putText(frame, b.label, ((b.x1 + b.x2 - tw) // 2, (b.y1 + b.y2 + th) // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1, cv2.LINE_AA)
            if i == self.selected:
                cv2.rectangle(frame, (b.x1 - 3, b.y1 - 3), (b.x2 + 3, b.y2 + 3), (255, 255, 255), 3)
        for index, _start, progress in self._hover.values():
            if index is not None and progress > 0:
                b = self.buttons[index]
                x = int(b.x1 + (b.x2 - b.x1) * progress)
                cv2.rectangle(frame, (b.x1, b.y2 - 8), (x, b.y2), (255, 255, 255), -1)
