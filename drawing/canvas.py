"""Persistent drawing layer that survives between camera frames."""
import time
from pathlib import Path

import cv2
import numpy as np

ERASE = (0, 0, 0)  # black pixels on the canvas mean "empty"


class Canvas:
    def __init__(self, width: int, height: int):
        self.image = np.zeros((height, width, 3), dtype=np.uint8)
        self._last = {}   # pen id -> last point; one pen per hand

    def pen_up(self, pen=0):
        """Stop this pen's stroke so its next point does not connect to it."""
        self._last.pop(pen, None)

    def draw_to(self, point, color, thickness: int, pen=0):
        """Continue this pen's stroke to `point`. color=None erases."""
        color = ERASE if color is None else color
        point = (int(point[0]), int(point[1]))
        last = self._last.get(pen)
        if last is None:
            cv2.circle(self.image, point, max(1, thickness // 2), color, -1)
        else:
            cv2.line(self.image, last, point, color, thickness)
        self._last[pen] = point

    def clear(self):
        self.image[:] = 0
        self._last.clear()

    def overlay(self, frame):
        """Return a copy of `frame` with the strokes painted on top."""
        out = frame.copy()
        mask = self.image.any(axis=2)
        out[mask] = self.image[mask]
        return out

    def save(self, directory) -> Path:
        """Save the drawing on a white background as PNG; return the path."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"air_canvas_{time.strftime('%Y%m%d_%H%M%S')}.png"
        out = np.full_like(self.image, 255)
        mask = self.image.any(axis=2)
        out[mask] = self.image[mask]
        if not cv2.imwrite(str(path), out):
            raise OSError(f"Could not write {path}")
        return path
