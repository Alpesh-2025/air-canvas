"""Exponential smoothing for the drawing cursor to remove jitter."""
import numpy as np

import config


class PointSmoother:
    def __init__(self, alpha=config.SMOOTHING_ALPHA):
        self.alpha = alpha
        self._value = None

    def update(self, point) -> tuple:
        p = np.asarray(point, dtype=float)
        if self._value is None:
            self._value = p
        else:
            self._value = self.alpha * p + (1 - self.alpha) * self._value
        return int(round(self._value[0])), int(round(self._value[1]))

    def reset(self):
        """Forget history, so the next point starts fresh (no lag from an old position)."""
        self._value = None
