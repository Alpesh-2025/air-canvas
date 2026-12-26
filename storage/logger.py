"""Optional, throttled CSV log of all 21 landmarks per hand.

Each row has normalized image coordinates (x, y, z) and 3D world coordinates
(wx, wy, wz, metres). The world coordinates are what the finger rules use, so
a log of a sign that is detected wrongly is enough to tune or test the rules.
It is also training data for an optional ML classifier later.
"""
import csv
import time
from pathlib import Path

import config


class LandmarkLogger:
    HEADER = (["timestamp", "hand_id", "handedness", "sign", "gesture", "mode"]
              + [f"{axis}{i}" for i in range(21) for axis in "xyz"]
              + [f"w{axis}{i}" for i in range(21) for axis in "xyz"])

    def __init__(self, directory=None, interval=None):
        # Read config here, not in the signature, so changes to config (and the
        # test isolation in tests/conftest.py) are respected.
        self.directory = Path(directory or config.DATA_DIR)
        self.interval = config.LOG_INTERVAL_SECONDS if interval is None else interval
        self.path = None
        self._file = None
        self._writer = None
        self._last = {}   # hand id -> time of its last row

    @property
    def active(self) -> bool:
        return self._file is not None

    def start(self) -> Path:
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / f"landmarks_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        self._file = open(self.path, "w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(self.HEADER)
        self._last.clear()
        return self.path

    def stop(self):
        if self._file is not None:
            self._file.close()
        self._file = self._writer = None

    def log(self, now, hand_id, hand, sign, gesture, mode):
        """Write one row for this hand if enough time has passed since its last row."""
        if not self.active or now - self._last.get(hand_id, float("-inf")) < self.interval:
            return
        self._last[hand_id] = now
        coords = [f"{v:.5f}" for v in hand.normalized.reshape(-1)]
        world = [f"{v:.5f}" for v in hand.world.reshape(-1)]
        self._writer.writerow(
            [f"{time.time():.3f}", hand_id, hand.handedness,
             sign or "", gesture.name if gesture else "", mode.name]
            + coords + world)
