"""Appends labelled hand samples to data/signs/samples.csv for training.

Raw landmarks are stored (not features), so the feature design can change
later without re-recording. Each recording take gets its own id, so training
can measure accuracy on takes it never saw.
"""
import csv
import time
from collections import Counter, defaultdict
from pathlib import Path

import config


class SampleRecorder:
    HEADER = (["label", "take", "handedness"]
              + [f"p{a}{i}" for i in range(21) for a in "xy"]
              + [f"w{a}{i}" for i in range(21) for a in "xyz"])

    def __init__(self, path=None):
        self.path = Path(path or config.SAMPLES_PATH)
        self.counts = Counter()
        self.takes = defaultdict(set)
        self._take = None
        self._label = None
        self._until = 0.0
        self._last = {}
        if self.path.exists():
            with open(self.path, newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    self.counts[row["label"]] += 1
                    self.takes[row["label"]].add(row["take"])

    @property
    def recording(self) -> bool:
        return self._take is not None

    def remaining(self, now) -> float:
        return max(0.0, self._until - now) if self.recording else 0.0

    def start_take(self, label: str, now: float):
        self._label = label
        self._take = f"{int(time.time() * 1000)}"
        self._until = now + config.RECORD_SECONDS
        self._last.clear()

    def stop_take(self):
        """End the current take early (samples already written are kept)."""
        self._take = None

    def update(self, now: float, hands_with_ids):
        """Record the visible hands during a take. Returns True when the take just ended."""
        if not self.recording:
            return False
        if now >= self._until:
            self._take = None
            return True
        new_file = not self.path.exists()
        rows = []
        for hand_id, hand in hands_with_ids:
            if now - self._last.get(hand_id, float("-inf")) < config.RECORD_INTERVAL_SECONDS:
                continue
            self._last[hand_id] = now
            rows.append([self._label, self._take, hand.handedness]
                        + [int(v) for v in hand.pixels.reshape(-1)]
                        + [f"{v:.5f}" for v in hand.world.reshape(-1)])
        if rows:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                if new_file:
                    writer.writerow(self.HEADER)
                writer.writerows(rows)
            self.counts[self._label] += len(rows)
            self.takes[self._label].add(self._take)
        return False
