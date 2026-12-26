"""Guided training: walks through every sign with a countdown, records each one
TAKES_PER_SIGN times, then reports that it is finished (the app then trains).

Phases per take:  READY (countdown, nothing recorded) -> RECORD (samples saved).
"""
import config


class GuidedSession:
    READY = "ready"
    RECORD = "record"
    DONE = "done"

    def __init__(self, recorder, labels=None, takes=None, ready_seconds=None):
        self.recorder = recorder
        self.labels = list(labels or config.SIGN_LABELS)
        self.takes = takes or config.TAKES_PER_SIGN
        self.ready_seconds = config.READY_SECONDS if ready_seconds is None else ready_seconds
        self.index = 0
        self.take = 0
        self.phase = self.READY
        self._phase_end = 0.0
        self.missed_hand = False   # True if the last take saw no hand at all

    def start(self, now: float):
        self.index, self.take = 0, 0
        self._enter_ready(now)

    @property
    def finished(self) -> bool:
        return self.phase == self.DONE

    @property
    def label(self) -> str:
        return self.labels[min(self.index, len(self.labels) - 1)]

    def remaining(self, now: float) -> float:
        if self.phase == self.READY:
            return max(0.0, self._phase_end - now)
        if self.phase == self.RECORD:
            return self.recorder.remaining(now)
        return 0.0

    def _enter_ready(self, now):
        self.phase = self.READY
        self._phase_end = now + self.ready_seconds

    def _advance(self, now, next_sign=False):
        self.take += 1
        if next_sign or self.take >= self.takes:
            self.take = 0
            self.index += 1
        if self.index >= len(self.labels):
            self.phase = self.DONE
        else:
            self._enter_ready(now)

    def skip(self, now: float):
        """Skip the rest of the current sign."""
        if self.phase == self.RECORD:
            self.recorder.stop_take()
        if not self.finished:
            self._advance(now, next_sign=True)

    def update(self, now: float, hands_with_ids) -> bool:
        """Advance the session; returns True once it has finished (also after skipping
        the last sign)."""
        if self.finished:
            return True
        if self.phase == self.READY and now >= self._phase_end:
            self._count_before = self.recorder.counts[self.label]
            self.recorder.start_take(self.label, now)
            self.phase = self.RECORD
        elif self.phase == self.RECORD:
            if self.recorder.update(now, hands_with_ids):   # take ended
                self.missed_hand = self.recorder.counts[self.label] == self._count_before
                if self.missed_hand:
                    self._enter_ready(now)   # no hand was seen: repeat this take
                else:
                    self._advance(now)
                    return self.finished
        return False
