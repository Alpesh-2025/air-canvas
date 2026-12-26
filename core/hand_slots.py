"""Keeps each hand's state (pen, gesture history, smoothing) attached to the same
physical hand across frames. MediaPipe does not give hands stable ids, and the
order of hands in its result can swap, so hands are matched to the slot whose
last wrist position is nearest."""
from dataclasses import dataclass, field
from typing import Optional

import config
from core.geometry import distance
from core.gestures import GestureDebouncer
from core.smoothing import PointSmoother
from core.state_machine import StateMachine


@dataclass
class HandSlot:
    id: int
    debouncer: GestureDebouncer = field(default_factory=GestureDebouncer)
    sign_debouncer: GestureDebouncer = field(
        default_factory=lambda: GestureDebouncer(config.SIGN_DEBOUNCE_FRAMES))
    fsm: StateMachine = field(default_factory=StateMachine)
    smoother: PointSmoother = field(default_factory=PointSmoother)
    fingers: Optional[tuple] = None
    wrist: Optional[tuple] = None   # last wrist pixel; None while no hand is in this slot


class HandSlots:
    def __init__(self, count=config.NUM_HANDS):
        self.slots = [HandSlot(i) for i in range(count)]

    def assign(self, hands) -> list:
        """Return [(slot, hand or None)] for every slot, matching by nearest wrist."""
        hands = list(hands)[:len(self.slots)]
        pairs, used_hands = {}, set()

        candidates = sorted(
            (distance(hand.pixels[0], slot.wrist), hi, slot.id)
            for hi, hand in enumerate(hands)
            for slot in self.slots if slot.wrist is not None)
        for _d, hi, si in candidates:
            if hi not in used_hands and si not in pairs:
                pairs[si] = hands[hi]
                used_hands.add(hi)

        free = [s.id for s in self.slots if s.id not in pairs]
        for hi, hand in enumerate(hands):
            if hi not in used_hands:
                pairs[free.pop(0)] = hand

        result = []
        for slot in self.slots:
            hand = pairs.get(slot.id)
            slot.wrist = tuple(int(v) for v in hand.pixels[0]) if hand is not None else None
            result.append((slot, hand))
        return result
