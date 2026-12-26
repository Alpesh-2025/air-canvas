import pytest

from core.gestures import Gesture, GestureDebouncer, classify_gesture, fingers_up
from tests.hand_factory import make_hand, rotation

ALL = dict(thumb=True, index=True, middle=True, ring=True, pinky=True)


def test_open_hand_all_fingers_up():
    assert fingers_up(make_hand(**ALL)) == (True,) * 5


def test_fist_all_fingers_down():
    assert fingers_up(make_hand()) == (False,) * 5


@pytest.mark.parametrize("fingers, expected", [
    ({}, Gesture.FIST),
    ({"thumb": True}, Gesture.FIST),
    ({"index": True}, Gesture.POINT),
    ({"index": True, "thumb": True}, Gesture.POINT),     # thumb ignored
    ({"index": True, "middle": True}, Gesture.TWO),
    ({"middle": True}, Gesture.POINT),     # MediaPipe mislabelled a lone index finger
    (ALL, Gesture.OPEN),
    ({"index": True, "middle": True, "ring": True, "pinky": True}, Gesture.OPEN),  # thumb ignored
    ({"pinky": True}, Gesture.OTHER),
    ({"index": True, "pinky": True}, Gesture.OTHER),
])
def test_gesture_from_synthetic_hand(fingers, expected):
    assert classify_gesture(fingers_up(make_hand(**fingers))) is expected


@pytest.mark.parametrize("angles", [(0, 0, 45), (0, 0, -60), (30, 0, 0), (0, 50, 0), (20, -35, 90), (0, 0, 180)])
@pytest.mark.parametrize("fingers", [ALL, {}, {"index": True}, {"index": True, "middle": True}])
def test_rotation_does_not_change_result(angles, fingers):
    world = make_hand(**fingers)
    rotated = world @ rotation(*angles).T
    assert fingers_up(rotated) == fingers_up(world)


def test_hysteresis_keeps_previous_state_in_between_thresholds():
    world = make_hand(index=135)  # between DOWN (120) and UP (150)
    assert fingers_up(world)[1] is False
    assert fingers_up(world, previous=(False,) * 5)[1] is False
    assert fingers_up(world, previous=(False, True, False, False, False))[1] is True


def test_clearly_bent_finger_drops_even_if_previously_up():
    world = make_hand(index=100)
    assert fingers_up(world, previous=(False, True, False, False, False))[1] is False


def test_debouncer_waits_for_stable_frames():
    d = GestureDebouncer(frames=3)
    assert d.update(Gesture.POINT) is None
    assert d.update(Gesture.POINT) is None
    assert d.update(Gesture.POINT) is Gesture.POINT
    # A short flicker does not change the stable gesture.
    assert d.update(Gesture.TWO) is Gesture.POINT
    assert d.update(Gesture.POINT) is Gesture.POINT


def test_debouncer_drops_immediately_when_hand_lost():
    d = GestureDebouncer(frames=2)
    d.update(Gesture.POINT)
    d.update(Gesture.POINT)
    assert d.update(None) is None
    assert d.update(Gesture.POINT) is None  # must re-qualify
