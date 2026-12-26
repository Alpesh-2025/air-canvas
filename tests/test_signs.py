import numpy as np
import pytest

from core.gestures import fingers_up
from core.hand_slots import HandSlots
from core.signs import Sign, recognize_sign
from tests.hand_factory import make_hand, make_result, rotation

THUMB_POINTS_UP = 63.43    # z-rotation that turns the synthetic thumb straight up on screen


def sign_of(world):
    result = make_result(world)
    return recognize_sign(result.world, result.pixels, fingers_up(result.world))


@pytest.mark.parametrize("fingers, expected", [
    ({}, Sign.FIST),
    ({"index": True}, Sign.POINT),
    ({"thumb": True, "index": True}, Sign.L_SHAPE),
    ({"index": True, "middle": True}, Sign.PEACE),
    ({"index": True, "middle": True, "ring": True}, Sign.THREE),
    ({"thumb": True, "index": True, "middle": True}, Sign.THREE),
    ({"index": True, "middle": True, "ring": True, "pinky": True}, Sign.FOUR),
    ({"thumb": True, "index": True, "middle": True, "ring": True, "pinky": True}, Sign.OPEN),
    ({"index": True, "pinky": True}, Sign.ROCK),
    ({"thumb": True, "index": True, "pinky": True}, Sign.LOVE),
    ({"thumb": True, "pinky": True}, Sign.CALL),
    ({"middle": True, "ring": True}, Sign.UNKNOWN),
])
def test_finger_pattern_signs(fingers, expected):
    assert sign_of(make_hand(**fingers)) is expected


def test_thumb_direction_on_screen():
    world = make_hand(thumb=True)
    assert sign_of(world @ rotation(z_deg=THUMB_POINTS_UP).T) is Sign.THUMBS_UP
    assert sign_of(world @ rotation(z_deg=THUMB_POINTS_UP + 180).T) is Sign.THUMBS_DOWN
    assert sign_of(world) is Sign.THUMB_OUT    # synthetic thumb points mostly sideways


# Beyond -20 the synthetic fist's index knuckle rises above its short thumb, which is
# correctly not a thumbs up; real thumbs sit well above the knuckles.
@pytest.mark.parametrize("tilt", [-15, 15, 30, 40])
def test_thumbs_up_tolerates_tilt(tilt):
    world = make_hand(thumb=True) @ rotation(z_deg=THUMB_POINTS_UP + tilt).T
    assert sign_of(world) is Sign.THUMBS_UP


def test_thumbs_up_even_when_3d_thumb_rule_fails():
    # Image shows a clear thumbs up, but the 3D landmarks say the thumb is folded:
    # the on-screen check alone must be enough.
    up = make_result(make_hand(thumb=True) @ rotation(z_deg=THUMB_POINTS_UP).T)
    folded = make_hand()
    fingers = fingers_up(folded)
    assert fingers[0] is False
    assert recognize_sign(folded, up.pixels, fingers) is Sign.THUMBS_UP


def test_thumb_too_tilted_is_not_thumbs_up():
    world = make_hand(thumb=True) @ rotation(z_deg=THUMB_POINTS_UP + 60).T
    assert sign_of(world) is not Sign.THUMBS_UP


def test_thumb_tip_level_with_knuckles_is_not_thumbs_up():
    # Thumb points up but its tip does not rise above the fingers.
    result = make_result(make_hand(thumb=True) @ rotation(z_deg=THUMB_POINTS_UP).T)
    pixels = result.pixels.copy()
    pixels[5:, 1] = pixels[4, 1] - 5     # move all finger points above the thumb tip
    assert recognize_sign(result.world, pixels, fingers_up(result.world)) is not Sign.THUMBS_UP


def test_thumb_hysteresis():
    from core.gestures import thumb_up
    import config
    world = make_hand(thumb=True)
    # A thumb between the two spread thresholds stays as it was.
    from core.gestures import thumb_metrics
    _reach, spread = thumb_metrics(world)
    config_spread, config_down = config.THUMB_SPREAD, config.THUMB_SPREAD_DOWN
    try:
        config.THUMB_SPREAD, config.THUMB_SPREAD_DOWN = spread + 0.05, spread - 0.05
        assert thumb_up(world, was_up=False) is False
        assert thumb_up(world, was_up=True) is True
    finally:
        config.THUMB_SPREAD, config.THUMB_SPREAD_DOWN = config_spread, config_down


def test_app_marks_thumb_up_when_screen_check_sees_it():
    from app import AirCanvas
    app = AirCanvas(1280, 720)
    up = make_result(make_hand(thumb=True) @ rotation(z_deg=THUMB_POINTS_UP).T)
    up.world = make_hand().astype(np.float32)       # 3D rule says thumb folded
    for i in range(5):
        app.step(np.zeros((720, 1280, 3), np.uint8), [up], i / 30)
    slot = app.hands.slots[0]
    assert slot.sign_debouncer.stable == Sign.THUMBS_UP
    assert slot.fingers[0] is True


def _touch_thumb_to_index(world):
    world = world.copy()
    world[4] = world[8] + np.array([0.005, 0.0, 0.0])
    return world


def test_ok_sign():
    world = _touch_thumb_to_index(make_hand(index=90, middle=True, ring=True, pinky=True))
    assert sign_of(world) is Sign.OK


def test_pinch():
    world = _touch_thumb_to_index(make_hand(index=130))
    assert sign_of(world) is Sign.PINCH


def test_curled_index_touching_thumb_is_still_a_fist():
    world = _touch_thumb_to_index(make_hand())
    assert sign_of(world) is Sign.FIST


def test_hand_slots_keep_identity_when_order_swaps():
    slots = HandSlots(2)
    left = make_result(make_hand(index=True), x_shift=-300)
    right = make_result(make_hand(), x_shift=300)
    first = {s.id: h for s, h in slots.assign([left, right])}
    second = {s.id: h for s, h in slots.assign([right, left])}   # MediaPipe swapped order
    assert first == second


def test_hand_slots_free_slot_when_hand_leaves():
    slots = HandSlots(2)
    a = make_result(make_hand(), x_shift=-300)
    b = make_result(make_hand(), x_shift=300)
    slots.assign([a, b])
    pairs = slots.assign([b])
    assert [h is b for _s, h in pairs] == [False, True]
    assert pairs[0][0].wrist is None
