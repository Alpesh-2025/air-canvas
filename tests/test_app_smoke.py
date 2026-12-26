"""Runs the whole per-frame pipeline (no webcam) with synthetic hands."""
import numpy as np

import config
from app import AirCanvas
from core.signs import Sign
from core.state_machine import Mode
from storage.logger import LandmarkLogger
from tests.hand_factory import make_hand, make_result

W, H = 1280, 720
OPEN = dict(thumb=True, index=True, middle=True, ring=True, pinky=True)


def frame():
    return np.full((H, W, 3), 40, dtype=np.uint8)


def run(app, hands, start, frames, dt=1 / 30):
    out = None
    for i in range(frames):
        out = app.step(frame(), hands, start + i * dt)
    return out


def mode(app, slot=0):
    return app.hands.slots[slot].fsm.mode


def test_no_hand_renders_full_frame():
    app = AirCanvas(W, H)
    out = app.step(frame(), [], 0.0)
    assert out.shape == (H, W, 3)
    assert mode(app) is Mode.NO_HAND


def test_visible_hand_is_never_reported_as_no_hand():
    # Screenshot bug: a hand that just appeared showed "NO HAND" until its gesture settled.
    app = AirCanvas(W, H)
    app.step(frame(), [make_result(make_hand(index=True))], 0.0)
    assert mode(app) is Mode.IDLE


def test_lone_middle_finger_label_still_draws_at_raised_tip():
    app = AirCanvas(W, H)
    hand = make_result(make_hand(middle=True))
    run(app, [hand], 0.0, config.DEBOUNCE_FRAMES + 3)
    assert mode(app) is Mode.DRAW
    x, y = hand.pixels[12]
    assert app.canvas.image[y - 3:y + 4, x - 3:x + 4].any()   # drew at the raised fingertip


def _pointing_into_toolbar(button):
    """A pointing hand moved so its index fingertip sits on a toolbar button."""
    hand = make_result(make_hand(index=True))
    target = np.array([(button.x1 + button.x2) // 2, (button.y1 + button.y2) // 2])
    hand.pixels = hand.pixels + (target - hand.pixels[8])
    return hand


def test_index_finger_on_a_color_selects_it():
    app = AirCanvas(W, H)
    green = app.toolbar.buttons[3]
    hand = _pointing_into_toolbar(green)
    run(app, [hand], 0.0, config.DEBOUNCE_FRAMES + 3)          # pointing, but < 0.7 s on it
    assert app.toolbar.selected == 0
    run(app, [hand], 1.0, 30)                                  # ~1 s on the button
    assert app.toolbar.label == "Green"
    assert not app.canvas.image.any()                          # nothing painted in the toolbar


def test_index_finger_selects_eraser():
    app = AirCanvas(W, H)
    run(app, [_pointing_into_toolbar(app.toolbar.buttons[-1])], 0.0, 40)
    assert app.toolbar.is_eraser


def test_keys_give_feedback_and_change_settings():
    app = AirCanvas(W, H)
    app.handle_key(ord("]"), 0.0)
    assert app.brush_size == config.BRUSH_SIZE + 2 and "Brush size" in app._message
    app.handle_key(ord("["), 0.1)
    assert app.brush_size == config.BRUSH_SIZE
    app.canvas.draw_to((300, 300), (0, 0, 255), 10)
    app.handle_key(ord("c"), 0.2)
    assert not app.canvas.image.any()


def test_terminal_keys_are_read(monkeypatch):
    import app as app_module

    class FakeMsvcrt:
        def __init__(self, chars):
            self.chars = list(chars)
        def kbhit(self):
            return bool(self.chars)
        def getwch(self):
            return self.chars.pop(0)

    monkeypatch.setattr(app_module, "msvcrt", FakeMsvcrt(["c", "\xe0", "H", "q"]))
    assert app_module.terminal_keys() == [ord("c"), ord("q")]   # arrow key skipped
    monkeypatch.setattr(app_module, "msvcrt", None)
    assert app_module.terminal_keys() == []


def test_training_error_does_not_crash_the_app(monkeypatch):
    import app as app_module

    def broken_train():
        raise RuntimeError("disk full")
    monkeypatch.setattr(app_module, "train", broken_train)
    app = AirCanvas(W, H)
    app.train_model(0.0)                       # must not raise
    assert "Training failed" in app._message and app.model is None


def test_pointing_draws_and_open_palm_clears():
    app = AirCanvas(W, H)
    run(app, [make_result(make_hand(index=True))], 0.0, config.DEBOUNCE_FRAMES + 5)
    assert mode(app) is Mode.DRAW
    assert app.canvas.image.any()

    palm = make_result(make_hand(**OPEN))
    run(app, [palm], 1.0, config.DEBOUNCE_FRAMES + int(config.CLEAR_HOLD_SECONDS * 30) + 5)
    assert not app.canvas.image.any()


def test_fist_pauses_without_drawing():
    app = AirCanvas(W, H)
    run(app, [make_result(make_hand())], 0.0, 10)
    assert mode(app) is Mode.PAUSED
    assert not app.canvas.image.any()


def test_two_fingers_select_mode_does_not_draw():
    app = AirCanvas(W, H)
    run(app, [make_result(make_hand(index=True, middle=True))], 0.0, 10)
    assert mode(app) is Mode.SELECT
    assert not app.canvas.image.any()


def test_two_hands_draw_at_the_same_time():
    app = AirCanvas(W, H)
    left = make_result(make_hand(index=True), x_shift=-350)
    right = make_result(make_hand(index=True), x_shift=350)
    run(app, [left, right], 0.0, 10)
    assert mode(app, 0) is Mode.DRAW and mode(app, 1) is Mode.DRAW
    drawn_columns = np.flatnonzero(app.canvas.image.any(axis=(0, 2)))
    assert drawn_columns.min() < W // 2 - 200 and drawn_columns.max() > W // 2 + 200
    assert not app.canvas.image[:, W // 2].any()   # strokes are separate, not joined


def test_two_hands_show_their_own_signs():
    app = AirCanvas(W, H)
    hands = [make_result(make_hand(index=True, middle=True), x_shift=-350),
             make_result(make_hand(index=True, pinky=True), x_shift=350)]
    run(app, hands, 0.0, 10)
    signs = [s.sign_debouncer.stable for s in app.hands.slots]
    assert signs == [Sign.PEACE, Sign.ROCK]


def test_debug_logging_and_keys(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DRAWINGS_DIR", tmp_path / "drawings")
    app = AirCanvas(W, H)
    app.logger.directory = tmp_path / "data"
    app.logger.interval = 0
    assert app.handle_key(ord("d"), 0.0) and app.show_debug
    app.handle_key(ord("l"), 0.0)
    hands = [make_result(make_hand(index=True), x_shift=-300),
             make_result(make_hand(), x_shift=300)]
    run(app, hands, 0.0, 10)
    app.handle_key(ord("s"), 1.0)
    app.handle_key(ord("l"), 1.0)
    rows = app.logger.path.read_text().splitlines()
    assert rows[0].split(",") == LandmarkLogger.HEADER
    assert len(rows) == 1 + 2 * 10 and len(rows[1].split(",")) == 6 + 63 + 63
    assert list((tmp_path / "drawings").glob("*.png"))
    app.handle_key(ord("]"), 1.0)
    assert app.brush_size == config.BRUSH_SIZE + 2
    assert app.handle_key(ord("q"), 1.0) is False
