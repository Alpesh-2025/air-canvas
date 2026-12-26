"""Recording, training and using the sign model, with synthetic hands."""
import numpy as np
import pytest

import config
from app import AirCanvas
from core.gestures import Gesture, gesture_for_sign
from core.sign_model import SignModel, features, train
from core.state_machine import Mode
from storage.guided_session import GuidedSession
from storage.sample_recorder import SampleRecorder
from tests.hand_factory import make_hand, make_result, rotation

SIGNS = {
    "Fist": {},
    "Thumbs up": {"thumb": True},
    "Pointing": {"index": True},
    "Peace": {"index": True, "middle": True},
    "Rock": {"index": True, "pinky": True},
}
UP = 63.43   # rotation that makes the synthetic thumb point up


def noisy_hand(name, rng):
    world = make_hand(**SIGNS[name])
    angles = rng.uniform(-12, 12, size=3)
    if name == "Thumbs up":
        angles[2] += UP
    world = world @ rotation(*angles).T + rng.normal(0, 0.002, world.shape)
    return make_result(world, x_shift=int(rng.uniform(-200, 200)))


def record_dataset(takes_per_sign=3, frames=12, seed=0):
    rng = np.random.default_rng(seed)
    rec = SampleRecorder()
    t = 0.0
    for name in SIGNS:
        for _ in range(takes_per_sign):
            rec.start_take(name, t)
            for _ in range(frames):
                t += 0.06
                rec.update(t, [(0, noisy_hand(name, rng))])
            t += config.RECORD_SECONDS        # end the take
            rec.update(t, [])
    return rec


def test_recorder_counts_and_reloads():
    rec = record_dataset(takes_per_sign=2, frames=5)
    assert rec.counts["Peace"] == 10 and len(rec.takes["Peace"]) == 2
    again = SampleRecorder()
    assert again.counts == rec.counts


def test_train_reports_accuracy_on_unseen_takes_and_predicts():
    record_dataset()
    report = train()
    assert report["accuracy"] is not None and report["accuracy"] > 0.9
    assert sorted(report["labels"]) == sorted(SIGNS)
    model = SignModel.load_if_exists()
    rng = np.random.default_rng(99)
    for name in SIGNS:
        label, confidence = model.predict(noisy_hand(name, rng))
        assert label == name and confidence > 0.5


def test_train_needs_recordings_and_two_signs():
    with pytest.raises(FileNotFoundError):
        train()
    rec = SampleRecorder()
    rec.start_take("Fist", 0.0)
    rec.update(0.1, [(0, make_result(make_hand()))])
    with pytest.raises(ValueError):
        train()


def test_two_takes_per_sign_is_enough_to_measure_accuracy():
    record_dataset(takes_per_sign=2)            # the guided-training default
    report = train()
    assert report["accuracy"] is not None and report["accuracy"] > 0.9


def test_single_take_gives_warning_and_no_accuracy():
    record_dataset(takes_per_sign=1)
    report = train()
    assert report["accuracy"] is None and report["warnings"]


def test_left_hand_features_mirror_right_hand():
    right = make_result(make_hand(thumb=True, index=True))
    mirrored_pixels = right.pixels.copy()
    mirrored_pixels[:, 0] = 1280 - mirrored_pixels[:, 0]
    mirrored_world = right.world.copy()
    mirrored_world[:, 0] *= -1
    assert np.allclose(features(right.pixels, right.world, "Right"),
                       features(mirrored_pixels, mirrored_world, "Left"))


def test_features_ignore_hand_size_and_position():
    a = make_result(make_hand(index=True))
    b_pixels = a.pixels * 2 + 100     # closer to the camera and moved
    assert np.allclose(features(a.pixels, a.world, "Right"),
                       features(b_pixels, a.world * 1.3, "Right"))


def test_sign_to_gesture_mapping():
    assert gesture_for_sign("Pointing") is Gesture.POINT
    assert gesture_for_sign("Peace") is Gesture.TWO
    assert gesture_for_sign("Fist") is Gesture.FIST
    assert gesture_for_sign("Open palm") is Gesture.OPEN
    assert gesture_for_sign("Thumbs up") is Gesture.OTHER
    assert gesture_for_sign("Unknown") is Gesture.OTHER


def test_guided_training_records_trains_and_uses_model(monkeypatch):
    monkeypatch.setattr(config, "SIGN_LABELS", list(SIGNS))
    monkeypatch.setattr(config, "TAKES_PER_SIGN", 3)
    app = AirCanvas(1280, 720)
    assert app.model is None
    rng = np.random.default_rng(1)
    t = 0.0
    app.handle_key(ord("r"), t)                 # one key starts everything
    assert app.record_mode
    for _ in range(2000):
        if not app.record_mode:
            break
        t += 0.1
        name = app.session.label                 # the user shows the sign that is asked for
        app.step(np.zeros((720, 1280, 3), np.uint8), [noisy_hand(name, rng)], t)
        assert mode_of(app) is not Mode.DRAW    # never draws while training
    assert not app.record_mode                  # finished on its own
    assert not app.canvas.image.any()
    assert app.model is None                    # "Training..." is shown first,
    t += 0.1
    app.step(np.zeros((720, 1280, 3), np.uint8), [], t)
    assert app.model is not None                # then it trains on the next frame
    assert all(len(app.recorder.takes[n]) == 3 for n in SIGNS)

    # The model now drives both the label and drawing.
    for _ in range(config.DEBOUNCE_FRAMES + 3):
        t += 0.05
        app.step(np.zeros((720, 1280, 3), np.uint8), [noisy_hand("Pointing", rng)], t)
    slot = app.hands.slots[0]
    assert slot.sign_debouncer.stable == "Pointing"
    assert mode_of(app) is Mode.DRAW and app.canvas.image.any()

    for _ in range(config.DEBOUNCE_FRAMES + 3):
        t += 0.05
        app.step(np.zeros((720, 1280, 3), np.uint8), [noisy_hand("Thumbs up", rng)], t)
    assert slot.sign_debouncer.stable == "Thumbs up"
    assert mode_of(app) is Mode.IDLE             # thumbs up lifts the pen


def mode_of(app):
    return app.hands.slots[0].fsm.mode


def test_guided_session_countdown_then_record_then_next_sign():
    rec = SampleRecorder()
    s = GuidedSession(rec, labels=["Fist", "Peace"], takes=2, ready_seconds=3)
    s.start(0.0)
    hand = [(0, make_result(make_hand()))]
    s.update(1.0, hand)
    assert s.phase == s.READY and rec.counts["Fist"] == 0     # nothing during countdown
    s.update(3.0, hand)
    assert s.phase == s.RECORD
    s.update(3.5, hand)
    assert rec.counts["Fist"] == 1
    s.update(3.0 + config.RECORD_SECONDS, hand)               # take 1 ends
    assert s.phase == s.READY and s.label == "Fist" and s.take == 1
    s.skip(8.0)
    assert s.label == "Peace" and s.take == 0
    s.skip(8.5)
    assert s.finished


def test_guided_session_repeats_take_when_no_hand_seen():
    rec = SampleRecorder()
    s = GuidedSession(rec, labels=["Fist"], takes=1, ready_seconds=1)
    s.start(0.0)
    s.update(1.0, [])                    # starts recording
    s.update(1.5, [])                    # no hand
    s.update(1.0 + config.RECORD_SECONDS, [])
    assert not s.finished and s.missed_hand and s.label == "Fist"


def test_skipping_the_last_sign_ends_training_without_crashing(monkeypatch):
    monkeypatch.setattr(config, "SIGN_LABELS", ["Fist", "Peace"])
    app = AirCanvas(1280, 720)
    app.handle_key(ord("r"), 0.0)
    app.handle_key(ord("n"), 0.1)
    app.handle_key(ord("n"), 0.2)            # skip the last sign
    frame = np.zeros((720, 1280, 3), np.uint8)
    app.step(frame, [], 0.3)                 # used to raise IndexError while drawing the panel
    assert not app.record_mode
    app.step(frame, [], 0.4)                 # tries to train: nothing recorded -> message, no crash
    assert "No recordings" in app._message


def test_guided_session_update_reports_finished_after_skip():
    s = GuidedSession(SampleRecorder(), labels=["Fist"], takes=1, ready_seconds=1)
    s.start(0.0)
    s.skip(0.5)
    assert s.update(0.6, []) is True


def test_logger_follows_config_data_dir(tmp_path, monkeypatch):
    from storage.logger import LandmarkLogger
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "elsewhere")
    assert LandmarkLogger().directory == tmp_path / "elsewhere"


def test_model_thumbs_up_lights_the_thumb(monkeypatch):
    app = AirCanvas(1280, 720)

    class FakeModel:
        labels = ["Thumbs up"]
        def predict(self, hand):
            return "Thumbs up", 0.99
    app.model = FakeModel()
    fist = make_result(make_hand())               # 3D rule: thumb folded
    fingers, _gesture, sign, _conf = app._classify(app.hands.slots[0], fist)
    assert sign == "Thumbs up" and fingers[0] is True


def test_r_key_stops_training_early():
    app = AirCanvas(1280, 720)
    app.handle_key(ord("r"), 0.0)
    app.handle_key(ord("r"), 1.0)
    assert not app.record_mode and not app.recorder.recording


def test_handedness_is_swapped_for_mirrored_image():
    from core.hand_tracker import HandTracker
    tracker = object.__new__(HandTracker)   # no model needed for the label logic
    tracker.swap_handedness = True
    assert tracker._label("Left") == "Right" and tracker._label("Right") == "Left"
    tracker.swap_handedness = False
    assert tracker._label("Left") == "Left"


def test_prediction_is_fast_enough_for_live_video():
    import time
    record_dataset()
    train()
    model = SignModel.load_if_exists()
    hand = noisy_hand("Peace", np.random.default_rng(3))
    model.predict(hand)
    start = time.perf_counter()
    for _ in range(20):
        model.predict(hand)
    per_call_ms = (time.perf_counter() - start) / 20 * 1000
    assert per_call_ms < 25, per_call_ms
