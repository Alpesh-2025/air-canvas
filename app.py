"""Air Canvas: draw in the air with your index finger (up to two hands).

Run:  .venv\\Scripts\\python.exe app.py

Controls (each hand on its own):
  index finger only        draw
  index + middle fingers   move cursor; hover a toolbar button to pick it
  fist                     pause (pen up)
  open palm, held 1 s      clear the canvas
Named signs (thumbs up, peace, OK, rock, ...) are shown above each hand.
Press r for guided training: it walks through every sign, records your hand
and trains a model on it automatically.
"""
import os
import sys
import time

os.environ.setdefault("GLOG_minloglevel", "2")  # quieter MediaPipe startup logs

import cv2
import numpy as np

try:
    import msvcrt   # Windows: lets keys typed in the terminal work too
except ImportError:
    msvcrt = None

import config
from core.camera import Camera
from core.geometry import midpoint
from core.gestures import Gesture, classify_gesture, fingers_up, gesture_for_sign
from core.hand_slots import HandSlots
from core.hand_tracker import HandTracker
from core.sign_model import SignModel, train
from core.signs import Sign, recognize_sign
from core.state_machine import Mode
from drawing.canvas import Canvas
from drawing.renderer import HandView, RecordView, View, render
from drawing.toolbar import Toolbar
from storage.guided_session import GuidedSession
from storage.logger import LandmarkLogger
from storage.sample_recorder import SampleRecorder

MESSAGE_SECONDS = 2.5


def pointing_tip(pixels):
    """Fingertip used for drawing: index or middle, whichever reaches farther from
    the wrist (MediaPipe sometimes labels a lone raised index as the middle finger)."""
    wrist = pixels[0]
    return max((pixels[8], pixels[12]), key=lambda p: np.hypot(*(p - wrist)))


class AirCanvas:
    """All per-frame logic, independent of the camera and the window."""

    def __init__(self, width: int, height: int):
        self.canvas = Canvas(width, height)
        self.toolbar = Toolbar(width)
        self.hands = HandSlots()
        self.logger = LandmarkLogger()
        self.recorder = SampleRecorder()
        self.model = SignModel.load_if_exists()
        self.session = None          # GuidedSession while training signs
        self._train_pending = False  # train on the next frame, after "Training..." is shown
        self.brush_size = config.BRUSH_SIZE
        self.show_debug = False
        self.fps = 0.0
        self._last_time = None
        self._message = ""
        self._message_until = 0.0

    @property
    def record_mode(self) -> bool:
        return self.session is not None

    def notify(self, text: str, now: float):
        print(text)
        self._message = text
        self._message_until = now + MESSAGE_SECONDS

    def _update_fps(self, now):
        if self._last_time is not None and now > self._last_time:
            inst = 1.0 / (now - self._last_time)
            self.fps = inst if self.fps == 0 else 0.9 * self.fps + 0.1 * inst
        self._last_time = now

    def _classify(self, slot, hand):
        """-> (fingers, control gesture, sign label, model confidence or None)."""
        fingers = fingers_up(hand.world, slot.fingers)
        if self.model is not None:
            label, confidence = self.model.predict(hand)
            sign = label if confidence >= config.SIGN_MIN_CONFIDENCE else Sign.UNKNOWN.value
            if sign in (Sign.THUMBS_UP.value, Sign.THUMBS_DOWN.value) and not fingers[0]:
                fingers = (True,) + fingers[1:]   # keep the finger display consistent
            return fingers, gesture_for_sign(sign), sign, confidence
        sign = recognize_sign(hand.world, hand.pixels, fingers)
        if sign in (Sign.THUMBS_UP, Sign.THUMBS_DOWN) and not fingers[0]:
            fingers = (True,) + fingers[1:]   # the on-screen check saw the thumb out
        return fingers, classify_gesture(fingers), sign.value, None

    def _process_hand(self, slot, hand, now):
        """Update one hand's gesture, sign and pen. Returns a HandView, or None if absent."""
        fingers = raw = raw_sign = confidence = None
        if hand is not None:
            fingers, raw, raw_sign, confidence = self._classify(slot, hand)
        slot.fingers = fingers

        gesture = slot.debouncer.update(raw)
        sign = slot.sign_debouncer.update(raw_sign)
        # A hand that is visible but has no settled gesture yet is IDLE, not NO HAND.
        control = gesture if gesture is not None or hand is None else Gesture.OTHER
        if self.record_mode and hand is not None:
            control = Gesture.OTHER   # no drawing while recording signs
        update = slot.fsm.update(control, now)
        if update.changed:
            self.canvas.pen_up(slot.id)
            slot.smoother.reset()
            self.toolbar.reset_hover(slot.id)

        cursor = None
        if update.mode is Mode.DRAW:
            cursor = slot.smoother.update(pointing_tip(hand.pixels))
            if self.toolbar.contains(cursor):
                self.canvas.pen_up(slot.id)  # never paint under the toolbar...
                self.toolbar.hover(cursor, now, key=slot.id)  # ...point at a color to pick it
            else:
                self.toolbar.reset_hover(slot.id)
                size = config.ERASER_SIZE if self.toolbar.is_eraser else self.brush_size
                self.canvas.draw_to(cursor, self.toolbar.color, size, pen=slot.id)
        elif update.mode is Mode.SELECT:
            cursor = slot.smoother.update(midpoint(hand.pixels[8], hand.pixels[12]))
            self.toolbar.hover(cursor, now, key=slot.id)

        if update.clear_now:
            self.canvas.clear()
            print("Canvas cleared")   # the clear bar already says so on screen

        if hand is None:
            return None
        self.logger.log(now, slot.id, hand, sign, raw, update.mode)
        return HandView(slot.id, hand, fingers, gesture, sign, update, cursor, confidence)

    def step(self, frame, hands, now: float):
        """Process one frame (`hands`: list of HandResult, may be empty); return the image."""
        if self._train_pending:
            self._train_pending = False
            self.train_model(now)
        self._update_fps(now)
        pairs = self.hands.assign(hands)
        views = [hv for slot, hand in pairs
                 if (hv := self._process_hand(slot, hand, now)) is not None]

        record = None
        if self.session is not None:
            s = self.session
            if s.update(now, [(slot.id, h) for slot, h in pairs if h is not None]):
                self.session = None
                self.notify("All signs recorded - training (the window pauses a few seconds)...", now)
                self._train_pending = True
            else:
                record = RecordView(
                    labels=s.labels, current=s.index,
                    counts=dict(self.recorder.counts),
                    takes={k: len(v) for k, v in self.recorder.takes.items()},
                    phase=s.phase, remaining=s.remaining(now),
                    take=s.take + 1, takes_total=s.takes,
                    missed_hand=s.missed_hand, hands_visible=bool(views))
        view = View(
            hands=views,
            brush_color=self.toolbar.color, brush_label=self.toolbar.label,
            brush_size=config.ERASER_SIZE if self.toolbar.is_eraser else self.brush_size,
            fps=self.fps, show_debug=self.show_debug, logging=self.logger.active,
            message=self._message if now < self._message_until else "",
            sign_source=(f"trained model ({len(self.model.labels)} signs)" if self.model
                         else "rules - press r to train on your hand"),
            record=record,
        )
        return render(frame, self.canvas, self.toolbar, view)

    def train_model(self, now: float):
        try:
            report = train()
        except (FileNotFoundError, ValueError) as exc:
            self.notify(str(exc), now)
            return
        except Exception as exc:   # never let a training problem close the camera window
            import traceback
            traceback.print_exc()
            self.notify(f"Training failed: {exc}", now)
            return
        model = SignModel.load_if_exists()
        if model is None:
            self.notify("Training finished but the model could not be loaded (see terminal)", now)
            return
        self.model = model
        acc = report["accuracy"]
        text = f"Model trained on {report['samples']} samples"
        text += f", {acc:.0%} on unseen takes" if acc is not None else " (record 2+ takes per sign to measure accuracy)"
        self.notify(text, now)
        for warning in report["warnings"]:
            print(f"Warning: {warning}")

    def handle_key(self, key: int, now: float) -> bool:
        """Apply a keyboard shortcut. Returns False to quit."""
        if key in (ord("q"), 27):
            return False
        if key == ord("r"):
            if self.session is None:
                self.session = GuidedSession(self.recorder)
                self.session.start(now)
                self.notify("Guided training: show each sign when asked (n = skip sign)", now)
            else:
                self.recorder.stop_take()
                self.session = None
                self.notify("Training stopped. Press t to train on what was recorded.", now)
        elif key == ord("n") and self.session is not None:
            self.session.skip(now)
        elif key == ord("t"):
            self.train_model(now)
        elif key == ord("s"):
            self.notify(f"Saved {self.canvas.save(config.DRAWINGS_DIR).name}", now)
        elif key == ord("c"):
            self.canvas.clear()
            self.notify("Canvas cleared", now)
        elif key == ord("["):
            self.brush_size = max(config.BRUSH_MIN, self.brush_size - 2)
            self.notify(f"Brush size {self.brush_size}", now)
        elif key == ord("]"):
            self.brush_size = min(config.BRUSH_MAX, self.brush_size + 2)
            self.notify(f"Brush size {self.brush_size}", now)
        elif key == ord("d"):
            self.show_debug = not self.show_debug
            self.notify(f"Debug view {'on' if self.show_debug else 'off'}", now)
        elif key == ord("l"):
            if self.logger.active:
                self.logger.stop()
                self.notify(f"Logging stopped: {self.logger.path.name}", now)
            else:
                self.notify(f"Logging to {self.logger.start().name}", now)
        return True

    def close(self):
        if self.session is not None:
            self.recorder.stop_take()
        self.logger.stop()


def terminal_keys() -> list:
    """Keys typed in the terminal that started the app (Windows only)."""
    keys = []
    while msvcrt is not None and msvcrt.kbhit():
        ch = msvcrt.getwch()
        if ch in ("\x00", "\xe0"):   # arrow / function key: ignore its second code
            msvcrt.getwch()
            continue
        keys.append(ord(ch))
    return keys


def bring_to_front(title: str):
    """Give the OpenCV window keyboard focus, so key presses reach it (Windows only)."""
    if sys.platform != "win32":
        return
    import ctypes
    user32 = ctypes.windll.user32
    hwnd = user32.FindWindowW(None, title)
    if hwnd:
        user32.ShowWindow(hwnd, 9)        # SW_RESTORE
        user32.SetForegroundWindow(hwnd)


def main() -> int:
    model = config.SIGN_MODEL_PATH
    print(f"Sign model: {'found ' + str(model) if model.exists() else 'none yet - press r in the window to train on your hand'}")
    try:
        camera = Camera()
        tracker = HandTracker()
    except (RuntimeError, FileNotFoundError) as exc:
        print(f"Error: {exc}")
        return 1

    with camera, tracker:
        frame = None
        for _ in range(30):  # some webcams return empty frames while warming up
            frame = camera.read()
            if frame is not None:
                break
        if frame is None:
            print("Error: camera returned no frames")
            return 1

        h, w = frame.shape[:2]
        print(f"Camera {w}x{h}. Press q in the window to quit.")
        app = AirCanvas(w, h)
        cv2.namedWindow(config.WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(config.WINDOW_NAME, w, h)
        failures = 0
        focused = False
        print("Keys work when the Air Canvas window is focused, or typed here in this terminal.")
        try:
            while True:
                frame = camera.read()
                if frame is None:
                    failures += 1
                    if failures > 30:
                        print("Error: lost the camera")
                        break
                    time.sleep(0.01)
                    continue
                failures = 0
                now = time.monotonic()
                cv2.imshow(config.WINDOW_NAME, app.step(frame, tracker.detect(frame), now))

                keys = [k for k in [cv2.waitKey(1) & 0xFF] if k != 0xFF] + terminal_keys()
                if not focused:
                    bring_to_front(config.WINDOW_NAME)
                    focused = True
                if not all(app.handle_key(k, time.monotonic()) for k in keys):
                    break
                if cv2.getWindowProperty(config.WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break  # window closed with the X button
        finally:
            app.close()
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
