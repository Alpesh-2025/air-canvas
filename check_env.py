"""Environment check: library versions, model file, webcam, hand detection.

Uses the app's own Camera and HandTracker (same settings, mirroring and
Left/Right labels as app.py).

Run:  .venv\\Scripts\\python.exe check_env.py
Hold a hand in front of the camera to see it detected.
"""
import os
import sys
import time

os.environ.setdefault("GLOG_minloglevel", "2")

import cv2
import numpy as np

import config


def main() -> int:
    print(f"python    {sys.version.split()[0]}")
    print(f"opencv    {cv2.__version__}")
    print(f"numpy     {np.__version__}")
    try:
        import joblib
        import sklearn
        print(f"sklearn   {sklearn.__version__} (joblib {joblib.__version__})")
    except ImportError:
        print("sklearn   MISSING - sign training will not work (pip install -r requirements.txt)")

    from core.camera import Camera
    from core.hand_tracker import HandTracker
    try:
        camera = Camera()
        tracker = HandTracker()
    except (RuntimeError, FileNotFoundError) as exc:
        print(f"FAIL: {exc}")
        return 1
    print(f"model     {config.MODEL_PATH.name} ({config.MODEL_PATH.stat().st_size // 1024} KB)")

    last_frame, frames, seen = None, 0, set()
    with camera, tracker:
        start = time.monotonic()
        while time.monotonic() - start < 5:
            frame = camera.read()
            if frame is None:
                time.sleep(0.01)
                continue
            last_frame, frames = frame, frames + 1
            for hand in tracker.detect(frame):
                if hand.handedness not in seen:
                    seen.add(hand.handedness)
                    tip = hand.pixels[8]
                    print(f"hand      {hand.handedness}, 21 landmarks, index tip at ({tip[0]}, {tip[1]})")

    if last_frame is None:
        print("FAIL: camera opened but returned no frames")
        return 1
    h, w = last_frame.shape[:2]
    print(f"webcam    OK ({frames} frames in 5 s, {w}x{h})")
    if not seen:
        print("hand      none seen in 5 s (fine if no hand was in view)")
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
