"""MediaPipe HandLandmarker wrapper (Tasks API; mediapipe 1.x has no mp.solutions)."""
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

import config

# Pairs of landmark ids that form the hand skeleton.
HAND_CONNECTIONS = [(c.start, c.end) for c in vision.HandLandmarksConnections.HAND_CONNECTIONS]


@dataclass
class HandResult:
    pixels: np.ndarray      # (21, 2) int: x, y in image pixels
    normalized: np.ndarray  # (21, 3) float: x, y in 0..1, z = depth relative to wrist
    world: np.ndarray       # (21, 3) float: metres, real 3D hand shape
    handedness: str         # "Left" or "Right", as MediaPipe reports it
    score: float            # handedness confidence 0..1


class HandTracker:
    def __init__(self, model_path=config.MODEL_PATH, num_hands=config.NUM_HANDS,
                 swap_handedness=config.SWAP_HANDEDNESS):
        self.swap_handedness = swap_handedness
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Hand model not found at {model_path}. See README for the download step.")
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
            min_hand_presence_confidence=config.MIN_PRESENCE_CONFIDENCE,
            min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
        )
        self._detector = vision.HandLandmarker.create_from_options(options)
        self._start = time.monotonic()
        self._last_ts = -1

    def detect(self, frame_bgr) -> list:
        """Return a list of HandResult (empty when no hand is visible)."""
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        # VIDEO mode requires strictly increasing millisecond timestamps.
        ts = max(int((time.monotonic() - self._start) * 1000), self._last_ts + 1)
        self._last_ts = ts
        result = self._detector.detect_for_video(image, ts)

        hands = []
        for lms, world, side in zip(result.hand_landmarks,
                                    result.hand_world_landmarks,
                                    result.handedness):
            norm = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32)
            pixels = np.column_stack((norm[:, 0] * w, norm[:, 1] * h)).round().astype(int)
            hands.append(HandResult(
                pixels=pixels,
                normalized=norm,
                world=np.array([[p.x, p.y, p.z] for p in world], dtype=np.float32),
                handedness=self._label(side[0].category_name),
                score=float(side[0].score),
            ))
        return hands

    def _label(self, name: str) -> str:
        if self.swap_handedness:
            return {"Left": "Right", "Right": "Left"}.get(name, name)
        return name

    def close(self):
        self._detector.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
