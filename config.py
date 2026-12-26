"""Every tunable setting in one place. Colors are BGR (OpenCV order)."""
from pathlib import Path

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "hand_landmarker.task"
DRAWINGS_DIR = ROOT / "drawings"
DATA_DIR = ROOT / "data"

# --- Camera -----------------------------------------------------------------
CAMERA_INDEX = 0
FRAME_WIDTH = 1280          # requested; the camera may give a smaller size
FRAME_HEIGHT = 720
MIRROR = True               # flip so moving right draws right
WINDOW_NAME = "Air Canvas"

# --- Hand detection ---------------------------------------------------------
NUM_HANDS = 2
MIN_DETECTION_CONFIDENCE = 0.5
MIN_PRESENCE_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5
HAND_COLORS = [(230, 230, 230), (255, 200, 80)]   # skeleton color per hand
# MediaPipe's Left/Right labels assume an un-mirrored camera image, and we mirror
# it (MIRROR = True), so the labels are swapped back. Set False if they look reversed.
SWAP_HANDEDNESS = MIRROR

# --- Finger rules -----------------------------------------------------------
# Angle at the middle (PIP) joint between knuckle and fingertip, measured on
# MediaPipe's 3D world landmarks, so hand tilt and rotation do not change it.
# Two thresholds give hysteresis: a finger must straighten past UP to count as
# raised, and bend past DOWN to count as lowered again.
FINGER_UP_ANGLE = 150.0
FINGER_DOWN_ANGLE = 120.0
# Thumb is "out" when its tip is farther from the pinky knuckle than its IP
# joint is (by this factor) and spread away from the index knuckle.
# The *_DOWN values apply once the thumb is out (hysteresis, stops flicker).
THUMB_REACH_RATIO = 1.1
THUMB_REACH_RATIO_DOWN = 1.0
THUMB_SPREAD = 0.35         # in palm lengths (wrist to middle knuckle)
THUMB_SPREAD_DOWN = 0.28

# --- Named signs ------------------------------------------------------------
SIGN_DEBOUNCE_FRAMES = 3    # a sign must hold this many frames before it is shown
TOUCH_RATIO = 0.3           # thumb tip to index tip below this (palm lengths) = touching
PINCH_MIN_INDEX_ANGLE = 90.0  # pinch needs the index partly open, not curled into a fist
# Thumbs up/down is judged on screen: with the four fingers curled, the thumb
# must point vertically (|dy| > |dx| * SLOPE, 1.0 = within 45 degrees) and its
# tip must clear every other finger point by CLEARANCE palm lengths.
THUMB_VERTICAL_SLOPE = 1.0
THUMB_CLEARANCE = 0.15

# --- Trained sign model (learns signs from your own recorded hand) ----------
# Signs you can record. Edit freely: add your own names, remove ones you don't use.
SIGN_LABELS = [
    "Fist", "Thumbs up", "Thumbs down", "Pointing", "Peace", "Three", "Four",
    "Open palm", "Rock", "I love you", "Call me", "L shape", "OK", "Pinch",
]
# Which signs control drawing. Any sign not listed lifts the pen.
SIGN_TO_GESTURE = {
    "Pointing": "POINT", "L shape": "POINT",   # draw
    "Peace": "TWO",                            # toolbar cursor
    "Fist": "FIST",                            # pause
    "Four": "OPEN", "Open palm": "OPEN",       # hold to clear
}
SAMPLES_PATH = DATA_DIR / "signs" / "samples.csv"
SIGN_MODEL_PATH = ROOT / "models" / "sign_model.joblib"
RECORD_SECONDS = 4.0           # one recording take
READY_SECONDS = 3.0            # countdown before each take in guided training
TAKES_PER_SIGN = 2             # guided training records each sign this many times
RECORD_INTERVAL_SECONDS = 0.05 # at most 20 samples per second per hand
SIGN_MIN_CONFIDENCE = 0.55     # below this the model's answer is shown as "Unknown"
SIGN_MIRROR_LEFT = True        # mirror left hands so one recording works for both hands

# --- Gesture timing ---------------------------------------------------------
DEBOUNCE_FRAMES = 4         # a gesture must hold this many frames to count
CLEAR_HOLD_SECONDS = 1.0    # open palm held this long clears the canvas
TOOLBAR_HOVER_SECONDS = 0.7 # two-finger hover on a button this long selects it

# --- Drawing ----------------------------------------------------------------
SMOOTHING_ALPHA = 0.5       # 1.0 = raw, lower = smoother but laggier
BRUSH_SIZE = 8
BRUSH_MIN = 2
BRUSH_MAX = 40
ERASER_SIZE = 50

# --- Toolbar ----------------------------------------------------------------
TOOLBAR_HEIGHT = 80
TOOLBAR_ITEMS = [           # (label, BGR color); None marks the eraser
    ("Red", (0, 0, 255)),
    ("Orange", (0, 140, 255)),
    ("Yellow", (0, 255, 255)),
    ("Green", (0, 200, 0)),
    ("Blue", (255, 100, 0)),
    ("Purple", (200, 0, 200)),
    ("White", (255, 255, 255)),
    ("Eraser", None),
]

# --- Fingertip markers: landmark id -> (name, BGR dot color) ----------------
FINGERTIPS = {
    4: ("Thumb", (0, 0, 255)),
    8: ("Index", (0, 255, 0)),
    12: ("Middle", (255, 0, 0)),
    16: ("Ring", (0, 255, 255)),
    20: ("Pinky", (255, 0, 255)),
}

# --- CSV logging ------------------------------------------------------------
LOG_INTERVAL_SECONDS = 0.1  # at most 10 rows per second
