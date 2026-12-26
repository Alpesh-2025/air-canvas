# Project Report: Air Canvas

### Real-Time Hand Tracking, Hand-Sign Recognition and Air Drawing with Computer Vision

---

## Table of Contents

1. [Abstract](#1-abstract)
2. [Introduction and Objectives](#2-introduction-and-objectives)
3. [Technology Stack](#3-technology-stack)
4. [Background: The MediaPipe Hand Model](#4-background-the-mediapipe-hand-model)
5. [System Architecture](#5-system-architecture)
6. [Project Structure](#6-project-structure)
7. [File-wise Explanation of the Code](#7-file-wise-explanation-of-the-code)
   - 7.1 [config.py](#71-configpy--central-configuration)
   - 7.2 [app.py](#72-apppy--main-application)
   - 7.3 [check_env.py](#73-check_envpy--environment-check)
   - 7.4 [train_signs.py](#74-train_signspy--command-line-training)
   - 7.5 [core/camera.py](#75-corecamerapy--webcam-wrapper)
   - 7.6 [core/hand_tracker.py](#76-corehand_trackerpy--mediapipe-wrapper)
   - 7.7 [core/geometry.py](#77-coregeometrypy--landmark-ids-and-math-helpers)
   - 7.8 [core/gestures.py](#78-coregesturespy--finger-detection-gestures-and-debouncing)
   - 7.9 [core/signs.py](#79-coresignspy--named-hand-sign-recognition)
   - 7.10 [core/sign_model.py](#710-coresign_modelpy--machine-learning-sign-classifier)
   - 7.11 [core/hand_slots.py](#711-corehand_slotspy--tracking-two-hands-across-frames)
   - 7.12 [core/smoothing.py](#712-coresmoothingpy--cursor-smoothing)
   - 7.13 [core/state_machine.py](#713-corestate_machinepy--mode-control)
   - 7.14 [drawing/canvas.py](#714-drawingcanvaspy--drawing-layer)
   - 7.15 [drawing/toolbar.py](#715-drawingtoolbarpy--colour-toolbar)
   - 7.16 [drawing/renderer.py](#716-drawingrendererpy--frame-composition)
   - 7.17 [ui/hud.py](#717-uihudpy--on-screen-display)
   - 7.18 [storage/logger.py](#718-storageloggerpy--csv-landmark-logging)
   - 7.19 [storage/sample_recorder.py](#719-storagesample_recorderpy--training-data-recorder)
   - 7.20 [storage/guided_session.py](#720-storageguided_sessionpy--guided-training-flow)
   - 7.21 [Support files](#721-support-files)
8. [Key Algorithms in Detail](#8-key-algorithms-in-detail)
9. [Testing](#9-testing)
10. [How to Install and Use](#10-how-to-install-and-use)
11. [Observations and Known Issues](#11-observations-and-known-issues)
12. [Limitations and Future Scope](#12-limitations-and-future-scope)
13. [Conclusion](#13-conclusion)
14. [Appendix: Configuration Parameters](#14-appendix-configuration-parameters)

---

## 1. Abstract

**Air Canvas** is a desktop computer-vision application that lets a user draw on the
screen by moving a finger in the air in front of a normal webcam. It detects up to
**two hands** at once, finds **21 landmarks** (joints) on each hand, works out which
fingers are raised, and turns that into commands: draw, select a colour, pause, or
clear the canvas. It also recognises **14 named hand signs** (thumbs up, peace, OK,
rock, "I love you" and others) and shows the name above each hand.

Two recognition methods are built in:

1. **Rule-based recognition** that needs no training data. It measures joint angles
   on MediaPipe's 3D hand landmarks.
2. **Machine-learning recognition** (Random Forest, scikit-learn) that the user trains
   on their own hand in about five minutes through a guided recording session inside
   the app.

The project is written in Python with OpenCV, MediaPipe and NumPy. It is split into
small modules (camera, tracking, gestures, signs, drawing, UI, storage) and is covered
by **111 automated tests, all passing**. The tests use synthetic hands, so they need
no webcam.

---

## 2. Introduction and Objectives

### 2.1 Problem statement

Most drawing and pointing input needs a mouse, a touch screen or a stylus. Hand-gesture
interfaces remove that need: the camera becomes the input device. The hard parts are:

- finding the hand and its joints reliably in every frame;
- deciding whether each finger is up or down when the hand is tilted, rotated, or at
  different distances from the camera;
- stopping the output from flickering when a finger is half bent or the detector is noisy;
- keeping two hands apart so each one draws its own line.

### 2.2 Objectives

| # | Objective | Achieved by |
|---|---|---|
| 1 | Track up to two hands in real time from a webcam | MediaPipe Hand Landmarker, `core/hand_tracker.py` |
| 2 | Show the 21 landmarks and the live pixel coordinates of each fingertip | `ui/hud.py` |
| 3 | Decide which fingers are raised, independent of hand rotation | Joint angles on 3D world landmarks, `core/gestures.py` |
| 4 | Recognise named hand signs | Rule table in `core/signs.py`, optional ML model in `core/sign_model.py` |
| 5 | Draw in the air, pick colours, erase, clear | `core/state_machine.py`, `drawing/` |
| 6 | Let each hand draw on its own at the same time | `core/hand_slots.py`, one pen per hand in `drawing/canvas.py` |
| 7 | Let the user train the recogniser on their own hand | `storage/guided_session.py`, `storage/sample_recorder.py`, `core/sign_model.py` |
| 8 | Make the system testable without a camera | Synthetic hand generator, `tests/hand_factory.py` |

---

## 3. Technology Stack

| Component | Version | Role in the project |
|---|---|---|
| Python | 3.10.9 | Programming language |
| MediaPipe | 1.5.0 | Pre-trained hand detection and 21-landmark model (Tasks API) |
| OpenCV (`opencv-contrib-python`) | 5.1.0.95 | Webcam capture, image drawing, window display, PNG saving |
| NumPy | 2.2.6 | Vector maths on landmark arrays |
| scikit-learn | 1.7.2 | Random Forest classifier and cross-validation by recording take |
| joblib | 1.6.0 | Saving and loading the trained model |
| pytest | 9.2.0 | Automated testing |
| Model file | `models/hand_landmarker.task` (about 7.5 MB, float16) | Google's pre-trained hand landmark network |

Note from `requirements.txt`: only `opencv-contrib-python` must be installed, never
`opencv-python` as well, because MediaPipe depends on the contrib build and having both
breaks the `cv2` module.

---

## 4. Background: The MediaPipe Hand Model

MediaPipe Hand Landmarker is a pre-trained neural network pipeline from Google. For
each video frame it:

1. **detects** a palm and draws a box around each hand;
2. **predicts 21 landmarks** inside each box;
3. reports whether each hand is **Left** or **Right** (handedness) with a confidence.

For every landmark it returns two kinds of coordinates, and this project uses both:

| Output | Units | Used for |
|---|---|---|
| `hand_landmarks` (normalised) | x, y in 0 to 1 of the image; z = depth relative to the wrist | Converted to **pixels** for drawing on screen and for the drawing cursor |
| `hand_world_landmarks` (world) | **metres**, real 3D shape, origin near the hand centre | **Finger angles** and distances, which do not change with distance to the camera |

### Landmark numbering

```
                 8   12  16  20        tips
                 |   |   |   |
                 7   11  15  19        DIP joints
         4       |   |   |   |
         |       6   10  14  18        PIP joints
         3       |   |   |   |
          \      5---9---13--17        MCP knuckles
           2      \         /
            \      \       /
             1------- 0 ---            0 = wrist
           (thumb)

Thumb : 1 CMC, 2 MCP, 3 IP, 4 TIP
Index : 5 MCP, 6 PIP, 7 DIP, 8 TIP
Middle: 9 .. 12    Ring: 13 .. 16    Pinky: 17 .. 20
```

Because the model is pre-trained, the app needs **no image dataset** to work. The
optional ML part of this project trains only on landmark numbers, not on images.

---

## 5. System Architecture

### 5.1 Processing pipeline (one frame)

```
 ┌──────────┐   ┌─────────┐   ┌──────────────────────┐   ┌────────────┐
 │  Webcam  │──▶│ Mirror  │──▶│ MediaPipe Hand       │──▶│ HandSlots  │
 │ (Camera) │   │ (flip)  │   │ Landmarker           │   │ match each │
 └──────────┘   └─────────┘   │ ≤2 hands × 21 points │   │ hand to its│
                              │ pixels + 3D world    │   │ own slot   │
                              └──────────────────────┘   └─────┬──────┘
                                                               │ per hand
                     ┌─────────────────────────────────────────▼─────────┐
                     │ Classification                                    │
                     │   trained model?  yes → SignModel.predict()       │
                     │                         → SIGN_TO_GESTURE         │
                     │                   no  → fingers_up()              │
                     │                         → recognize_sign()        │
                     │                         → classify_gesture()      │
                     └─────────────────────────┬─────────────────────────┘
                                               ▼
                     ┌───────────────────────────────────────────────────┐
                     │ GestureDebouncer  (must hold N frames)            │
                     │ StateMachine      DRAW / SELECT / PAUSED /        │
                     │                   CLEAR / IDLE / NO HAND          │
                     │ PointSmoother     remove cursor jitter            │
                     └─────────────────────────┬─────────────────────────┘
                                               ▼
       ┌──────────────┐   ┌──────────────┐   ┌──────────────┐   ┌──────────┐
       │ Canvas       │   │ Toolbar      │   │ HUD overlay  │──▶│  Window  │
       │ one pen/hand │   │ hover select │   │ labels, FPS  │   │ (imshow) │
       └──────────────┘   └──────────────┘   └──────────────┘   └──────────┘
```

### 5.2 Design principles

- **Separation of concerns.** Each folder has one job: `core/` understands hands,
  `drawing/` paints, `ui/` displays, `storage/` writes files.
- **Testable core.** `AirCanvas.step(frame, hands, now)` in `app.py` takes the frame,
  the detected hands and the time as arguments. It never touches the camera or the
  window itself, so tests can feed it fake hands and fake times.
- **All tuning in one file.** Every threshold and setting is in `config.py`.
- **Stability first.** Hysteresis (two thresholds), debouncing (N stable frames) and
  exponential smoothing are used at three levels to stop flicker and shaky lines.

---

## 6. Project Structure

```
computer vision/
├── app.py                      Main program: camera loop + AirCanvas per-frame logic   (330 lines)
├── config.py                   All settings and thresholds                             (108 lines)
├── check_env.py                Checks libraries, model file, webcam, hand detection     (69 lines)
├── train_signs.py              Trains the sign model from recordings, prints a report   (31 lines)
├── requirements.txt            Pinned library versions
├── pytest.ini                  Test configuration
├── README.md                   User documentation
├── PROJECT_REPORT.md           This report
├── .gitignore                  Ignores .venv, caches, drawings/, data/, the trained model
├── models/
│   └── hand_landmarker.task    Pre-trained MediaPipe hand model (7.5 MB, downloaded)
├── core/                       Hand understanding
│   ├── camera.py               Webcam wrapper                                           (35)
│   ├── hand_tracker.py         MediaPipe wrapper → HandResult objects                   (84)
│   ├── geometry.py             Landmark ids, distance, angle, palm size                 (31)
│   ├── gestures.py             Finger up/down, control gestures, debouncer             (112)
│   ├── signs.py                Named sign rules (thumbs up, OK, rock ...)               (91)
│   ├── sign_model.py           ML features, training, prediction                       (131)
│   ├── hand_slots.py           Keeps each hand's state on the same hand                 (55)
│   ├── smoothing.py            Exponential cursor smoothing                             (22)
│   └── state_machine.py        Gesture → mode (DRAW, SELECT, ...)                       (58)
├── drawing/                    Painting
│   ├── canvas.py               Persistent stroke layer, one pen per hand                (52)
│   ├── toolbar.py              Colour / eraser buttons                                  (94)
│   └── renderer.py             Combines frame + canvas + toolbar + HUD                  (85)
├── ui/
│   └── hud.py                  Skeleton, dots, labels, status panel, debug overlay     (219)
├── storage/                    Files
│   ├── logger.py               CSV log of all landmarks                                 (58)
│   ├── sample_recorder.py      Labelled samples for training                            (76)
│   └── guided_session.py       Step-by-step training flow                               (82)
└── tests/                      111 automated tests (no webcam needed)
    ├── conftest.py             Redirects all file paths to a temp folder
    ├── hand_factory.py         Builds synthetic 3D hands
    ├── test_gestures.py        Finger detection, rotation, hysteresis, debouncer
    ├── test_signs.py           Sign rules, thumbs up/down, OK/pinch, hand slots
    ├── test_sign_model.py      Recording, training, guided session, model speed
    ├── test_state_and_drawing.py  State machine, toolbar, smoother, canvas
    └── test_app_smoke.py       Whole pipeline end to end
```

Total: about 2,900 lines of project code, tests and README, plus this report
(excluding the virtual environment).

---

## 7. File-wise Explanation of the Code

### 7.1 `config.py` — Central configuration

**Purpose:** holds every tunable value so the rest of the code contains no "magic
numbers". Colours are in **BGR** order because that is what OpenCV uses.

Main groups of settings:

```python
# Camera
CAMERA_INDEX = 0
FRAME_WIDTH, FRAME_HEIGHT = 1280, 720
MIRROR = True                 # flip so moving right draws right

# Hand detection
NUM_HANDS = 2
SWAP_HANDEDNESS = MIRROR      # MediaPipe's Left/Right assume an un-mirrored image

# Finger rules (degrees at the PIP joint, with hysteresis)
FINGER_UP_ANGLE = 150.0
FINGER_DOWN_ANGLE = 120.0

# Timing
DEBOUNCE_FRAMES = 4           # a gesture must hold 4 frames
CLEAR_HOLD_SECONDS = 1.0      # open palm held 1 s clears
TOOLBAR_HOVER_SECONDS = 0.7   # hover a button 0.7 s to pick it

# Which trained signs control drawing
SIGN_TO_GESTURE = {
    "Pointing": "POINT", "L shape": "POINT",   # draw
    "Peace": "TWO",                            # toolbar cursor
    "Fist": "FIST",                            # pause
    "Four": "OPEN", "Open palm": "OPEN",       # hold to clear
}
```

**Explanation:**

- `SWAP_HANDEDNESS = MIRROR`: the image is mirrored for a natural "mirror" feel, but
  MediaPipe labels hands as if the image were not mirrored. So when mirroring is on, the
  Left/Right labels are swapped back.
- Two angle thresholds (150° and 120°) create **hysteresis**: a finger must straighten
  past 150° to count as up, and bend below 120° to count as down again. Values in
  between keep the previous state, so a half-bent finger does not flicker.
- `SIGN_TO_GESTURE` connects the ML model's sign names to drawing commands. Any sign not
  listed (for example "Thumbs up") lifts the pen.
- The full list of parameters is in the [Appendix](#14-appendix-configuration-parameters).

---

### 7.2 `app.py` — Main application

**Purpose:** the entry point. It contains the camera loop (`main()`) and the class
`AirCanvas`, which holds all per-frame logic.

#### a) `pointing_tip()` — which fingertip draws

```python
def pointing_tip(pixels):
    wrist = pixels[0]
    return max((pixels[8], pixels[12]), key=lambda p: np.hypot(*(p - wrist)))
```

MediaPipe sometimes labels a lone raised index finger as the middle finger. Instead of
always using landmark 8, the app picks whichever tip (8 = index, 12 = middle) is
**farther from the wrist**, which is the finger that is actually raised.

#### b) `AirCanvas.__init__` — application state

Creates the `Canvas`, `Toolbar`, `HandSlots` (two hand slots), `LandmarkLogger`,
`SampleRecorder`, and loads the trained sign model if one exists
(`SignModel.load_if_exists()`). It also stores brush size, debug flag, FPS and the
on-screen message.

#### c) `_update_fps()` — smoothed frame rate

```python
inst = 1.0 / (now - self._last_time)
self.fps = inst if self.fps == 0 else 0.9 * self.fps + 0.1 * inst
```

An exponential moving average, so the FPS number on screen does not jump around.

#### d) `_classify()` — choose rules or trained model

```python
fingers = fingers_up(hand.world, slot.fingers)
if self.model is not None:
    label, confidence = self.model.predict(hand)
    sign = label if confidence >= config.SIGN_MIN_CONFIDENCE else Sign.UNKNOWN.value
    if sign in (Sign.THUMBS_UP.value, Sign.THUMBS_DOWN.value) and not fingers[0]:
        fingers = (True,) + fingers[1:]
    return fingers, gesture_for_sign(sign), sign, confidence
sign = recognize_sign(hand.world, hand.pixels, fingers)
if sign in (Sign.THUMBS_UP, Sign.THUMBS_DOWN) and not fingers[0]:
    fingers = (True,) + fingers[1:]
return fingers, classify_gesture(fingers), sign.value, None
```

- Finger states are always computed (they are shown on screen). The previous frame's
  states (`slot.fingers`) are passed in for hysteresis.
- **With a trained model:** the model predicts a sign and a confidence. Below 55 %
  confidence the sign is shown as "Unknown". The sign is then mapped to a control
  gesture through `SIGN_TO_GESTURE`.
- **Without a model:** the rule-based `recognize_sign()` is used.
- In both cases, if the sign is thumbs up or down but the 3D rule missed the thumb, the
  thumb is marked as up so the finger display agrees with the sign.

#### e) `_process_hand()` — the heart of the per-hand logic

Steps for each hand slot, every frame:

1. **Classify** the hand (or use `None` if the slot has no hand).
2. **Debounce** both the control gesture and the sign
   (`slot.debouncer`, `slot.sign_debouncer`).
3. A hand that is visible but has no settled gesture yet becomes `Gesture.OTHER`
   (IDLE), not "NO HAND". While guided training is running, control is forced to OTHER
   so nothing is drawn.
4. **Update the state machine.** If the mode changed, lift the pen, reset the
   smoother and reset this hand's toolbar hover, so lines never jump between modes.
5. **Act on the mode:**

```python
if update.mode is Mode.DRAW:
    cursor = slot.smoother.update(pointing_tip(hand.pixels))
    if self.toolbar.contains(cursor):
        self.canvas.pen_up(slot.id)                   # never paint under the toolbar...
        self.toolbar.hover(cursor, now, key=slot.id)  # ...point at a colour to pick it
    else:
        self.toolbar.reset_hover(slot.id)
        size = config.ERASER_SIZE if self.toolbar.is_eraser else self.brush_size
        self.canvas.draw_to(cursor, self.toolbar.color, size, pen=slot.id)
elif update.mode is Mode.SELECT:
    cursor = slot.smoother.update(midpoint(hand.pixels[8], hand.pixels[12]))
    self.toolbar.hover(cursor, now, key=slot.id)
```

   In DRAW mode the smoothed fingertip draws with the current colour (or erases). When
   the pointing finger moves onto the toolbar the pen lifts, and holding it on a button
   for 0.7 s selects that colour or the eraser. In SELECT mode the cursor sits between
   the index and middle tips and can hover over the toolbar without drawing anywhere.
6. If the clear-hold finished this frame, clear the canvas.
7. Log the hand (if CSV logging is on) and return a `HandView` for drawing the overlay.

Each hand uses `pen=slot.id`, so two hands draw two separate strokes.

#### f) `step()` — one complete frame

```python
pairs = self.hands.assign(hands)
views = [hv for slot, hand in pairs
         if (hv := self._process_hand(slot, hand, now)) is not None]
```

Assigns detected hands to slots, processes each, advances the guided training session
if active, builds a `View` object with everything the screen needs, and calls
`render()` to produce the final image.

When the guided session finishes, `step()` shows *"training (the window pauses a few
seconds)"* and sets `_train_pending`. Training then runs at the start of the **next**
frame, so the message is on screen before the window pauses.

#### g) `train_model()`

Calls `train()` from `core/sign_model.py`, reloads the new model, and shows a message
such as *"Model trained on 1400 samples, 96% on unseen takes"*.

- Expected problems (no recordings, fewer than two signs) are shown as messages.
- **Any other error** (for example a damaged CSV) is caught as well: the traceback is
  printed to the terminal and the message says *"Training failed"*, so a training
  problem can never close the camera window.
- If the new model file cannot be loaded, the app says so instead of claiming success
  and silently staying on the rules.

#### h) `handle_key()` — keyboard shortcuts

| Key | Action |
|---|---|
| `q` / `Esc` | Quit |
| `r` | Start guided training / stop it |
| `n` | Skip the current sign during training |
| `t` | Train the model from recordings |
| `s` | Save the drawing as PNG |
| `c` | Clear the canvas |
| `[` / `]` | Brush size −2 / +2 (limits 2 to 40) |
| `d` | Toggle the debug overlay |
| `l` | Start / stop CSV landmark logging |

Every key shows a short confirmation on screen (for example *"Brush size 10"*), so the
user can see that the key reached the app.

#### i) `main()` — the camera loop

```python
with camera, tracker:
    for _ in range(30):            # some webcams return empty frames while warming up
        frame = camera.read()
        if frame is not None: break
    ...
    while True:
        frame = camera.read()
        if frame is None:
            failures += 1
            if failures > 30: break   # camera lost
            time.sleep(0.01)          # don't spin the CPU
            continue
        now = time.monotonic()
        cv2.imshow(config.WINDOW_NAME, app.step(frame, tracker.detect(frame), now))
        keys = [k for k in [cv2.waitKey(1) & 0xFF] if k != 0xFF] + terminal_keys()
        if not focused:
            bring_to_front(config.WINDOW_NAME)
            focused = True
        if not all(app.handle_key(k, time.monotonic()) for k in keys): break
        if cv2.getWindowProperty(config.WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1: break
```

- Opens the camera and tracker inside `with` blocks so they are always released.
- Waits up to 30 frames for the webcam to warm up and uses the first real frame to
  learn the actual resolution.
- Tolerates up to 30 empty frames in a row before giving up, sleeping briefly between
  attempts.
- **Keyboard focus:** OpenCV only receives keys while its window is focused, and when
  the app is started from VS Code the editor usually keeps focus. So
  `bring_to_front()` gives the window focus once (Windows API `SetForegroundWindow`),
  and `terminal_keys()` also reads keys typed in the terminal that started the app
  (`msvcrt` on Windows). Arrow and function keys are ignored.
- `time.monotonic()` gives a clock that never goes backwards, used for all timers. Each
  key gets a fresh timestamp.
- Exits on `q`/`Esc` or when the window's X button is clicked. The `finally` block
  closes the log file, ends any recording take, and closes the windows.

---

### 7.3 `check_env.py` — Environment check

**Purpose:** a quick "is everything installed?" script to run before the main app.

1. Prints Python, OpenCV, NumPy, scikit-learn and joblib versions (and warns if
   scikit-learn is missing, because training needs it).
2. Opens the camera and the hand tracker using the app's own `Camera` and `HandTracker`
   classes, so it uses exactly the same settings as `app.py`: two hands, the
   confidence thresholds from `config.py`, mirroring, swapped Left/Right labels and
   strictly increasing timestamps.
3. Reads frames for 5 seconds and prints each hand it sees (Left/Right and the index
   fingertip position).
4. Prints `PASS`, or `FAIL` with a clear reason, including when the camera opens but
   never returns a frame.

```python
with camera, tracker:
    while time.monotonic() - start < 5:
        frame = camera.read()
        if frame is None:
            time.sleep(0.01)
            continue
        last_frame, frames = frame, frames + 1
        for hand in tracker.detect(frame):
            ...
if last_frame is None:
    print("FAIL: camera opened but returned no frames")
```

---

### 7.4 `train_signs.py` — Command-line training

**Purpose:** trains the sign model outside the app and prints a fuller report than the
in-app message.

```python
report = train()
for label in report["labels"]:
    print(f"  {label:<12} {report['counts'][label]:5d} samples, {report['takes'][label]} takes")
print(f"Accuracy on unseen takes: {report['accuracy']:.1%}")
```

It lists every sign with its number of samples and takes, the cross-validated accuracy
(when enough takes exist), any warnings, and where the model was saved.

---

### 7.5 `core/camera.py` — Webcam wrapper

**Purpose:** hides OpenCV capture details behind three methods: open, `read()`,
`release()`.

```python
backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
self._cap = cv2.VideoCapture(index, backend)
...
def read(self):
    ok, frame = self._cap.read()
    if not ok or frame is None:
        return None
    return cv2.flip(frame, 1) if self.mirror else frame
```

- On Windows the **DirectShow** backend is used because it opens much faster than the
  default.
- Raises a clear error if the camera cannot be opened (for example, another app is
  using it).
- `cv2.flip(frame, 1)` mirrors the image horizontally, so moving your hand to the right
  draws to the right, like a mirror.
- `__enter__`/`__exit__` let it be used in a `with` statement so the camera is always
  released.

---

### 7.6 `core/hand_tracker.py` — MediaPipe wrapper

**Purpose:** runs the MediaPipe model on a frame and returns simple Python objects.

#### `HandResult` data class

```python
@dataclass
class HandResult:
    pixels: np.ndarray      # (21, 2) int: x, y in image pixels
    normalized: np.ndarray  # (21, 3) float: x, y in 0..1, z = depth relative to wrist
    world: np.ndarray       # (21, 3) float: metres, real 3D hand shape
    handedness: str         # "Left" or "Right"
    score: float            # handedness confidence 0..1
```

The rest of the program works only with `HandResult`, never with MediaPipe types
directly, so MediaPipe could be swapped out by changing this one file.

#### `HandTracker.detect()`

```python
rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
ts = max(int((time.monotonic() - self._start) * 1000), self._last_ts + 1)
self._last_ts = ts
result = self._detector.detect_for_video(image, ts)
```

- OpenCV gives **BGR** images; MediaPipe needs **RGB**, so the colours are converted.
- **VIDEO running mode** lets MediaPipe track hands between frames instead of
  re-detecting from scratch, which is faster and steadier. It requires strictly
  increasing timestamps, so the code forces each timestamp to be at least 1 ms after
  the last one.
- Normalised coordinates are multiplied by the frame width and height to get pixels.
- `_label()` swaps "Left"/"Right" when the image is mirrored.
- `HAND_CONNECTIONS` (the pairs of landmarks that form the skeleton lines) is read
  from MediaPipe and used by the HUD.
- The file notes that MediaPipe 1.x has no `mp.solutions`; it uses the newer **Tasks
  API** (`mediapipe.tasks.python.vision`).

---

### 7.7 `core/geometry.py` — Landmark ids and math helpers

**Purpose:** names for landmark numbers and three small functions.

```python
WRIST = 0
THUMB = (1, 2, 3, 4)        # CMC, MCP, IP, TIP
INDEX = (5, 6, 7, 8)        # MCP, PIP, DIP, TIP
...
def angle(a, b, c) -> float:
    """Angle at b in degrees between rays b->a and b->c (180 = straight)."""
    ba, bc = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))

def palm_size(points) -> float:
    return distance(points[WRIST], points[MIDDLE[0]])
```

- `distance()` is the straight-line (Euclidean) distance between two points.
- `angle()` uses the dot-product formula `cos θ = (BA · BC) / (|BA| |BC|)`.
  `+ 1e-9` avoids division by zero, and `np.clip` keeps rounding errors from pushing the
  value outside −1..1, where `arccos` would fail.
- `palm_size()` (wrist to middle knuckle) is used as a unit of length, so distances can
  be compared whether the hand is near or far from the camera.
- `midpoint()` returns the integer pixel halfway between two points (the SELECT
  cursor).

---

### 7.8 `core/gestures.py` — Finger detection, gestures and debouncing

**Purpose:** decides which fingers are up, turns that into a control gesture, and
filters out flicker.

#### a) `Gesture` enum

`FIST`, `POINT`, `TWO` (two fingers), `OPEN` (open palm), `OTHER`.

#### b) `finger_angles()`

```python
return [angle(world[mcp], world[pip], world[tip]) for mcp, pip, _dip, tip in FINGERS]
```

For index, middle, ring and pinky, it measures the angle at the middle (PIP) joint
between the knuckle and the fingertip. Straight finger ≈ 180°, curled finger ≈ 60–90°.
These are computed on **3D world landmarks**, so rotating or tilting the hand does not
change the angle.

#### c) `thumb_metrics()` and `thumb_up()`

The thumb bends differently from the other fingers, so it has its own rule using two
measurements:

```python
reach  = distance(tip, pinky_base) / distance(ip, pinky_base)   # tip farther out than IP joint?
spread = distance(tip, index_base) / palm_size                  # tip away from index knuckle?
```

- **reach > 1.1**: the thumb tip is farther from the pinky knuckle than the thumb's IP
  joint, i.e. the thumb sticks out rather than folding across the palm.
- **spread > 0.35 palm lengths**: the thumb tip is away from the index knuckle.
- Once the thumb is out, looser thresholds (1.0 and 0.28) apply. This is hysteresis
  again.

#### d) `fingers_up()`

```python
states = [thumb_up(world, was_up=...)]
for i, (finger, pip_angle) in enumerate(zip(FINGERS, finger_angles(world))):
    reaches = distance(world[WRIST], world[tip]) > distance(world[WRIST], world[pip])
    was_up = bool(previous[i + 1]) if previous is not None else False
    threshold = config.FINGER_DOWN_ANGLE if was_up else config.FINGER_UP_ANGLE
    states.append(reaches and pip_angle > threshold)
return tuple(states)       # (thumb, index, middle, ring, pinky)
```

A finger is up only if **both**:
1. its tip is farther from the wrist than its PIP joint (a curled tip folds back toward
   the wrist), and
2. its PIP angle is above the threshold: 150° if it was down last frame, 120° if it was
   already up.

#### e) `classify_gesture()`

```python
if not (index or middle or ring or pinky):         return Gesture.FIST
if index != middle and not (ring or pinky):        return Gesture.POINT
if index and middle and not (ring or pinky):       return Gesture.TWO
if index and middle and ring and pinky:            return Gesture.OPEN
return Gesture.OTHER
```

The **thumb is ignored** for control gestures because it is the hardest finger to
detect and people hold it in different ways. `index != middle` means exactly one of the
two is up, so a lone middle finger (MediaPipe's mislabelled index) also counts as
pointing.

#### f) `gesture_for_sign()`

Looks up a trained-model sign name in `SIGN_TO_GESTURE` and returns the matching
`Gesture`, or `OTHER` if it is not listed.

#### g) `GestureDebouncer`

```python
def update(self, gesture):
    if gesture is None:                 # hand lost: report at once
        self.stable = self._candidate = None
        self._count = 0
        return None
    if gesture == self._candidate:
        self._count += 1
    else:
        self._candidate = gesture
        self._count = 1
    if self._count >= self.frames:
        self.stable = gesture
    return self.stable
```

A new gesture must be seen in **N frames in a row** (4 for control, 3 for signs) before
it replaces the stable one. A one-frame flicker is ignored. Losing the hand is reported
immediately so the pen lifts at once. The same class is reused for both gestures and
sign names.

---

### 7.9 `core/signs.py` — Named hand-sign recognition

**Purpose:** gives a human-readable name to the hand shape. Unlike control gestures,
signs **do** use the thumb and its direction.

#### a) `Sign` enum

15 signs plus `UNKNOWN`: Fist, Thumbs up, Thumbs down, Thumb out, Pointing, L shape,
Peace, Three, Four, Open palm, Rock, I love you, Call me, OK, Pinch.

#### b) Finger-pattern table

```python
# (thumb, index, middle, ring, pinky) -> sign
PATTERNS = {
    (0, 0, 0, 0, 0): Sign.FIST,
    (0, 1, 0, 0, 0): Sign.POINT,
    (1, 1, 0, 0, 0): Sign.L_SHAPE,
    (0, 1, 1, 0, 0): Sign.PEACE,
    (0, 1, 1, 1, 1): Sign.FOUR,
    (1, 1, 1, 1, 1): Sign.OPEN,
    (0, 1, 0, 0, 1): Sign.ROCK,
    (1, 1, 0, 0, 1): Sign.LOVE,
    (1, 0, 0, 0, 1): Sign.CALL,
    ...
}
```

Most signs are a direct lookup of the five finger states.

#### c) `touch_ratio()`

Distance from thumb tip to index tip, in palm lengths. Below 0.3 the two are
considered **touching**, used for OK and Pinch.

#### d) `thumb_vertical()` — thumbs up / down judged on screen

```python
dx, dy = tip - mcp
if abs(dy) <= abs(dx) * config.THUMB_VERTICAL_SLOPE:     # not within 45° of vertical
    return None
clearance = config.THUMB_CLEARANCE * palm_length_in_pixels
finger_y = p[5:, 1]                                      # every point of the four fingers
if dy < 0 and tip[1] < ip[1] < mcp[1] and tip[1] < finger_y.min() - clearance:
    return Sign.THUMBS_UP
if dy > 0 and tip[1] > ip[1] > mcp[1] and tip[1] > finger_y.max() + clearance:
    return Sign.THUMBS_DOWN
```

Thumbs up and down depend on **direction relative to the screen**, which 3D joint
angles cannot tell. So this check uses pixel coordinates. The thumb must:
1. point within 45° of vertical (`|dy| > |dx|`);
2. run knuckle → joint → tip in order (no zig-zag);
3. have its tip above (or below) **every** point of the other four fingers, with a
   margin of 0.15 palm lengths.

(In image coordinates, y grows downward, so "up" means a smaller y.)

#### e) `recognize_sign()` — decision order

```python
touching = touch_ratio(world) < config.TOUCH_RATIO
if touching and middle and ring and pinky:                       return Sign.OK
if touching and not (middle or ring or pinky) and index_angle > 90°: return Sign.PINCH
if not (index or middle or ring or pinky):
    vertical = thumb_vertical(pixels)
    if vertical is not None:                                     return vertical
    return Sign.THUMB_OUT if thumb else Sign.FIST
return PATTERNS.get(tuple(int(f) for f in fingers), Sign.UNKNOWN)
```

Special cases are checked first (OK, Pinch, thumb direction when the four fingers are
curled), then the pattern table. Pinch requires the index to be partly open (> 90°) so
that a fist with the thumb resting on the index is not mistaken for a pinch.

---

### 7.10 `core/sign_model.py` — Machine-learning sign classifier

**Purpose:** lets the user train a classifier on their own hand, which can be more
accurate than the rules at difficult camera angles.

#### a) `features()` — turning a hand into numbers

```python
p = pixels - pixels[0]                       # wrist at the origin
p = p / mean(|p[5]|, |p[9]|, |p[17]|)        # scale by knuckle distance
w = world - world[0]
w = w / mean(|w[5]|, |w[9]|, |w[17]|)
if config.SIGN_MIRROR_LEFT and handedness == "Left":
    p[:, 0] *= -1                            # mirror left hands
    w[:, 0] *= -1
return np.concatenate([p.ravel(), w.ravel()])   # 42 + 63 = 105 numbers
```

| Step | Why |
|---|---|
| Subtract the wrist position | Hand position on screen does not matter |
| Divide by the average wrist-to-knuckle length | Distance from the camera and camera resolution do not matter |
| Mirror left hands | One set of recordings works for both hands |
| Rotation **not** removed | Thumbs up and thumbs down differ only by rotation |

Result: a **105-value feature vector** (21 × 2 pixel values + 21 × 3 world values).

#### b) `load_samples()`

Reads `data/signs/samples.csv`, turns each row into a feature vector, and returns
`X` (features), `y` (sign labels) and `groups` (recording-take ids).

#### c) `train()`

```python
def make_model():
    return RandomForestClassifier(n_estimators=120, class_weight="balanced",
                                  random_state=0, n_jobs=1)

min_takes = min(len(v) for v in takes.values())
if min_takes >= 2:
    n_folds = min(5, min_takes)
    fold_of_take = {}
    for label in labels:
        for i, take in enumerate(sorted(takes[label])):
            fold_of_take[take] = i % n_folds          # deal each sign's takes round-robin
    cv = PredefinedSplit([fold_of_take[g] for g in groups])
    report["accuracy"] = float(cross_val_score(make_model(), X, y, cv=cv).mean())

model = make_model().fit(X, y)
joblib.dump({"model": model, "feature_version": FEATURE_VERSION}, model_path)
```

- **Random Forest** with 120 trees: works well on small tabular datasets, needs no
  feature scaling, gives class probabilities (used as confidence), and predicts in a
  few milliseconds.
- `class_weight="balanced"` stops signs with more samples from dominating.
- **Cross-validation by take:** frames from the same 4-second take look almost
  identical. If some frames of a take were in training and others in testing, accuracy
  would look unrealistically high. Each take is therefore kept whole, entirely in
  either the training or the test part, so the reported accuracy is for **takes the
  model has never seen**, which reflects real use.
- **Every sign stays in training.** Each sign's takes are dealt round-robin into the
  folds, and there are never more folds than the rarest sign has takes. So every fold
  holds out some takes of each sign while training on the others. (An earlier version
  used scikit-learn's `GroupKFold` / `StratifiedGroupKFold`; with the default 2 takes per
  sign they sometimes put both takes of a sign in the same test fold, leaving that sign
  out of training and reporting a misleading 60 % on synthetic data.)
- Accuracy is measured when every sign has at least 2 takes (the guided-training
  default); otherwise a warning is added.
- The saved file includes a `feature_version`, so an old model trained with a different
  feature format is rejected instead of giving wrong answers.
- scikit-learn is imported inside the function so the app starts fast when no training
  is done.

#### d) `SignModel`

Loads the model file, checks the feature version, and exposes `predict(hand)`, which
returns `(label, confidence)` where confidence is the highest class probability.
`load_if_exists()` returns `None` if there is no model or it is corrupt, so the app falls
back to rules. The class carries a security note: joblib files can run code when
loaded, so only load models you trained yourself.

---

### 7.11 `core/hand_slots.py` — Tracking two hands across frames

**Purpose:** MediaPipe does not give hands a stable id, and the order of hands in its
output can swap between frames. Without correction, hand A's pen could suddenly jump to
hand B. This file keeps each hand's state (pen, debouncers, state machine, smoother)
attached to the same physical hand.

```python
@dataclass
class HandSlot:
    id: int
    debouncer: GestureDebouncer = ...
    sign_debouncer: GestureDebouncer = ...      # 3 frames
    fsm: StateMachine = ...
    smoother: PointSmoother = ...
    fingers: Optional[tuple] = None             # last finger states (for hysteresis)
    wrist: Optional[tuple] = None               # last wrist pixel
```

**Matching algorithm (`assign`):**

1. Compute the distance from every detected hand's wrist to every occupied slot's last
   wrist position.
2. Sort all pairs by distance and assign greedily, nearest first, each hand and slot
   used at most once.
3. Any hand left over goes into a free slot.
4. Save each slot's new wrist position; a slot with no hand gets `wrist = None`.

This is a simple greedy nearest-neighbour tracker, enough for two hands.

---

### 7.12 `core/smoothing.py` — Cursor smoothing

**Purpose:** removes jitter from the drawing cursor.

```python
self._value = self.alpha * p + (1 - self.alpha) * self._value
```

An **exponential moving average** with `alpha = 0.5`: each new position is half the new
reading and half the previous smoothed value. Lower alpha means smoother but laggier
lines. `reset()` forgets the history when the mode changes, so a new stroke starts
exactly at the finger instead of sliding in from an old position.

---

### 7.13 `core/state_machine.py` — Mode control

**Purpose:** turns the stable gesture into an application mode.

```python
GESTURE_TO_MODE = {
    Gesture.FIST:  Mode.PAUSED,
    Gesture.POINT: Mode.DRAW,
    Gesture.TWO:   Mode.SELECT,
    Gesture.OPEN:  Mode.CLEAR_PENDING,
    Gesture.OTHER: Mode.IDLE,
}                       # None (no hand) -> Mode.NO_HAND
```

```
            POINT                TWO
   ┌──────────────▶ DRAW   ┌──────────▶ SELECT
   │                       │
 any mode ─── FIST ──▶ PAUSED      OTHER ──▶ IDLE      no hand ──▶ NO HAND
   │
   └── OPEN ──▶ CLEAR_PENDING ── held 1 s ──▶ canvas cleared (once)
```

`update()` returns an `Update` record:

| Field | Meaning |
|---|---|
| `mode` | current mode |
| `changed` | mode differs from last frame (the app lifts the pen) |
| `clear_progress` | 0 to 1 while the open palm is held (drives the progress bar) |
| `clear_now` | true on exactly one frame when the hold completes |
| `clear_done` | the canvas was already cleared during this hold |

The clear fires **only once** per hold; the user must leave the open-palm gesture and
come back to clear again. This prevents repeated clearing while the hand stays open.

---

### 7.14 `drawing/canvas.py` — Drawing layer

**Purpose:** a black image the same size as the frame that keeps the strokes between
frames.

```python
def draw_to(self, point, color, thickness, pen=0):
    color = ERASE if color is None else color
    last = self._last.get(pen)
    if last is None:
        cv2.circle(self.image, point, max(1, thickness // 2), color, -1)   # start dot
    else:
        cv2.line(self.image, last, point, color, thickness)                # join to last point
    self._last[pen] = point
```

- `_last` stores the last point **per pen** (one pen per hand), so the two hands'
  strokes never connect.
- Lines are drawn between consecutive points, so fast movements still produce
  continuous strokes.
- `pen_up()` forgets the last point so the next stroke starts fresh.
- **Eraser:** draws black (0, 0, 0), which means "empty" on this layer.
- `overlay()` copies non-black canvas pixels onto the camera frame using a mask.
- `save()` writes the drawing on a **white** background as
  `drawings/air_canvas_YYYYMMDD_HHMMSS.png`.

---

### 7.15 `drawing/toolbar.py` — Colour toolbar

**Purpose:** eight buttons across the top of the screen (Red, Orange, Yellow, Green,
Blue, Purple, White, Eraser), selected by holding the pointing finger (or the
two-finger cursor) on a button. The selected colour and tool are shared by both hands.

- Button widths are calculated from the frame width so the bar fits any resolution.
- `hover(point, now, key)` tracks hover time **separately for each hand** (`key` =
  slot id). When a cursor stays on the same button for 0.7 s, that button becomes
  selected. Moving off resets the timer.
- `contains(point)` returns true for anything in the toolbar band, so DRAW mode never
  paints under the toolbar.
- `draw()` darkens the band, fills each button with its colour, picks black or white
  label text depending on the button brightness, outlines the selected button, and
  draws a white progress bar under a button being hovered.

---

### 7.16 `drawing/renderer.py` — Frame composition

**Purpose:** builds the final image in the right layer order.

Data classes passed from `app.py`:
- **`HandView`**: one visible hand (slot, landmarks, fingers, gesture, sign, mode
  update, cursor, confidence).
- **`RecordView`**: guided-training display data (sign list, counts, phase, countdown).
- **`View`**: everything for the whole frame.

`render()` drawing order:
1. Camera frame + canvas strokes.
2. Skeleton, debug numbers (if on) and coloured fingertip dots for each hand.
3. Toolbar.
4. Fingertip coordinate legend (top right).
5. Training panel (if training).
6. Cursors, then sign labels (drawn after the panels so they are never hidden).
7. Clear progress bar (if any hand holds an open palm).
8. Status panel, help bar, and toast message.

---

### 7.17 `ui/hud.py` — On-screen display

**Purpose:** every overlay the user sees.

| Function | What it draws |
|---|---|
| `put_text()` | Text with a thick black outline, readable on any background |
| `darken()` | Darkens a rectangle behind panels for contrast |
| `draw_skeleton()` | Lines between connected landmarks and a dot at each of the 21 points |
| `draw_fingertip_dots()` | Large coloured dots: thumb red, index green, middle blue, ring yellow, pinky magenta |
| `draw_sign_label()` | Box above the hand, e.g. `Right: Peace [2]` (rules) or `Right: Peace 93%` (model) |
| `draw_fingertip_legend()` | Live pixel coordinates of each fingertip for each hand, top right |
| `draw_debug()` | Each PIP angle (green above 150°, red below 120°, yellow between), thumb reach/spread, the on-screen thumb check, and the touch ratio |
| `draw_cursor()` | Ring for SELECT, outline circle for the eraser, filled colour dot for drawing |
| `draw_clear_progress()` | "Hold open palm to clear" bar, then "Cleared! Lower your hand" |
| `draw_status()` | FPS, number of hands, sign source (rules or model), each hand's sign and mode, finger letters T I M R P lit green when up, brush colour and size, red REC dot while logging |
| `draw_help()` | Key help line at the bottom |
| `draw_message()` | Temporary message (2.5 s) |
| `draw_record_panel()` | Training: list of signs with sample/take counts, big "Show: <sign>" prompt, countdown or recording progress bar, "No hand visible" warning |

The debug overlay is a tuning tool: it shows the exact number behind every decision,
coloured against its threshold, so thresholds in `config.py` can be adjusted with
evidence.

---

### 7.18 `storage/logger.py` — CSV landmark logging

**Purpose:** optional recording (key `l`) of all landmarks for analysis or later ML
work.

- File: `data/landmarks_YYYYMMDD_HHMMSS.csv`.
- Columns: `timestamp, hand_id, handedness, sign, gesture, mode`, then 63 normalised
  values (`x0 y0 z0 … z20`) and 63 world values (`wx0 … wz20`): **132 columns**.
- Throttled to at most 10 rows per second **per hand** (`LOG_INTERVAL_SECONDS = 0.1`).
- The folder and interval are read from `config.py` when a logger is created, not when
  the module is imported, so changes to `config` (and the temporary folders used by the
  tests) are always respected.
- Because world coordinates are saved, a log of a sign that is detected wrongly is
  enough to reproduce and fix the rule.

---

### 7.19 `storage/sample_recorder.py` — Training-data recorder

**Purpose:** saves labelled samples to `data/signs/samples.csv`.

```python
HEADER = (["label", "take", "handedness"]
          + [f"p{a}{i}" for i in range(21) for a in "xy"]      # 42 pixel values
          + [f"w{a}{i}" for i in range(21) for a in "xyz"])    # 63 world values
```

- **Raw landmarks are stored, not features.** If the feature design changes later, old
  recordings can still be used without re-recording.
- Each take gets a unique id (the current time in milliseconds). This id is the
  `groups` value used to keep each take whole during cross-validation.
- A take lasts 4 seconds and records at most 20 samples per second per hand.
- On start-up it reads the existing file to restore the sample and take counts shown in
  the training panel.
- The file is opened in append mode on each write, so data is not lost if the app
  closes unexpectedly.

---

### 7.20 `storage/guided_session.py` — Guided training flow

**Purpose:** walks the user through every sign automatically after pressing `r`.

```
for each sign in SIGN_LABELS:
    for take in 1..TAKES_PER_SIGN (2):
        READY   3 s countdown, nothing recorded
        RECORD  4 s, samples saved
        if no hand was seen during the take → repeat the take
DONE → app trains the model automatically
```

- `update(now, hands)` moves between phases using the clock and returns `True` once the
  session has finished.
- `skip()` (key `n`) jumps to the next sign. Skipping the **last** sign finishes the
  session, and the app then trains on whatever was recorded (or says there are no
  recordings). The training panel also clamps the sign index, so it can never point
  past the end of the list.
- `missed_hand` detects a take where the sample count did not change (no hand in view)
  and repeats it, with an on-screen warning.
- While a session is running, `app.py` forces every hand to IDLE so nothing is drawn.

---

### 7.21 Support files

| File | Content |
|---|---|
| `requirements.txt` | Pinned versions: mediapipe 1.5.0, opencv-contrib-python 5.1.0.95, numpy 2.2.6, scikit-learn 1.7.2, joblib 1.6.0, pytest 9.2.0 |
| `pytest.ini` | `pythonpath = .` (so tests can `import config`), `testpaths = tests` |
| `.gitignore` | Ignores `.venv/`, `__pycache__/`, `.pytest_cache/`, `drawings/`, `data/`, `models/sign_model.joblib` (the personal trained model) and `models/*.task` (downloaded) |
| `README.md` | Setup, controls, sign table, keys, tuning guide |
| `models/hand_landmarker.task` | Pre-trained MediaPipe model (float16, 7.6 MB) |
| `core/__init__.py`, etc. | Empty files that mark each folder as a Python package |

---

## 8. Key Algorithms in Detail

### 8.1 Rotation-invariant finger detection

The angle at a joint is a property of the hand's 3D shape. It does not change when the
whole hand rotates, tilts or moves closer to the camera. By measuring the PIP angle on
MediaPipe's **world** landmarks (metres) instead of on 2D pixels, finger detection works
for a hand pointing up, sideways or tilted toward the camera. The test
`test_rotation_does_not_change_result` checks this on 6 rotations × 4 hand shapes.

### 8.2 Three levels of noise filtering

| Level | Technique | Where | Effect |
|---|---|---|---|
| Measurement | **Hysteresis** (150° up / 120° down; thumb 1.1/1.0 and 0.35/0.28) | `gestures.py` | A finger near the threshold keeps its last state |
| Decision | **Debouncing** (4 frames for gestures, 3 for signs) | `GestureDebouncer` | Short flickers do not change the mode |
| Position | **Exponential smoothing** (α = 0.5) | `PointSmoother` | Shaky fingertip gives a smooth line |

### 8.3 Hybrid 2D/3D thumbs-up detection

3D angles cannot tell "up" from "down" because they ignore direction. The thumbs up/down
check therefore uses 2D pixel positions: vertical within 45°, joints in order, tip
clear of all other fingers by 0.15 palm lengths. The test
`test_thumbs_up_even_when_3d_thumb_rule_fails` covers the case where the 3D rule
misses the thumb but the image clearly shows a thumbs up.

### 8.4 Honest accuracy measurement

Cross-validation by recording take (Section 7.10) avoids the common mistake of testing
on frames nearly identical to training frames, and the round-robin fold assignment
guarantees every sign is present in every training split. The accuracy the app reports
is therefore a fair estimate of live performance on new takes.

### 8.5 Multi-hand identity tracking

Greedy nearest-wrist matching (Section 7.11) keeps each hand's pen and gesture history
on the correct hand even when MediaPipe swaps the order of hands.

---

## 9. Testing

### 9.1 Approach

All tests run **without a webcam**. `tests/hand_factory.py` builds synthetic 21-point
3D hands from simple geometry:

- each finger can be straight, curled, or bent to an exact PIP angle;
- the thumb can be extended or folded across the palm;
- `rotation()` rotates the whole hand about x, y and z;
- `make_result()` projects the 3D hand to fake pixel coordinates and wraps it in a
  `HandResult`, so the full app pipeline can run on it.

`tests/conftest.py` redirects every file path (samples, model, logs, drawings) to a
temporary folder, so tests never touch real user data.

### 9.2 Test files

| File | What it checks |
|---|---|
| `test_gestures.py` | Open hand and fist; 10 finger combinations → correct gesture; 24 rotation cases give identical results; hysteresis between 120° and 150°; clearly bent finger drops; debouncer waits for stable frames and drops immediately when the hand is lost |
| `test_signs.py` | 12 finger patterns → correct sign; thumbs up/down by direction; thumbs up tolerates −15° to +40° tilt; too-tilted thumb rejected; thumb not above the knuckles rejected; thumb hysteresis; OK, Pinch, and "fist with thumb on index is not a pinch"; hand slots keep identity when order swaps and free a slot when a hand leaves |
| `test_sign_model.py` | Recorder counts and reloads; training on noisy rotated synthetic hands gives > 90 % accuracy on unseen takes and correct predictions; errors with no data or one sign; single-take warning; left-hand mirroring; features ignore size and position; sign → gesture mapping; **complete guided training run** (press `r` → record all signs → auto-train → model drives drawing); countdown/record/skip flow; repeated take when no hand seen; **skipping the last sign ends training without crashing**; `r` stops training; 2 takes per sign is enough to measure accuracy; handedness swap; logger follows the configured folder; model "Thumbs up" lights the thumb; **prediction under 25 ms** per call |
| `test_state_and_drawing.py` | Modes follow gestures; clear needs a 1 s hold and fires once; short open palm does not clear; toolbar selects only after 0.7 s; hover is tracked per hand; hover resets when leaving; eraser is last; smoother; canvas joins points until pen up; two pens do not connect; eraser and overlay; PNG save |
| `test_app_smoke.py` | Whole pipeline: no hand; a newly visible hand is IDLE not NO HAND; lone "middle" finger draws at the raised tip; pointing draws and open palm clears; fist pauses; two fingers select; **two hands draw at the same time with separate strokes**; two hands show their own signs; **index finger held on a colour or the eraser selects it** without painting; keys give feedback and change settings; keys typed in the terminal are read (arrow keys skipped); a training error does not crash the app; debug, CSV logging (132 columns, 2 hands × 10 frames), PNG save, brush keys and quit |

### 9.3 Result

```
> .venv\Scripts\python.exe -m pytest -q
........................................................................ [ 64%]
.......................................                                  [100%]
111 passed in 49.47s
```

Run on 26 December 2026, Python 3.10.9, Windows 11. **All 111 tests pass.**

The tests cover the logic, not the live camera: how well recognition works on a real
hand, and window focus for keyboard input, can only be checked by running the app.

---

## 10. How to Install and Use

### 10.1 Setup (Windows, Python 3.10)

```powershell
py -3.10 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

# Download the hand model (about 7.5 MB)
mkdir models
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task" -OutFile models\hand_landmarker.task

# Check camera and model
.venv\Scripts\python.exe check_env.py
```

### 10.2 Run

```powershell
.venv\Scripts\python.exe app.py
```

### 10.3 Drawing gestures (each hand independently)

| Gesture | Mode | Result |
|---|---|---|
| ☝️ Index finger only | DRAW | Draws with the selected colour |
| ☝️ Index finger on a toolbar button | DRAW (pen up) | Hold 0.7 s on a colour or Eraser to pick it |
| ✌️ Index + middle | SELECT | Moves a cursor without drawing; hover a button 0.7 s to pick it |
| ✊ Fist | PAUSED | Pen up |
| 🖐️ Four or five fingers, held 1 s | CLEAR | Progress bar, then the canvas clears |
| Anything else | IDLE | Pen up |

Keys reach the app while the Air Canvas window is focused (click the video once if
needed). On Windows they can also be typed in the terminal that started the app.

### 10.4 Training on your own hand

1. Press `r`. The app asks for each sign in turn: 3 s countdown, then 4 s recording.
   Move the hand slightly while recording (nearer, farther, slightly turned).
2. Each sign is recorded twice. Press `n` to skip a sign you do not need.
3. When all signs are done (or the last one is skipped), the model trains automatically
   and the message shows the accuracy on unseen takes. The status panel then shows
   `Signs: trained model`.
4. To go back to the rules, delete `models/sign_model.joblib` and restart the app.

### 10.5 Fingertip colours

| Thumb (4) | Index (8) | Middle (12) | Ring (16) | Pinky (20) |
|---|---|---|---|---|
| Red | Green | Blue | Yellow | Magenta |

---

## 11. Observations and Known Issues

### 11.1 Issues found during testing and review, now fixed

| Issue | How it showed up | Fix |
|---|---|---|
| Left/Right hand labels reversed | Screenshot: the user's left hand labelled "Right" | MediaPipe labels assume an un-mirrored image; labels are swapped when mirroring (`SWAP_HANDEDNESS`) |
| A visible hand shown as "NO HAND" | Screenshot: hand on screen, mode NO HAND | A visible hand without a settled gesture is now IDLE |
| Lone index finger shown as "Unknown" | Screenshot: MediaPipe labelled the raised index as the middle finger | One raised finger (index or middle) counts as pointing; drawing follows the raised tip |
| Overlapping messages | Screenshot: clear bar, toast and sign label on top of each other | Clear bar moved under the toolbar, toasts to the bottom |
| Open palm did not clear | Thumb rule often failed, giving "Four" | Clear needs four fingers; thumb ignored for controls |
| Thumbs up read as "I love you" | Screenshot: side-on thumbs up, fingers curling toward the camera | Rule improved (on-screen check), and the guided ML training added for the user's own hand |
| Keys did not respond | `q`, `c`, `s`, `[`, `]` typed while VS Code had focus | Window takes focus at start, terminal keys also read, every key confirmed on screen |
| Index finger could not pick a colour | Only the two-finger cursor selected | Holding the pointing finger on a button 0.7 s selects it |
| Skipping the last training sign crashed | `IndexError` in the training panel (reproduced) | Session finishes and trains; panel index clamped |
| Accuracy unreliable with 2 takes per sign | A sign could be missing from a training fold | Round-robin fold assignment per sign (Section 7.10) |
| Training error could close the app | Only two exception types were caught | All errors caught and shown; failed model reload reported |
| `check_env.py` crash when no frames | `frame.shape` on `None` | Rewritten on top of the app's `Camera` and `HandTracker` |
| Logger ignored test folder isolation | Folder read when the module was imported | Read from `config` when the logger is created |

### 11.2 Remaining notes

1. **Model loading security.** joblib (pickle) files can execute code when loaded. The
   code and README both warn to load only self-trained models; keep this in mind if
   models are ever shared. The personal model is excluded from git.
2. **Recognition quality on a real hand** depends on lighting, camera angle and how well
   the model was trained; the automated tests use synthetic hands and cannot measure it.
3. **Training pauses the window** for a few seconds (it runs on the main thread). A
   message is shown first; a background thread would remove the pause.
4. **"Thumb out"** is recognised only by the built-in rules; it is not in
   `SIGN_LABELS`, so guided training does not record it unless it is added there.

---

## 12. Limitations and Future Scope

### Limitations

- **Lighting and background:** MediaPipe accuracy drops in low light, with strong
  backlight, or when the hand blends with the background.
- **Self-occlusion:** when fingers point straight at the camera, the 3D estimate can be
  wrong (the README's example is a side-on thumbs up). Training the ML model on the
  user's hand reduces this.
- **Static signs only:** each frame is classified on its own; moving signs (waving,
  swiping) are not recognised.
- **Two hands maximum**, and the greedy matcher may swap identities if two hands cross
  very quickly.
- **No undo**, a single brush shape, and a fixed toolbar.
- Tested on Windows only (the camera code has a non-Windows fallback, but it has not
  been tested here).

### Future scope

- **Dynamic gestures** using a short window of frames (for example an LSTM or 1D CNN on
  landmark sequences) for swipe-to-undo or wave-to-clear.
- **Undo/redo** by storing strokes as point lists instead of pixels.
- **Shape recognition** to snap rough circles, lines and rectangles into clean shapes.
- **Handwriting recognition** of letters drawn in the air.
- **Sign-language alphabet** recognition using the existing recorder and trainer.
- **Kalman filter or One-Euro filter** instead of the fixed exponential smoother, for
  less lag on fast movements.
- **Packaging** as a standalone executable, and a settings screen instead of editing
  `config.py`.
- **Safer model format** (for example skops or ONNX) instead of joblib.

---

## 13. Conclusion

Air Canvas shows that a normal webcam and a pre-trained landmark model are enough to
build a usable touch-free drawing interface. The main technical contributions of the
project are:

- **rotation-invariant finger detection** using joint angles on 3D world landmarks;
- **layered noise filtering** (hysteresis, debouncing, smoothing) that makes gestures
  stable without making them slow;
- a **hybrid 2D/3D rule** for direction-dependent signs such as thumbs up and down;
- **two-hand support** with per-hand identity tracking, pens and toolbar hover;
- a **built-in, guided ML training workflow** that adapts recognition to the user's own
  hand, with honest accuracy measured on unseen recording takes;
- a **modular, testable design**: 20 focused source files and 111 passing tests that
  run without any camera.

The project combines computer vision, geometry, machine learning and software
engineering practice in one complete, working application.

---

## 14. Appendix: Configuration Parameters

All values are in `config.py`.

| Parameter | Value | Meaning |
|---|---|---|
| `CAMERA_INDEX` | 0 | Which webcam |
| `FRAME_WIDTH` × `FRAME_HEIGHT` | 1280 × 720 | Requested resolution |
| `MIRROR` | True | Flip the image horizontally |
| `NUM_HANDS` | 2 | Maximum hands tracked |
| `MIN_DETECTION_CONFIDENCE` / `PRESENCE` / `TRACKING` | 0.5 / 0.5 / 0.5 | MediaPipe thresholds |
| `SWAP_HANDEDNESS` | = MIRROR | Correct Left/Right labels for the mirrored image |
| `FINGER_UP_ANGLE` / `FINGER_DOWN_ANGLE` | 150° / 120° | Finger hysteresis thresholds |
| `THUMB_REACH_RATIO` / `_DOWN` | 1.1 / 1.0 | Thumb reach thresholds |
| `THUMB_SPREAD` / `_DOWN` | 0.35 / 0.28 | Thumb spread thresholds (palm lengths) |
| `SIGN_DEBOUNCE_FRAMES` | 3 | Frames a sign must hold before it is shown |
| `TOUCH_RATIO` | 0.3 | Thumb–index distance (palm lengths) that counts as touching |
| `PINCH_MIN_INDEX_ANGLE` | 90° | Index must be at least this open for a pinch |
| `THUMB_VERTICAL_SLOPE` | 1.0 | Thumb must be within 45° of vertical for thumbs up/down |
| `THUMB_CLEARANCE` | 0.15 | Thumb tip margin above/below the other fingers (palm lengths) |
| `SIGN_LABELS` | 14 signs | Signs offered in guided training |
| `SIGN_TO_GESTURE` | see 7.1 | Trained signs that control drawing |
| `RECORD_SECONDS` | 4.0 | Length of one recording take |
| `READY_SECONDS` | 3.0 | Countdown before each take |
| `TAKES_PER_SIGN` | 2 | Takes per sign in guided training |
| `RECORD_INTERVAL_SECONDS` | 0.05 | At most 20 samples/s per hand |
| `SIGN_MIN_CONFIDENCE` | 0.55 | Below this the model's answer shows as "Unknown" |
| `SIGN_MIRROR_LEFT` | True | Mirror left hands in the features |
| `DEBOUNCE_FRAMES` | 4 | Frames a control gesture must hold |
| `CLEAR_HOLD_SECONDS` | 1.0 | Open-palm hold time to clear |
| `TOOLBAR_HOVER_SECONDS` | 0.7 | Hover time to select a button |
| `SMOOTHING_ALPHA` | 0.5 | Cursor smoothing (1.0 = raw) |
| `BRUSH_SIZE` (min / max) | 8 (2 / 40) | Brush thickness in pixels |
| `ERASER_SIZE` | 50 | Eraser thickness in pixels |
| `TOOLBAR_HEIGHT` | 80 | Toolbar band height in pixels |
| `TOOLBAR_ITEMS` | 7 colours + Eraser | Toolbar buttons |
| `LOG_INTERVAL_SECONDS` | 0.1 | At most 10 CSV rows/s per hand |
