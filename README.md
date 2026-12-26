# Air Canvas: draw in the air with your hand

A webcam app that tracks up to two hands, shows their 21 landmarks with a colored
dot and live coordinates for each fingertip, names the hand sign each hand makes,
and lets you draw in the air with your index finger. Both hands can draw at once.

Built with Python, OpenCV and MediaPipe Hand Landmarker. No training data is needed:
MediaPipe's hand model comes pre-trained, and the gestures are recognized from joint angles.

## Setup (Windows, Python 3.10)

```powershell
py -3.10 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

# Hand model (about 7.5 MB)
mkdir models
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task" -OutFile models\hand_landmarker.task

# Check the camera and model
.venv\Scripts\python.exe check_env.py
```

## Run

```powershell
.venv\Scripts\python.exe app.py
```

## Drawing controls (each hand on its own)

| Gesture | Mode | What happens |
|---|---|---|
| ☝️ Index finger only | DRAW | Draws with the selected color |
| ☝️ Index finger on a toolbar button | DRAW (pen up) | Hold it on a color or Eraser for 0.7 s to pick it |
| ✌️ Index + middle | SELECT | Moves a cursor without drawing; hover a button for 0.7 s to pick it |
| ✊ Fist | PAUSED | Pen up, nothing is drawn |
| 🖐️ Four or five fingers up, held 1 s | CLEAR | Progress bar, then the canvas is cleared |
| Anything else | IDLE | Pen up |

A gesture has to hold for 4 frames before it counts, so brief flickers are ignored.
The thumb doesn't matter for these controls: pointing with the thumb out still draws.
Both hands share one color and tool: picking a color with either hand changes it for both.

## Train it on your own hand (recommended)

The built-in rules work from MediaPipe's 3D estimate, which can be wrong at some
camera angles (for example, a side-on thumbs up where the fingers curl toward the
camera). Training a small model on your own hand fixes that and takes about 5 minutes:

1. Run the app and press `r` once. Guided training starts.
2. The top of the screen says which sign to show, for example **Show: Thumbs up**, with a
   3-second countdown and then 4 seconds of recording. Move your hand a little while
   it records: nearer, farther, slightly turned. Each sign is recorded twice.
   Press `n` to skip a sign you don't want. If no hand was visible, the take repeats.
3. After the last sign the model trains automatically, and the message shows its accuracy
   on takes it never saw. The status panel then says `Signs: trained model`, and the label
   above each hand shows the model's confidence instead of the finger count.

Press `r` again to stop early, then `t` to train on what was recorded. Running `r`
again later adds more takes to the same recordings, which usually improves accuracy.
For a full report, run `.venv\Scripts\python.exe train_signs.py`. To make training
shorter, remove signs you don't need from `SIGN_LABELS` in `config.py`.

Once trained, the model also controls drawing: Pointing or L shape draws, Peace moves
the toolbar cursor, Fist pauses, and Four or Open palm held for 1 s clears. Change this
in `SIGN_TO_GESTURE` in `config.py`. Add your own sign names to `SIGN_LABELS`.

Recordings are saved in `data/signs/samples.csv` and the model in
`models/sign_model.joblib`. To go back to the rules, delete the model file and restart
the app. Only load
model files you trained yourself: joblib files can run code when loaded.

## Built-in sign rules (used until you train a model)

Shown above each hand, with the number of raised fingers: `Right: Peace [2]`.

| Sign | Fingers |
|---|---|
| ✊ Fist | none |
| 👍 Thumbs up / 👎 Thumbs down | four fingers curled, thumb pointing up/down (within 45°) with its tip above/below the whole fist |
| Thumb out | thumb only, not clearly up or down (rules only: not in guided training; add `"Thumb out"` to `SIGN_LABELS` to train it) |
| ☝️ Pointing | index (or a lone finger MediaPipe labels as middle) |
| L shape | thumb + index |
| ✌️ Peace | index + middle |
| Three | index + middle + ring, or thumb + index + middle |
| Four | all but thumb |
| 🖐️ Open palm | all five |
| 🤘 Rock | index + pinky |
| 🤟 I love you | thumb + index + pinky |
| 🤙 Call me | thumb + pinky |
| 👌 OK | thumb tip touching index tip, other three up |
| 🤏 Pinch | thumb tip touching index tip, other three down |

## Keys

Keys only reach the app while the **Air Canvas window is focused**: click on the
video once if VS Code still has focus. On Windows you can also type the keys in the
terminal that started the app. Each key shows a short confirmation at the bottom.

| Key | Action |
|---|---|
| `q` / `Esc` | Quit |
| `s` | Save the drawing as PNG in `drawings/` |
| `c` | Clear the canvas |
| `[` / `]` | Smaller / bigger brush |
| `r` | Start / stop guided training on your hand |
| `n` | During training: skip the current sign |
| `t` | Train the sign model from your recordings |
| `l` | Start / stop CSV logging of all 21 landmarks per hand to `data/` |
| `d` | Debug: show the measurements behind each decision |

## Fingertip colors

| Thumb | Index | Middle | Ring | Pinky |
|---|---|---|---|---|
| 🔴 Red (4) | 🟢 Green (8) | 🔵 Blue (12) | 🟡 Yellow (16) | 🟣 Magenta (20) |

Numbers are MediaPipe landmark ids. Live pixel coordinates for each hand are shown top-right.

## How it works

```
webcam → mirror → MediaPipe (up to 2 hands × 21 landmarks: pixel + 3D world)
       → HandSlots           keep each hand's state on the same hand across frames
       → per hand:
           trained model:      SignModel.predict() → sign → SIGN_TO_GESTURE → control
           or rules:           fingers_up() → recognize_sign() + classify_gesture()
           GestureDebouncer    must hold N frames
           StateMachine        DRAW / SELECT / PAUSED / CLEAR / IDLE / NO HAND
       → shared canvas (one pen per hand) + toolbar + HUD → window
```

A finger counts as up when the angle at its middle joint is above 150° and it
counts as down again below 120°. The angles come from MediaPipe's 3D world
landmarks, so tilting or rotating the hand doesn't change the result.

## Project layout

```
app.py               camera loop + AirCanvas (per-frame logic)
config.py            all settings and thresholds
check_env.py         environment / webcam check
train_signs.py       train the sign model from recordings, print a report
core/                camera, hand_tracker, hand_slots, geometry, gestures, signs,
                     smoothing, state_machine
drawing/             canvas, toolbar, renderer
ui/hud.py            skeleton, fingertip dots, sign labels, status panel
core/sign_model.py   features, training, trained-model predictions
storage/logger.py    CSV landmark logging
storage/sample_recorder.py   labelled recordings for training
storage/guided_session.py    guided training: countdown, record, next sign
tests/               111 tests using synthetic hands (no webcam needed)
```

## Tests

```powershell
.venv\Scripts\python.exe -m pytest -q
```

## Tuning

All thresholds are in `config.py`. Press `d` while the app runs to see the numbers
each decision uses: green means it passes the threshold, red means it fails.

- A finger doesn't register as up: lower `FINGER_UP_ANGLE`.
- A bent finger still counts as up: raise `FINGER_DOWN_ANGLE`.
- The thumb is wrong (call me, L shape): adjust `THUMB_REACH_RATIO` / `THUMB_SPREAD`
  using the `reach` and `spread` values shown next to the thumb.
- Thumbs up/down isn't detected: check the `on screen:` line under the thumb. Lower
  `THUMB_VERTICAL_SLOPE` (e.g. 0.7) to allow more tilt, or lower `THUMB_CLEARANCE`.
- OK or pinch isn't detected: raise `TOUCH_RATIO` (see the `touch` value at the index tip).
- To record a sign that is detected wrongly: press `l`, hold the sign for 2–3 seconds,
  press `l` again. The CSV in `data/` includes the 3D landmarks the rules use.
- Lines are shaky: lower `SMOOTHING_ALPHA` (smoother but slower to follow).
- Gestures feel slow to switch: lower `DEBOUNCE_FRAMES`.
- Left and Right hand labels are reversed: set `SWAP_HANDEDNESS = False`.

## Next: custom gestures with ML (optional)

Press `l` to record landmark CSVs (63 image + 63 world numbers per row), add a label column per
gesture, train a small classifier (scikit-learn), and use it in place of
`classify_gesture()`. You record landmarks, not images.
