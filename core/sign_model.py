"""Sign classifier trained on your own recorded landmarks.

Features: the 21 image points and the 21 3D world points, each moved so the
wrist is at the origin and scaled by palm size, so the distance to the camera
and the camera resolution don't matter. Left hands are mirrored (optional) so
one set of recordings works for both hands. Rotation is NOT removed on purpose:
thumbs up and thumbs down differ only by rotation.
"""
import csv
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np

import config

FEATURE_VERSION = 1


def features(pixels, world, handedness: str) -> np.ndarray:
    p = np.asarray(pixels, dtype=float).reshape(21, 2)
    w = np.asarray(world, dtype=float).reshape(21, 3)
    p = p - p[0]
    p_scale = np.mean([np.linalg.norm(p[i]) for i in (5, 9, 17)]) + 1e-9
    p = p / p_scale
    w = w - w[0]
    w = w / (np.mean([np.linalg.norm(w[i]) for i in (5, 9, 17)]) + 1e-9)
    if config.SIGN_MIRROR_LEFT and handedness == "Left":
        p[:, 0] *= -1
        w[:, 0] *= -1
    return np.concatenate([p.ravel(), w.ravel()])


def load_samples(path):
    """Read the recorded samples CSV -> (X, labels, take ids)."""
    X, y, groups = [], [], []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pixels = [float(row[f"p{a}{i}"]) for i in range(21) for a in "xy"]
            world = [float(row[f"w{a}{i}"]) for i in range(21) for a in "xyz"]
            X.append(features(pixels, world, row["handedness"]))
            y.append(row["label"])
            groups.append(row["take"])
    return np.array(X), np.array(y), np.array(groups)


def train(samples_path=None, model_path=None) -> dict:
    """Train on all recorded samples, save the model, and return a report.

    Accuracy is measured on whole recording takes the model never saw
    (cross-validation by take), not on neighbouring frames of the same take,
    which would look far better than real use.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import PredefinedSplit, cross_val_score

    samples_path = Path(samples_path or config.SAMPLES_PATH)
    model_path = Path(model_path or config.SIGN_MODEL_PATH)
    if not samples_path.exists():
        raise FileNotFoundError(f"No recordings yet ({samples_path}). Press r in the app to record.")
    X, y, groups = load_samples(samples_path)
    labels = sorted(set(y))
    if len(labels) < 2:
        raise ValueError("Record at least two different signs before training.")

    takes = defaultdict(set)
    for label, take in zip(y, groups):
        takes[label].add(take)
    report = {
        "samples": len(y),
        "counts": dict(Counter(y)),
        "takes": {k: len(v) for k, v in takes.items()},
        "accuracy": None,
        "warnings": [f"'{k}' has only 1 take; record it again from another angle"
                     for k, v in takes.items() if len(v) < 2],
    }

    def make_model():
        return RandomForestClassifier(n_estimators=120, class_weight="balanced",
                                      random_state=0, n_jobs=1)

    # Measured only when every sign has 2+ takes. Each sign's takes are dealt
    # round-robin into the folds, so a take is never split in half and every
    # sign always has at least one take in the training part of every fold.
    min_takes = min(len(v) for v in takes.values())
    if min_takes >= 2:
        n_folds = min(5, min_takes)
        fold_of_take = {}
        for label in labels:
            for i, take in enumerate(sorted(takes[label])):
                fold_of_take[take] = i % n_folds
        cv = PredefinedSplit([fold_of_take[g] for g in groups])
        report["accuracy"] = float(cross_val_score(make_model(), X, y, cv=cv).mean())

    model = make_model().fit(X, y)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "feature_version": FEATURE_VERSION}, model_path)
    report["labels"] = labels
    report["model_path"] = str(model_path)
    return report


class SignModel:
    """Loads a trained model. Only load model files you trained yourself:
    joblib files can run code when loaded."""

    def __init__(self, path):
        data = joblib.load(path)
        if data.get("feature_version") != FEATURE_VERSION:
            raise ValueError("Model was trained with an older feature format; retrain it (t).")
        self._model = data["model"]
        self.labels = list(self._model.classes_)

    @classmethod
    def load_if_exists(cls, path=None):
        path = Path(path or config.SIGN_MODEL_PATH)
        if not path.exists():
            return None
        try:
            return cls(path)
        except Exception as exc:  # corrupt or outdated model: fall back to rules
            print(f"Ignoring sign model {path.name}: {exc}")
            return None

    def predict(self, hand) -> tuple:
        """(label, confidence 0..1) for one HandResult."""
        x = features(hand.pixels, hand.world, hand.handedness).reshape(1, -1)
        proba = self._model.predict_proba(x)[0]
        best = int(np.argmax(proba))
        return self.labels[best], float(proba[best])
