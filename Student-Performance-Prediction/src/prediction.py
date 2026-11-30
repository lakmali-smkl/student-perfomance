"""Load saved models, validate inputs and make predictions."""

import json
import math
import numbers
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from preprocessing import CATEGORIES, RANGES

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


def load_info():
    return json.loads((MODELS_DIR / "model_info.json").read_text(encoding="utf-8"))


def load_model(mode):
    """Load the saved pipeline for mode 'early' or 'late'."""
    if mode not in ("early", "late"):
        raise ValueError(f"Unknown mode: {mode!r}")
    path = MODELS_DIR / f"{mode}_model.joblib"
    if not path.exists():
        raise FileNotFoundError(f"{path.name} not found. Run: python src/train.py")
    return joblib.load(path)


def validate_input(values, features):
    """Return a list of problems with a {feature: value} dictionary (empty if valid)."""
    errors = []
    for name in features:
        value = values.get(name)
        if value is None or (isinstance(value, float) and math.isnan(value)):
            errors.append(f"{name}: a value is required.")
        elif name in CATEGORIES:
            if value not in CATEGORIES[name]:
                errors.append(f"{name}: {value!r} is not one of {CATEGORIES[name]}.")
        else:
            low, high = RANGES[name]
            if isinstance(value, bool) or not isinstance(value, numbers.Real):
                errors.append(f"{name}: must be a number.")
            elif value != int(value) if math.isfinite(value) else True:
                errors.append(f"{name}: must be a whole number.")
            elif not low <= value <= high:
                errors.append(f"{name}: must be between {low} and {high}.")
    return errors


def predict(model, values, features, half_width, pass_mark):
    """Validate one student and return the predicted grade, interval and pass flag."""
    errors = validate_input(values, features)
    if errors:
        raise ValueError(" ".join(errors))
    row = pd.DataFrame([{name: values[name] for name in features}])
    grade = float(np.clip(model.predict(row)[0], 0, 20))
    return {
        "grade": grade,
        "low": max(0.0, grade - half_width),
        "high": min(20.0, grade + half_width),
        "passes": grade >= pass_mark,
        "row": row,
    }
