"""Predict the rating of a new restaurant with the saved model.

Run:  python src/prediction.py            (example restaurant)
      python src/prediction.py my.json    (your own values)
"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd

from src.data_preprocessing import FEATURES, MODEL_PATH, add_features

REQUIRED = ["Country Code", "City", "Currency", "Cuisines", "Average Cost for two",
            "Price range", "Votes", "Has Table booking", "Has Online delivery"]
OPTIONAL = ["Longitude", "Latitude", "Is delivering now"]

EXAMPLE = {
    "Country Code": 1, "City": "New Delhi", "Currency": "Indian Rupees(Rs.)",
    "Cuisines": "North Indian, Chinese", "Average Cost for two": 800,
    "Price range": 2, "Votes": 150, "Has Table booking": "No",
    "Has Online delivery": "Yes", "Is delivering now": "No",
    "Longitude": 77.21, "Latitude": 28.63,
}


def validate(values):
    """Check the inputs and return a clean copy. Raises ValueError."""
    if not isinstance(values, dict):
        raise ValueError("Input must be a dictionary of feature values.")
    missing = [k for k in REQUIRED if values.get(k) in (None, "")]
    if missing:
        raise ValueError(f"Missing inputs: {', '.join(missing)}")
    unknown = sorted(set(values) - set(REQUIRED + OPTIONAL))
    if unknown:
        raise ValueError(f"Unknown inputs: {', '.join(unknown)}")
    clean = dict(values)
    limits = {"Country Code": (1, 999), "Average Cost for two": (0, 1e8),
              "Price range": (1, 4), "Votes": (1, 1e7),
              "Longitude": (-180, 180), "Latitude": (-90, 90)}
    for key, (low, high) in limits.items():
        if clean.get(key) in (None, ""):
            clean[key] = np.nan
            continue
        try:
            number = float(clean[key])
        except (TypeError, ValueError):
            raise ValueError(f"{key} must be a number.") from None
        if not math.isfinite(number) or not low <= number <= high:
            raise ValueError(f"{key} must be between {low} and {high}.")
        clean[key] = number
    for key in ["Has Table booking", "Has Online delivery", "Is delivering now"]:
        answer = str(clean.get(key) or "No").strip().title()
        if answer not in ("Yes", "No"):
            raise ValueError(f"{key} must be Yes or No.")
        clean[key] = answer
    return clean


def predict_rating(values, model_path=MODEL_PATH):
    """Return the predicted aggregate rating as a float."""
    clean = validate(values)
    if not Path(model_path).exists():
        raise FileNotFoundError("Model not found. Run 'python main.py' first.")
    model = joblib.load(model_path)  # only load model files you trust
    frame = add_features(pd.DataFrame([clean]))[FEATURES]
    return float(np.clip(model.predict(frame)[0], 0, 5))


def main():
    try:
        values = EXAMPLE
        if len(sys.argv) > 1:
            values = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
        print(f"Predicted aggregate rating: {predict_rating(values):.1f} out of 5")
    except (OSError, ValueError) as error:
        sys.exit(f"Error: {error}")


if __name__ == "__main__":
    main()
