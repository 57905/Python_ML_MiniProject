"""
predict.py
----------
Loads the trained model artifact and exposes a simple predict_price()
function used by app.py to turn user form input into a price estimate.
"""

import os
import joblib
import pandas as pd

from preprocessing import encode_features, get_feature_columns

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT_DIR, "models", "house_price_model.pkl")

_artifact = None


def _load_artifact():
    global _artifact
    if _artifact is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"No trained model found at {MODEL_PATH}. "
                "Run `python src/train_model.py` first."
            )
        _artifact = joblib.load(MODEL_PATH)
    return _artifact


def predict_price(features: dict) -> float:
    """
    Takes a dict of raw (human-readable) feature values, e.g.:
        {
            "area": 3000, "bedrooms": 3, "bathrooms": 2, "stories": 2,
            "mainroad": "yes", "guestroom": "no", "basement": "no",
            "hotwaterheating": "no", "airconditioning": "yes",
            "parking": 1, "prefarea": "yes", "furnishingstatus": "furnished"
        }
    Returns the predicted price as a float.
    """
    artifact = _load_artifact()
    model = artifact["model"]
    feature_cols = artifact["feature_columns"]

    df = pd.DataFrame([features])
    df = encode_features(df)
    df = df.reindex(columns=feature_cols)

    prediction = model.predict(df)[0]
    return float(prediction)


def get_model_metrics() -> dict:
    """Returns the metrics captured at training time (MAE, RMSE, R2)."""
    artifact = _load_artifact()
    return artifact.get("metrics", {})
