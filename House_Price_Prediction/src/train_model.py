"""
train_model.py
---------------
Trains a RandomForestRegressor on house_data.csv and saves the fitted
pipeline (model + metadata) to models/house_price_model.pkl.

Run directly:
    python src/train_model.py
"""

import os
import sys
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

# Allow running this file directly (python src/train_model.py) as well as
# importing it as a module (from src.train_model import ...)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocessing import load_data, preprocess, get_feature_columns  # noqa: E402

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT_DIR, "data", "house_data.csv")
MODEL_PATH = os.path.join(ROOT_DIR, "models", "house_price_model.pkl")


def train():
    print("Loading data...")
    df = load_data(DATA_PATH)
    df = preprocess(df)

    feature_cols = get_feature_columns()
    X = df[feature_cols]
    y = df["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("Training RandomForestRegressor...")
    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = mean_squared_error(y_test, preds) ** 0.5
    r2 = r2_score(y_test, preds)

    print(f"MAE:  {mae:,.0f}")
    print(f"RMSE: {rmse:,.0f}")
    print(f"R2:   {r2:.4f}")

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    artifact = {
        "model": model,
        "feature_columns": feature_cols,
        "metrics": {"mae": mae, "rmse": rmse, "r2": r2},
    }
    joblib.dump(artifact, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    train()
