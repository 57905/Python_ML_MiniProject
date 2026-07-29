"""
preprocessing.py
-----------------
Shared data-cleaning and feature-encoding logic used by both the training
pipeline (src/train_model.py) and the live prediction pipeline (src/predict.py),
so training and inference always transform data the exact same way.
"""

import pandas as pd

BINARY_COLS = [
    "mainroad", "guestroom", "basement",
    "hotwaterheating", "airconditioning", "prefarea",
]
CATEGORICAL_COLS = ["furnishingstatus"]
NUMERIC_COLS = ["area", "bedrooms", "bathrooms", "stories", "parking"]

FURNISHING_MAP = {"unfurnished": 0, "semi-furnished": 1, "furnished": 2}


def load_data(path: str) -> pd.DataFrame:
    """Loads the raw CSV file."""
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans the raw dataframe:
        - fills missing numeric values with the column median
        - fills missing categorical/binary values with the column mode
        - drops exact duplicate rows
    """
    df = df.copy()

    for col in NUMERIC_COLS:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    for col in BINARY_COLS + CATEGORICAL_COLS:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna(df[col].mode()[0])

    df = df.drop_duplicates().reset_index(drop=True)
    return df


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Converts categorical/binary text columns into numeric columns the model can use.
    yes/no -> 1/0
    furnishingstatus -> ordinal 0/1/2
    """
    df = df.copy()

    for col in BINARY_COLS:
        if col in df.columns:
            df[col] = df[col].map({"yes": 1, "no": 0}).astype(float)

    if "furnishingstatus" in df.columns:
        df["furnishingstatus"] = df["furnishingstatus"].map(FURNISHING_MAP).astype(float)

    return df


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Runs the full clean -> encode pipeline in one call."""
    df = clean_data(df)
    df = encode_features(df)
    return df


def get_feature_columns():
    """Returns the ordered list of feature columns the model expects."""
    return NUMERIC_COLS + BINARY_COLS + CATEGORICAL_COLS
