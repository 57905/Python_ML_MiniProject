"""
database.py
------------
Lightweight SQLite database layer for the House Price Prediction app.

Responsibilities:
    - Create the SQLite database + tables (if they don't already exist)
    - Insert new predictions made by the user
    - Fetch prediction history for the dashboard / history page
    - Provide simple summary statistics used on the dashboard

The DB file lives at House_Price_Prediction/database/house_price.db by default.
"""

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime

DB_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(DB_DIR, "house_price.db")

# Load the shared SQL statements from queries.sql so schema/DDL lives in one place
QUERIES_PATH = os.path.join(DB_DIR, "queries.sql")


def _load_queries():
    """Parses queries.sql into a dict of {query_name: sql_string}."""
    queries = {}
    if not os.path.exists(QUERIES_PATH):
        return queries

    with open(QUERIES_PATH, "r") as f:
        content = f.read()

    # Queries are separated by "-- name: <query_name>" markers
    blocks = content.split("-- name:")
    for block in blocks[1:]:
        lines = block.strip().splitlines()
        name = lines[0].strip()
        sql = "\n".join(lines[1:]).strip().rstrip(";")
        queries[name] = sql
    return queries


QUERIES = _load_queries()


@contextmanager
def get_connection():
    """Context manager that yields a sqlite3 connection and always closes it."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    """Creates the predictions table if it does not already exist."""
    create_table_sql = QUERIES.get(
        "create_predictions_table",
        """
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            area REAL,
            bedrooms INTEGER,
            bathrooms INTEGER,
            stories INTEGER,
            mainroad TEXT,
            guestroom TEXT,
            basement TEXT,
            hotwaterheating TEXT,
            airconditioning TEXT,
            parking INTEGER,
            prefarea TEXT,
            furnishingstatus TEXT,
            predicted_price REAL,
            created_at TEXT
        )
        """,
    )
    with get_connection() as conn:
        conn.execute(create_table_sql)


def insert_prediction(features: dict, predicted_price: float):
    """Stores a single prediction (input features + predicted price) in the DB."""
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO predictions (
                area, bedrooms, bathrooms, stories, mainroad, guestroom,
                basement, hotwaterheating, airconditioning, parking,
                prefarea, furnishingstatus, predicted_price, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                features.get("area"),
                features.get("bedrooms"),
                features.get("bathrooms"),
                features.get("stories"),
                features.get("mainroad"),
                features.get("guestroom"),
                features.get("basement"),
                features.get("hotwaterheating"),
                features.get("airconditioning"),
                features.get("parking"),
                features.get("prefarea"),
                features.get("furnishingstatus"),
                predicted_price,
                datetime.now().isoformat(timespec="seconds"),
            ),
        )


def fetch_all_predictions():
    """Returns every stored prediction as a list of sqlite3.Row objects (newest first)."""
    with get_connection() as conn:
        cur = conn.execute("SELECT * FROM predictions ORDER BY id DESC")
        return cur.fetchall()


def fetch_summary_stats():
    """Returns quick aggregate stats used on the dashboard."""
    with get_connection() as conn:
        cur = conn.execute(
            """
            SELECT
                COUNT(*) AS total_predictions,
                AVG(predicted_price) AS avg_price,
                MIN(predicted_price) AS min_price,
                MAX(predicted_price) AS max_price
            FROM predictions
            """
        )
        row = cur.fetchone()
        return dict(row) if row else {}


def clear_history():
    """Deletes all rows from the predictions table (used by a 'clear history' button)."""
    with get_connection() as conn:
        conn.execute("DELETE FROM predictions")


if __name__ == "__main__":
    init_db()
    print(f"Database initialized at {DB_PATH}")
