-- queries.sql
-- Central place for the raw SQL used by database.py
-- Format: each query is preceded by "-- name: <query_name>" so database.py can parse it.

-- name: create_predictions_table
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
);

-- name: insert_prediction
INSERT INTO predictions (
    area, bedrooms, bathrooms, stories, mainroad, guestroom,
    basement, hotwaterheating, airconditioning, parking,
    prefarea, furnishingstatus, predicted_price, created_at
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);

-- name: select_all_predictions
SELECT * FROM predictions ORDER BY id DESC;

-- name: select_summary_stats
SELECT
    COUNT(*) AS total_predictions,
    AVG(predicted_price) AS avg_price,
    MIN(predicted_price) AS min_price,
    MAX(predicted_price) AS max_price
FROM predictions;

-- name: delete_all_predictions
DELETE FROM predictions;
