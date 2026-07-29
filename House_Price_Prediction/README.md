# 🏠 House Price Prediction

An end-to-end machine learning project that predicts house prices from
property features, with a Streamlit web app, a SQLite-backed prediction
history, and Jupyter notebooks documenting the full data science workflow.

## Project Structure

```
House_Price_Prediction/
│
├── data/
│   └── house_data.csv          # Synthetic housing dataset (2000 rows)
│
├── database/
│   ├── database.py             # SQLite helper (init, insert, fetch, clear)
│   └── queries.sql             # Raw SQL statements used by database.py
│
├── notebooks/
│   ├── 01_data_analysis.ipynb  # EDA: distributions, correlations, outliers
│   ├── 02_data_cleaning.ipynb  # Missing-value handling + feature encoding
│   └── 03_model_training.ipynb # Model training, evaluation, feature importance
│
├── models/
│   └── house_price_model.pkl   # Trained RandomForestRegressor (+ metadata)
│
├── src/
│   ├── preprocessing.py        # Shared cleaning/encoding logic
│   ├── train_model.py          # CLI script to (re)train the model
│   └── predict.py              # Loads model, exposes predict_price()
│
├── pages/
│   ├── dashboard.py            # Streamlit page: charts & stats
│   └── prediction_history.py   # Streamlit page: past predictions from DB
│
├── app.py                      # Main Streamlit app (prediction form)
├── requirements.txt
└── README.md
```

## How It Works

1. **Data** — `data/house_data.csv` contains house features (area, bedrooms,
   bathrooms, stories, parking, mainroad, guestroom, basement,
   hotwaterheating, airconditioning, prefarea, furnishingstatus) and the
   target `price`.
2. **Notebooks** walk through EDA → cleaning → training, and mirror the
   production code in `src/`.
3. **`src/train_model.py`** trains a `RandomForestRegressor` and saves it,
   along with the feature list and evaluation metrics, to
   `models/house_price_model.pkl`.
4. **`app.py`** is the Streamlit UI: users fill in a form, `src/predict.py`
   loads the saved model and returns an estimate, and the prediction is
   written to a local SQLite database via `database/database.py`.
5. **Pages** — Streamlit auto-discovers `pages/dashboard.py` (dataset +
   prediction-activity charts) and `pages/prediction_history.py`
   (full history table with CSV export and a clear-history button).

## Setup

```bash
# 1. Create a virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt
```

## Usage

### 1. (Re)generate the dataset (optional — a dataset is already included)
```bash
python data/generate_data.py
```

### 2. Train the model
```bash
python src/train_model.py
```
This creates `models/house_price_model.pkl`.

### 3. Run the Streamlit app
```bash
streamlit run app.py
```
Then open the URL Streamlit prints (usually `http://localhost:8501`).
Use the sidebar to jump to **Dashboard** or **Prediction History**.

### 4. Explore the notebooks
```bash
jupyter notebook notebooks/
```

## Model

- **Algorithm:** RandomForestRegressor (scikit-learn)
- **Features:** area, bedrooms, bathrooms, stories, parking, mainroad,
  guestroom, basement, hotwaterheating, airconditioning, prefarea,
  furnishingstatus
- **Target:** price
- Metrics from the included model (on a held-out 20% test split):
  - MAE ≈ ₹268,625
  - RMSE ≈ ₹337,310
  - R² ≈ 0.86

## Database

Predictions are stored in `database/house_price.db` (SQLite, created
automatically on first run) in a single `predictions` table holding the
input features, predicted price, and timestamp for every prediction made
through the app.

## Notes

- The included dataset is **synthetically generated** (see
  `data/generate_data.py`) so the project runs out of the box. Swap in a
  real dataset with the same column names to use real data — no other code
  changes are required.
- Re-run `python src/train_model.py` any time the dataset changes to
  refresh `models/house_price_model.pkl`.
