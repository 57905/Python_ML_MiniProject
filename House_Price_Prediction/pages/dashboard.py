"""
dashboard.py
------------
Streamlit page: visual overview of the housing dataset and the model's
prediction activity so far. Streamlit auto-discovers this file because it
lives in the /pages folder.
"""

import os
import sys

import pandas as pd
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "database"))

from database import init_db, fetch_summary_stats, fetch_all_predictions  # noqa: E402

st.set_page_config(page_title="Dashboard", page_icon="📊", layout="wide")
init_db()

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT_DIR, "data", "house_data.csv")

st.title("📊 Dashboard")

# ---------- Dataset overview ----------
st.subheader("Dataset Overview")
df = pd.read_csv(DATA_PATH)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Listings", f"{len(df):,}")
c2.metric("Avg. Price", f"₹{df['price'].mean():,.0f}")
c3.metric("Avg. Area (sq ft)", f"{df['area'].mean():,.0f}")
c4.metric("Avg. Bedrooms", f"{df['bedrooms'].mean():.1f}")

tab1, tab2, tab3 = st.tabs(["Price Distribution", "Area vs Price", "Feature Breakdown"])

with tab1:
    st.bar_chart(df["price"].value_counts(bins=20).sort_index())

with tab2:
    st.scatter_chart(df, x="area", y="price", color="furnishingstatus")

with tab3:
    colA, colB = st.columns(2)
    with colA:
        st.write("**Avg. price by furnishing status**")
        st.bar_chart(df.groupby("furnishingstatus")["price"].mean())
    with colB:
        st.write("**Avg. price by bedrooms**")
        st.bar_chart(df.groupby("bedrooms")["price"].mean())

st.divider()

# ---------- Prediction activity ----------
st.subheader("Prediction Activity")
stats = fetch_summary_stats()

if stats and stats.get("total_predictions"):
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Predictions Made", stats["total_predictions"])
    p2.metric("Avg. Predicted Price", f"₹{stats['avg_price']:,.0f}")
    p3.metric("Min Predicted Price", f"₹{stats['min_price']:,.0f}")
    p4.metric("Max Predicted Price", f"₹{stats['max_price']:,.0f}")

    rows = fetch_all_predictions()
    hist_df = pd.DataFrame([dict(r) for r in rows])
    st.write("**Predicted price over time**")
    st.line_chart(hist_df.set_index("created_at")["predicted_price"])
else:
    st.info("No predictions yet. Make one from the home page to see activity here.")
