"""
app.py
------
Main entry point for the House Price Prediction Streamlit app.
Run with:
    streamlit run app.py

This page lets the user enter house features and get an instant price
prediction, which is then saved to the SQLite database. Use the sidebar
to navigate to the Dashboard and Prediction History pages.
"""

import os
import sys

import streamlit as st

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "database"))

from predict import predict_price, get_model_metrics  # noqa: E402
from database import init_db, insert_prediction  # noqa: E402

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="centered",
)

# Make sure the database + table exist before we try to write to it
init_db()

st.title("🏠 House Price Prediction")
st.write(
    "Fill in the details of a house below and get an instant, "
    "ML-powered price estimate."
)

with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        area = st.number_input("Area (sq ft)", min_value=200, max_value=20000, value=3000, step=50)
        bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=3)
        bathrooms = st.number_input("Bathrooms", min_value=1, max_value=10, value=2)
        stories = st.number_input("Stories", min_value=1, max_value=5, value=2)
        parking = st.number_input("Parking spots", min_value=0, max_value=5, value=1)

    with col2:
        mainroad = st.selectbox("On main road?", ["yes", "no"])
        guestroom = st.selectbox("Has guest room?", ["yes", "no"])
        basement = st.selectbox("Has basement?", ["yes", "no"])
        hotwaterheating = st.selectbox("Has hot water heating?", ["yes", "no"])
        airconditioning = st.selectbox("Has air conditioning?", ["yes", "no"])

    prefarea = st.selectbox("In preferred area?", ["yes", "no"])
    furnishingstatus = st.selectbox(
        "Furnishing status", ["furnished", "semi-furnished", "unfurnished"]
    )

    submitted = st.form_submit_button("Predict Price", use_container_width=True)

if submitted:
    features = {
        "area": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "stories": stories,
        "mainroad": mainroad,
        "guestroom": guestroom,
        "basement": basement,
        "hotwaterheating": hotwaterheating,
        "airconditioning": airconditioning,
        "parking": parking,
        "prefarea": prefarea,
        "furnishingstatus": furnishingstatus,
    }

    try:
        price = predict_price(features)
        insert_prediction(features, price)

        st.success(f"### Estimated Price: ₹ {price:,.0f}")

        metrics = get_model_metrics()
        if metrics:
            m1, m2, m3 = st.columns(3)
            m1.metric("Model R²", f"{metrics.get('r2', 0):.3f}")
            m2.metric("MAE", f"₹{metrics.get('mae', 0):,.0f}")
            m3.metric("RMSE", f"₹{metrics.get('rmse', 0):,.0f}")

        st.caption("This prediction has been saved to your prediction history.")
    except FileNotFoundError as e:
        st.error(str(e))

st.divider()
st.info("Use the sidebar to view the **Dashboard** or your **Prediction History**.")
