"""
prediction_history.py
----------------------
Streamlit page: lists every prediction the user has made, pulled straight
from the SQLite database, with an option to clear the history.
"""

import os
import sys

import pandas as pd
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "database"))

from database import init_db, fetch_all_predictions, clear_history  # noqa: E402

st.set_page_config(page_title="Prediction History", page_icon="🕓", layout="wide")
init_db()

st.title("🕓 Prediction History")

rows = fetch_all_predictions()

if not rows:
    st.info("You haven't made any predictions yet. Head to the home page to try one!")
else:
    df = pd.DataFrame([dict(r) for r in rows])
    df = df.rename(columns={
        "predicted_price": "Predicted Price (₹)",
        "created_at": "Date/Time",
    })

    st.write(f"**{len(df)} prediction(s) found**")
    st.dataframe(
        df.drop(columns=["id"]),
        use_container_width=True,
        hide_index=True,
    )

    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download history as CSV",
        data=csv,
        file_name="prediction_history.csv",
        mime="text/csv",
    )

    st.divider()
    if st.button("🗑️ Clear History", type="secondary"):
        clear_history()
        st.success("History cleared.")
        st.rerun()
