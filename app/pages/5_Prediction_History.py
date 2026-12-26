"""Predictions made in this browser session."""

import sys
from pathlib import Path

# Streamlit only adds the app folder to the path; this adds the project folder.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import streamlit as st

from app.components import theme
from app.components.recognition import get_history
from app.components.ui import (
    card,
    data_uri,
    format_confidence,
    placeholder,
    setup_page,
    tiles,
)

setup_page(
    "Prediction history", "Your predictions since you opened the app. Only you can see them."
)
history = get_history()
if not history:
    placeholder("No predictions yet", "Draw or upload a number and it will appear here.")
    if st.button("Draw a number", type="primary", icon=":material/draw:"):
        st.switch_page("pages/1_Digit_Recognition.py")
    st.stop()

average = sum(item["confidence"] for item in history) / len(history)
tiles(
    [
        (str(len(history)), "prediction" if len(history) == 1 else "predictions", "grey"),
        (format_confidence(average), "average confidence", "mint"),
    ]
)
table = pd.DataFrame(
    {
        "Image": [data_uri(item["pixels"]) for item in history],
        "Predicted number": [item["number"] for item in history],
        "Confidence": [item["confidence"] for item in history],
        "Source": [item["source"] for item in history],
        "Time": [item["time"].strftime("%Y-%m-%d %H:%M:%S") for item in history],
    }
)
with card("history"):
    st.dataframe(
        table, hide_index=True, row_height=60,
        column_config={
            "Image": st.column_config.ImageColumn("First 5 digits", width=280),
            "Confidence": st.column_config.ProgressColumn(
                format="percent", min_value=0, max_value=1, color=theme.current().accent
            ),
        },
    )
    with st.container(horizontal=True):
        st.download_button(
            "Download CSV",
            table.drop(columns="Image").to_csv(index=False).encode("utf-8"),
            file_name="number_predictions.csv", mime="text/csv", icon=":material/download:",
        )
        with st.popover("Clear history", icon=":material/delete:"):
            st.write("This removes every prediction in the list.")
            if st.button("Clear all", type="primary"):
                history.clear()
                st.rerun()
st.caption("Reloading the browser tab also clears the list. Download the CSV to keep it.")
