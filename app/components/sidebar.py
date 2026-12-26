"""The navigation shown on every page."""

from __future__ import annotations

import streamlit as st

from app.components.theme_switch import theme_switch

PAGES = [
    ("Home.py", "Home", ":material/home:"),
    ("pages/1_Digit_Recognition.py", "Draw a number", ":material/draw:"),
    ("pages/2_Upload_Image.py", "Upload an image", ":material/upload:"),
    ("pages/3_Model_Performance.py", "Model performance", ":material/monitoring:"),
    ("pages/4_Dataset_Explorer.py", "Dataset explorer", ":material/grid_view:"),
    ("pages/5_Prediction_History.py", "Prediction history", ":material/history:"),
    ("pages/6_About_Project.py", "About the project", ":material/info:"),
]


def render_sidebar() -> None:
    with st.sidebar:
        st.html('<div class="brand">AI Handwritten Digits Recognition</div>')
        for path, label, icon in PAGES:
            st.page_link(path, label=label, icon=icon)
        st.space("small")
        theme_switch([_address(path) for path, _, _ in PAGES])


def _address(path: str) -> str:
    """pages/1_Digit_Recognition.py -> Digit_Recognition, and Home.py -> nothing."""
    if path == "Home.py":
        return ""
    return path.removeprefix("pages/").removesuffix(".py").split("_", 1)[1]
