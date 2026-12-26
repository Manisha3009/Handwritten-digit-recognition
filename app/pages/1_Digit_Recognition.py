"""Draw a number of any length and have the model read it."""

import sys
from pathlib import Path

# Streamlit only adds the app folder to the path; this adds the project folder.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from app.components.canvas import PAPERS, add_row, clear_canvas, drawing_canvas
from app.components.recognition import recognise, row_choice, show_result
from app.components.ui import card, friendly_errors, placeholder, setup_page

RESULT_KEY = "drawing_result"


def clear() -> None:
    clear_canvas()
    st.session_state.pop(RESULT_KEY, None)


setup_page(
    "Draw a number",
    "Write one digit or many, from left to right. Leave a small gap between digits if you can.",
)

with card("canvas"):
    with st.container(horizontal=True, gap="large"):
        paper = st.segmented_control(
            "Paper", list(PAPERS), default=next(iter(PAPERS)), required=True, on_change=clear
        )
        stroke_width = st.slider("Pen width", 6, 30, 14, width=220)
    drawing = drawing_canvas(paper, stroke_width)
    with st.container(horizontal=True):
        predict = st.button("Predict", type="primary", icon=":material/search:", width=150)
        st.button("Clear", icon=":material/ink_eraser:", on_click=clear)
        st.button("Add a row", icon=":material/add:", on_click=add_row)
    join = row_choice()

with card("result"):
    if predict:
        st.session_state.pop(RESULT_KEY, None)
        if drawing is None:
            st.warning("The canvas is empty. Draw a number first.", icon=":material/draw:")
        else:
            with friendly_errors():
                st.session_state[RESULT_KEY] = recognise(drawing, "Drawing", join)
    result = st.session_state.get(RESULT_KEY)
    if result:
        show_result(result, join)
    else:
        placeholder("No prediction yet", "Draw a number, then select Predict.")
