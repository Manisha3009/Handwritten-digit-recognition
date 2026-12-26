"""The drawing canvas."""

from __future__ import annotations

import numpy as np
import streamlit as st
from streamlit_drawable_canvas import st_canvas

WIDE, NARROW = 760, 300  # Computer and phone.
FIRST_ROW, EXTRA_ROW = 300, 220  # Heights in pixels.
INK, PAPER = "#17211D", "#FFFFFF"  # The same in both themes, like real paper.
PAPERS = {
    "Dark ink on light": (INK, PAPER),
    "Light ink on dark": (PAPER, INK),
}


def _state() -> dict:
    """What must survive when the canvas is replaced by a larger or blank one."""
    return st.session_state.setdefault(
        "canvas", {"version": 0, "rows": 1, "start": None, "latest": None, "image": None}
    )


def drawing_canvas(paper: str, stroke_width: int) -> np.ndarray | None:
    """Show the canvas. Returns the drawing as RGBA, or None while it is blank."""
    state = _state()
    stroke, background = PAPERS[paper]
    on_phone = "Mobi" in st.context.headers.get("User-Agent", "")
    result = st_canvas(
        stroke_width=stroke_width,
        stroke_color=stroke,
        background_color=background,
        width=NARROW if on_phone else WIDE,
        height=FIRST_ROW + EXTRA_ROW * (state["rows"] - 1),
        drawing_mode="freedraw",
        initial_drawing=state["start"],
        return_image_data=True,
        key=f"canvas-{state['version']}",
    )
    state["latest"] = result.json_data
    if not (result.json_data or {}).get("objects"):
        return None
    if result.image_data is None:
        # After "Add a row" the browser sends no picture until the next stroke.
        return state["image"]
    state["image"] = result.image_data
    return result.image_data


def add_row() -> None:
    """Make the canvas taller and put the current drawing back on it."""
    state = _state()
    if state["image"] is not None:
        # The new row is blank paper, so repeat the colour of the bottom corner.
        state["image"] = np.concatenate(
            [state["image"], np.tile(state["image"][-1:, -1:], (EXTRA_ROW, state["image"].shape[1], 1))]
        )
    state.update(version=state["version"] + 1, rows=state["rows"] + 1, start=state["latest"])


def clear_canvas() -> None:
    """A new version makes Streamlit replace the canvas with a blank one."""
    _state().update(version=_state()["version"] + 1, rows=1, start=None, latest=None, image=None)
