"""Model access, results and history, shared by the draw and upload pages."""

from __future__ import annotations

import html
from datetime import datetime
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import streamlit as st

from app.components.charts import probability_chart, show_chart
from app.components.ui import data_uri, digit_grid, format_confidence
from src.models.predict import NumberReading, Reading, load_models, read_numbers
from src.utils.helpers import CHECKER_PATH, MODEL_PATH

HISTORY_KEY = "prediction_history"
SEPARATE, JOINED = "Each row is a number", "All rows are one number"


@st.cache_resource(show_spinner="Loading the trained models ...")
def _load_models(modified: tuple[float, ...]):
    return load_models()


def get_models():
    """Load the models once. Retraining changes the file times, which reloads them."""
    paths = (MODEL_PATH, CHECKER_PATH)
    return _load_models(tuple(p.stat().st_mtime if p.is_file() else 0.0 for p in paths))


def row_choice() -> bool:
    """Ask how to read several rows. Returns True to join them."""
    choice = st.segmented_control(
        "If you write more than one row", [SEPARATE, JOINED], default=SEPARATE, required=True
    )
    return choice == JOINED


def numbers_in(reading: Reading, join: bool) -> list[NumberReading]:
    return [reading.joined()] if join else reading.numbers


def recognise(image, source: str, join: bool) -> Reading:
    """Read a picture and add its numbers to this visitor's history."""
    reading = read_numbers(get_models(), image)
    now = local_now()
    get_history()[:0] = [
        {
            "time": now,
            "source": source,
            "number": number.text,
            "confidence": number.confidence,
            "pixels": np.hstack([d.pixels for d in number.digits[:5]]),
        }
        for number in numbers_in(reading, join)
    ]
    return reading


def get_history() -> list[dict]:
    """History lives in the browser session, so visitors never see each other's."""
    return st.session_state.setdefault(HISTORY_KEY, [])


def local_now() -> datetime:
    """The visitor's local time, even when the server is in another country."""
    try:
        return datetime.now(ZoneInfo(st.context.timezone))
    except Exception:  # No timezone reported, or no timezone database on Windows.
        return datetime.now().astimezone()


def show_result(reading: Reading, join: bool) -> None:
    """Draw every number, then the details of each digit."""
    numbers = numbers_in(reading, join)
    for number in numbers:
        _show_number(number)

    digits = [digit for number in numbers for digit in number.digits]
    st.subheader("Digit by digit", anchor=False)
    digit_grid(
        [d.pixels for d in digits],
        [f"{d.digit}: {format_confidence(d.confidence).replace('over ', '>')}" for d in digits],
        [f"Processed image read as {d.digit}" for d in digits],
        unsure=[d.is_uncertain for d in digits],
    )
    if len(digits) > 1:
        position = st.selectbox(
            "Show probabilities for", range(len(digits)),
            format_func=lambda i: f"Digit {i + 1}: {digits[i].digit}",
            index=int(np.argmin([d.confidence for d in digits])),
        )
    else:
        position = 0
    st.markdown("**Probability for each digit, 0 to 9**")
    show_chart(probability_chart(digits[position].probabilities), key="probabilities")
    with st.expander("See how the picture was split"):
        st.image(_draw_boxes(reading), width="stretch", output_format="PNG")
        paper = "dark ink on light paper" if reading.was_inverted else "light ink on dark paper"
        st.caption(
            f"The cleaned picture, with a box around each digit. The app detected {paper}. "
            "Every box is then centred and resized to 28 x 28 pixels for the model."
        )


def _show_number(number: NumberReading) -> None:
    count = len(number.digits)
    weakest = min(number.digits, key=lambda d: (not d.is_uncertain, d.confidence))
    if number.is_uncertain:
        position = number.digits.index(weakest) + 1
        where = f" about digit {position}" if count > 1 else ""
        note = f"The model is unsure{where}. It could also be {weakest.runner_up}."
        if weakest.is_unclear:
            note = f"The model is unsure{where}. It does not look like one clear digit."
    elif count == 1 and weakest.probabilities[weakest.runner_up] >= 0.001:
        share = weakest.probabilities[weakest.runner_up]
        note = f"Next most likely: {weakest.runner_up} ({share:.1%})"
    else:
        note = "All digits are clear." if count > 1 else "No other digit came close."
    name = "Predicted digit" if count == 1 else f"Predicted number, {count} digits"
    size = "large" if count <= 4 else "medium" if count <= 9 else "small"
    st.html(
        f'<div class="result {size}{" unsure" if number.is_uncertain else ""}" role="status">'
        f'<div class="digit">{html.escape(number.text)}</div><div class="facts">'
        f'<div class="name">{name}</div>'
        f'<div class="confidence">Confidence: {format_confidence(number.confidence)}</div>'
        f'<div class="meter"><div style="width:{number.confidence:.1%}"></div></div>'
        f'<div class="note">{note}</div></div></div>'
    )


def _draw_boxes(reading: Reading) -> np.ndarray:
    """Outline every digit on the cleaned picture."""
    picture = cv2.cvtColor(reading.cleaned, cv2.COLOR_GRAY2RGB)
    line = max(1, round(min(picture.shape[:2]) / 150))
    colours = [(70, 200, 145), (245, 175, 60)]  # Alternate, so neighbours differ.
    for number in reading.numbers:
        for i, digit in enumerate(number.digits):
            left, top, right, bottom = digit.box
            cv2.rectangle(picture, (left, top), (right, bottom), colours[i % 2], line)
    return picture
