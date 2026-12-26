"""Upload a picture of a number and have the model read it."""

import sys
from pathlib import Path

# Streamlit only adds the app folder to the path; this adds the project folder.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import hashlib

import streamlit as st

from app.components.recognition import recognise, row_choice, show_result
from app.components.ui import card, friendly_errors, placeholder, setup_page
from src.utils.helpers import MAX_UPLOAD_MB, SAMPLES_DIR
from src.utils.image_utils import read_image_bytes

RESULT_KEY = "upload_result"


def sample_name(filename: str) -> str:
    """mnist_7_dark_on_light.png -> 7, dark ink on light"""
    _, number, ink, _, paper = filename.removesuffix(".png").split("_")
    return f"{number}, {ink} ink on {paper}"


setup_page("Upload an image", "Use a photo or scan of a handwritten number of any length, on plain paper.")
left, right = st.columns([1, 1.15], gap="medium")

with left, card("upload"):
    upload = st.file_uploader(
        f"PNG, JPG or JPEG, up to {MAX_UPLOAD_MB:g} MB", type=["png", "jpg", "jpeg"]
    )
    samples = sorted((path.name for path in SAMPLES_DIR.glob("mnist_*.png")), key=lambda n: (len(n), n))
    sample = st.selectbox(
        "Or try a sample made from MNIST test digits", samples, index=None,
        format_func=sample_name, placeholder="Choose a sample", disabled=upload is not None,
    )
    data = None
    if upload:
        data = upload.getvalue()
    elif sample:
        data = (SAMPLES_DIR / sample).read_bytes()

    image = None
    if data is not None:
        with friendly_errors():
            image = read_image_bytes(data)
            st.image(image.convert("RGBA"), width="stretch")
            st.caption(f"Your image, {image.width} x {image.height} pixels.")
    join = row_choice()
    predict = st.button(
        "Predict number", type="primary", icon=":material/search:", width="stretch",
        disabled=image is None,
    )

with right, card("result"):
    # Remember which image a result belongs to, so an old one is never shown.
    fingerprint = hashlib.sha256(data).hexdigest() if data else None
    if predict and image is not None:
        with friendly_errors():
            result = recognise(image, "Upload" if upload else "Sample", join)
            st.session_state[RESULT_KEY] = (fingerprint, result)
    saved = st.session_state.get(RESULT_KEY)
    if saved and saved[0] == fingerprint:
        show_result(saved[1], join)
    else:
        placeholder("No prediction yet", "Choose an image, then select Predict number.")
