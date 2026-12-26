"""Home page. Start the app with: streamlit run app/Home.py"""

import sys
from pathlib import Path

# Streamlit only adds the app folder to the path; this adds the project folder.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import streamlit as st

from app.components import theme
from app.components.ui import data_uri, enlarge, setup_page, tiles, tint
from src.utils.helpers import METRICS_PATH, SAMPLES_DIR, load_json

setup_page("Home")

colours = theme.current()
HERO = [
    ("mnist_7_light_on_dark.png", colours.mint_soft, colours.accent),
    ("mnist_3_light_on_dark.png", colours.amber_soft, colours.amber_text),
    ("mnist_5_light_on_dark.png", colours.coral_soft, colours.coral_text),
    ("mnist_2_light_on_dark.png", colours.panel, colours.panel_bar),
]
art = ""
for filename, paper, ink in HERO:
    picture = cv2.imread(str(SAMPLES_DIR / filename), cv2.IMREAD_GRAYSCALE)
    if picture is not None:
        pixels = cv2.resize(picture, (28, 28), interpolation=cv2.INTER_AREA)
        art += f'<img src="{data_uri(tint(enlarge(pixels), paper, ink))}" alt="">'

st.html(
    f"""<div class="hero"><div>
    <h1>AI Handwritten Digits Recognition</h1>
    <p>Draw a number or upload a photo of one. It can have one digit, three digits or as many
    as you like. Neural networks trained on real handwriting read it digit by digit.</p>
    </div><div class="art">{art}</div></div>"""
)
with st.container(horizontal=True):
    if st.button("Start recognition", type="primary", icon=":material/draw:"):
        st.switch_page("pages/1_Digit_Recognition.py")
    if st.button("Upload an image", icon=":material/upload:"):
        st.switch_page("pages/2_Upload_Image.py")

st.header("How it works", anchor=False)
st.html(
    """<div class="steps">
    <div class="step"><b>1. You write a number</b><span>Draw with a mouse or finger, or upload
    a PNG or JPG. Dark ink on light paper and light ink on dark both work.</span></div>
    <div class="step"><b>2. It is split into digits</b><span>The app removes noise, finds
    each digit, even when two touch, and resizes it to 28 x 28 pixels.</span></div>
    <div class="step"><b>3. The network reads them</b><span>A convolutional neural network looks
    for strokes, curves and loops, then scores each digit from 0 to 9.</span></div>
    <div class="step"><b>4. You see the answer</b><span>You get the whole number, the
    confidence, and the details of every single digit.</span></div>
    </div>"""
)

metrics = load_json(METRICS_PATH)
if metrics:
    st.header("Measured results", anchor=False)
    tiles(
        [
            (f"{metrics['accuracy']:.2%}", "accuracy on single MNIST digits", "mint"),
            (f"{metrics['test_images']:,}", "test digits it had never seen", "grey"),
            (f"{len(metrics['mistakes'])}", "of those were read wrongly", "coral"),
        ]
    )
else:
    st.info("The model has not been trained yet. Run: python -m src.models.train")
