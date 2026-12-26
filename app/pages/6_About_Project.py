"""What the project is and how it is built."""

import sys
from pathlib import Path

# Streamlit only adds the app folder to the path; this adds the project folder.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from app.components.ui import card, setup_page
from src.utils.helpers import HISTORY_PATH, load_json

setup_page("About the project", "How the app is built, what it is good at, and where it can fail.")
history = load_json(HISTORY_PATH) or {}

with card("model"):
    st.subheader("The network", anchor=False)
    size = f" It has {history['parameters']:,} trainable weights." if history else ""
    st.write(
        "The digit model is a convolutional neural network built with TensorFlow and Keras and trained "
        f"from scratch on MNIST.{size}"
    )
    st.markdown(
        """
| Stage | Layers | What it does |
| --- | --- | --- |
| Input | 28 x 28 x 1 | One grayscale digit |
| Block 1 | 2 convolutions with 32 filters, ReLU, max pooling, dropout | Finds edges and strokes |
| Block 2 | 2 convolutions with 64 filters, ReLU, max pooling, dropout | Finds curves, loops and corners |
| Classifier | Flatten, 128 neurons with ReLU, dropout | Combines the features |
| Output | 10 neurons with softmax | One probability for each digit |
"""
    )

with card("splitting"):
    st.subheader("How numbers are split", anchor=False)
    st.markdown(
        """
1. The ink is cut into small pieces, on purpose too many, along paths that cross little ink.
2. Every way to join neighbouring pieces becomes a candidate digit.
3. A second small network, the digit checker, scores whether a candidate is exactly one whole digit.
   The digit network scores how clearly it can be read.
4. The app keeps the combination with the best total score, so the number of digits does not matter.
"""
    )

with card("limits"):
    st.subheader("What to expect", anchor=False)
    st.markdown(
        """
- **Leave small gaps.** Digits that touch are split too, but less reliably.
- **Long numbers are harder.** Every digit is another chance for a mistake.
- **Digits only.** Minus signs, commas and decimal points are not understood.
- **It always answers 0 to 9.** A letter or a doodle still gets a digit, sometimes with high
  confidence, because the model has never seen anything else.
- **Confidence is not a guarantee.** It is the model's own score, and it can be confidently wrong.
- **Clear photos work best.** Lined paper, strong shadows and busy backgrounds can confuse it.
"""
    )

with card("stack"):
    st.subheader("Built with", anchor=False)
    st.markdown(
        """
- **Model:** TensorFlow, Keras, scikit-learn
- **Images:** OpenCV, Pillow, NumPy
- **App:** Streamlit, streamlit-drawable-canvas
- **Charts:** Plotly in the app, Matplotlib for the saved figures
- **Data:** MNIST, by Yann LeCun, Corinna Cortes and Christopher J.C. Burges
"""
    )
    st.caption("Drawings and uploads are processed in memory and are not saved by the app.")
