"""Browse the MNIST images the model learned from."""

import sys
from pathlib import Path

# Streamlit only adds the app folder to the path; this adds the project folder.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from app.components.charts import class_count_chart, pixel_chart, show_chart
from app.components.dataset import get_mnist
from app.components.ui import card, digit_grid, friendly_errors, setup_page, tiles
from src.data.load_dataset import class_counts, sample_images

setup_page(
    "Dataset explorer",
    "MNIST is a public collection of 70,000 handwritten digits, and the models' only teacher.",
)
data = None
with friendly_errors():
    data = get_mnist()
if data is None:
    st.stop()
(x_train, y_train), (x_test, y_test) = data

tiles(
    [
        (f"{len(x_train):,}", "training images", "grey"),
        (f"{len(x_test):,}", "test images", "amber"),
        ("28 x 28", "pixels in each image", "mint"),
        ("10", "digit classes, 0 to 9", "coral"),
    ]
)

with card("samples"):
    st.subheader("Sample images", anchor=False)
    with st.container(horizontal=True, vertical_alignment="bottom"):
        split = st.segmented_control("Set", ["Training", "Test"], default="Training", required=True)
        choice = st.selectbox("Digit", ["All digits", *map(str, range(10))], width=160)
        if st.button("Show others", icon=":material/refresh:"):
            st.session_state.sample_seed = st.session_state.get("sample_seed", 0) + 1
    images, labels = (x_train, y_train) if split == "Training" else (x_test, y_test)
    picked, picked_labels = sample_images(
        images, labels, count=20,
        digit=None if choice == "All digits" else int(choice),
        seed=st.session_state.get("sample_seed", 0),
    )
    digit_grid(
        picked,
        [f"Label: {label}" for label in picked_labels],
        [f"Handwritten {label}" for label in picked_labels],
    )

counts, pixels = st.columns(2, gap="medium")
with counts, card("counts"):
    st.subheader("Images of each digit", anchor=False)
    show_chart(class_count_chart(class_counts(y_train), class_counts(y_test)), key="counts")
    st.caption("The digits are fairly balanced, so accuracy is a fair way to score the model.")
with pixels, card("pixels"):
    st.subheader(f"One image as numbers: a {picked_labels[0]}", anchor=False)
    show_chart(pixel_chart(picked[0]), key="pixels")
    st.caption("0 is background and 255 is full ink. Point at a square to read its value.")

with card("structure"):
    st.subheader("How the dataset is organised", anchor=False)
    st.markdown(
        """
| Part | Images | Used for |
| --- | --- | --- |
| Training | 54,000 | Adjusting the network's weights |
| Validation | 6,000 | Choosing the best epoch and learning rate |
| Test | 10,000 | One final, honest score |

The validation images are held back from MNIST's 60,000 training images, with the same share of
each digit. Every image is a 28 x 28 grid of brightness values and has one label, the digit it
shows. The digits are white on black, fitted into a 20 x 20 box and centred by their centre of
mass. The app prepares your drawings the same way.
"""
    )
