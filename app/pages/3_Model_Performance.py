"""How the model learned, and how well it does on unseen images."""

import sys
from pathlib import Path

# Streamlit only adds the app folder to the path; this adds the project folder.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import streamlit as st

from app.components.charts import confusion_chart, history_chart, number_chart, show_chart
from app.components.dataset import get_mnist
from app.components.ui import card, digit_grid, friendly_errors, setup_page, tiles
from src.utils.helpers import HISTORY_PATH, METRICS_PATH, load_json

setup_page(
    "Model performance", "Every number here was measured when the model was trained and tested."
)
history, metrics = load_json(HISTORY_PATH), load_json(METRICS_PATH)
if not history or not metrics:
    st.info(
        "There are no results yet. Train the model first: python -m src.models.train",
        icon=":material/model_training:",
    )
    st.stop()

st.header("Single digits, test set", anchor=False)
tiles(
    [
        (f"{metrics['accuracy']:.2%}", "Accuracy", "mint"),
        (f"{metrics['precision_macro']:.2%}", "Precision", "grey"),
        (f"{metrics['recall_macro']:.2%}", "Recall", "amber"),
        (f"{metrics['f1_macro']:.2%}", "F1-score", "coral"),
    ]
)
st.caption(
    f"{metrics['test_images']:,} test images. Precision, recall and F1 are averages over the ten "
    f"digits. When the same images go through the app's own cleaning steps first, accuracy is "
    f"{metrics['pipeline_accuracy']:.2%}."
)

numbers, training, confusion, report, mistakes = st.tabs(
    ["Whole numbers", "Training", "Confusion matrix", "Classification report", "Mistakes"]
)

with numbers, card("numbers"):
    st.subheader("Whole numbers read without a single error", anchor=False)
    st.write(
        "These numbers were built by placing MNIST test digits side by side. One wrong, missing or "
        "extra digit makes the whole number wrong, so longer numbers are harder. Digits that touch "
        "are harder still."
    )
    show_chart(number_chart(metrics["number_accuracy"]), key="numbers")

with training:
    best = history["best_epoch"] - 1
    tiles(
        [
            (f"{history['accuracy'][best]:.2%}", "Training accuracy", "amber"),
            (f"{history['val_accuracy'][best]:.2%}", "Validation accuracy", "grey"),
            (f"{history['loss'][best]:.4f}", "Training loss", "amber"),
            (f"{history['val_loss'][best]:.4f}", "Validation loss", "grey"),
        ]
    )
    st.caption(
        f"Values from epoch {history['best_epoch']} of {history['epochs_run']}, the one with the "
        "lowest validation loss. The saved model uses its weights."
    )
    accuracy_column, loss_column = st.columns(2, gap="medium")
    with accuracy_column, card("accuracy"):
        st.subheader("Accuracy", anchor=False)
        show_chart(history_chart(history, "accuracy"), key="accuracy")
    with loss_column, card("loss"):
        st.subheader("Loss", anchor=False)
        show_chart(history_chart(history, "loss"), key="loss")
    st.info(
        "Training scores look worse than validation scores on purpose. During training the images "
        "are randomly shifted, turned and zoomed, and dropout switches off part of the network. "
        "Validation uses clean images and the whole network.",
        icon=":material/lightbulb:",
    )

with confusion, card("confusion"):
    st.subheader("Which digits get mixed up", anchor=False)
    st.write(
        "Each row is a true digit and each column is the model's answer. Green cells are correct. "
        "Coral cells are mistakes, and a stronger coral means more of them."
    )
    show_chart(confusion_chart(metrics["confusion_matrix"]), key="confusion")

with report, card("report"):
    st.subheader("Scores for each digit", anchor=False)
    rows = [
        {
            "Digit": str(digit),
            "Precision": values["precision"] * 100,
            "Recall": values["recall"] * 100,
            "F1-score": values["f1-score"] * 100,
            "Test images": int(values["support"]),
        }
        for digit in range(10)
        for values in [metrics["classification_report"][str(digit)]]
    ]
    percent = st.column_config.NumberColumn(format="%.2f%%")
    st.dataframe(
        pd.DataFrame(rows), hide_index=True, height=388,
        column_config={"Precision": percent, "Recall": percent, "F1-score": percent},
    )
    st.markdown(
        "- **Precision:** when the model says 7, how often it really is a 7.\n"
        "- **Recall:** of all the real 7s, how many the model found.\n"
        "- **F1-score:** one number that balances precision and recall."
    )

with mistakes, card("mistakes"):
    wrong = metrics["mistakes"]
    st.subheader(f"The {len(wrong)} test images it read wrongly", anchor=False)
    st.write("Many of these are hard for people too.")
    if st.toggle("Show the images"):
        with friendly_errors(), st.spinner("Loading MNIST ..."):
            _, (x_test, _) = get_mnist()
            digit_grid(
                [x_test[item["index"]] for item in wrong],
                [f"{item['true']} read as {item['predicted']}" for item in wrong],
                [f"Handwritten {item['true']}" for item in wrong],
            )
