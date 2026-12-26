"""Measure the saved models on the 10,000 MNIST test images.

`train.py` calls this automatically. To run it alone:

    python -m src.models.evaluate
"""

from __future__ import annotations

import sys

import cv2
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.data.load_dataset import load_mnist
from src.data.preprocess import normalize_pixels, preprocess_image
from src.data.synthetic import CLEAR_GAPS, TIGHT_GAPS, compose_number
from src.models.predict import Models, load_models, read_numbers
from src.utils.helpers import (
    ARTIFACTS_DIR,
    HISTORY_PATH,
    METRICS_PATH,
    DigitAppError,
    load_json,
    save_json,
)

EMERALD, AMBER, INK, GRID = "#0B7A55", "#D48300", "#17211D", "#DFE5E2"


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Calculate every score shown on the Model Performance page."""
    labels = list(range(10))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    options = {"labels": labels, "zero_division": 0, "digits": 4}
    return {
        "test_images": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, output_dict=True, **options
        ),
        "classification_report_text": classification_report(y_true, y_pred, **options),
    }


def pipeline_accuracy(model, images: np.ndarray, labels: np.ndarray) -> float:
    """Accuracy when test images go through the app's own preprocessing.

    Each test image is turned into a large dark-on-light picture, like an
    upload, and then has to survive the full pipeline.
    """
    pictures = (
        cv2.resize(255 - image, (280, 280), interpolation=cv2.INTER_CUBIC) for image in images
    )
    pixels = np.stack([preprocess_image(picture).pixels for picture in pictures])
    predicted = model.predict(normalize_pixels(pixels), batch_size=256, verbose=0).argmax(axis=1)
    return float(accuracy_score(labels, predicted))


def number_accuracy(models: Models, images: np.ndarray, labels: np.ndarray) -> list[dict]:
    """Score whole numbers, built by placing test digits side by side.

    A number only counts as correct when every digit is right and none is
    missing or added, so long numbers are much harder than short ones.
    """
    rng = np.random.default_rng(2024)
    results = []
    for length, count in ((1, 1000), (2, 300), (3, 300), (5, 200), (10, 100)):
        row = {"digits": length, "numbers": count}
        for name, gaps in (("spaced", CLEAR_GAPS), ("touching", TIGHT_GAPS)):
            if length == 1 and name == "touching":
                continue  # A single digit has no neighbour to touch.
            right = 0
            for _ in range(count):
                number = compose_number(images, labels, length, gaps, rng)
                reading = read_numbers(models, 255 - number.ink)
                right += [n.text for n in reading.numbers] == [number.text]
            row[name] = right / count
        results.append(row)
        print(f"  {length:>2} digits: " + ", ".join(
            f"{name} {row[name]:.1%}" for name in ("spaced", "touching") if name in row
        ))
    return results


def save_figures(metrics: dict, history: dict | None) -> None:
    """Write PNG versions of the charts for the README and reports."""
    import matplotlib

    matplotlib.use("Agg")  # Draw to files; no window is needed.
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": GRID,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK,
            "ytick.color": INK,
        }
    )

    if history:
        epochs = range(1, len(history["loss"]) + 1)
        figure, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
        for axis, name in zip(axes, ("accuracy", "loss")):
            axis.plot(epochs, history[name], color=AMBER, linewidth=2, label="Training")
            axis.plot(epochs, history[f"val_{name}"], color=EMERALD, linewidth=2, label="Validation")
            axis.set_title(name.capitalize(), loc="left", fontweight="bold")
            axis.set_xlabel("Epoch")
            axis.grid(axis="y", color=GRID)
            axis.xaxis.get_major_locator().set_params(integer=True)
            axis.legend(frameon=False)
        figure.savefig(ARTIFACTS_DIR / "training_curves.png", dpi=150)
        plt.close(figure)

    matrix = np.array(metrics["confusion_matrix"])
    figure, axis = plt.subplots(figsize=(6.4, 6), layout="constrained")
    # Colour by share of the row on a square-root scale, so rare mistakes stay visible.
    shares = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    axis.imshow(np.sqrt(shares), cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "emerald", ["#FFFFFF", "#A9DCC6", EMERALD]))
    for (row, column), value in np.ndenumerate(matrix):
        if value:
            axis.text(column, row, value, ha="center", va="center", fontsize=9,
                      color="white" if row == column else INK)
    axis.set(xlabel="Predicted digit", ylabel="True digit", xticks=range(10), yticks=range(10))
    axis.set_title("Confusion matrix, 10,000 test images", loc="left", fontweight="bold")
    axis.spines[:].set_visible(False)
    axis.tick_params(length=0)
    figure.savefig(ARTIFACTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(figure)


def evaluate_and_save() -> dict:
    """Evaluate the saved model file and write metrics.json and the figures."""
    print("\nEvaluating the saved model on the test set ...")
    models = load_models()
    model = models.digit
    _, (x_test, y_test) = load_mnist()
    probabilities = model.predict(normalize_pixels(x_test), batch_size=256, verbose=0)
    predicted = probabilities.argmax(axis=1)

    metrics = compute_metrics(y_test, predicted)
    picked = np.clip(probabilities[np.arange(len(y_test)), y_test], 1e-7, 1.0)
    metrics["test_loss"] = float(-np.log(picked).mean())
    metrics["pipeline_accuracy"] = pipeline_accuracy(model, x_test, y_test)
    print("Reading whole numbers built from test digits ...")
    metrics["number_accuracy"] = number_accuracy(models, x_test, y_test)
    metrics["mistakes"] = [
        {
            "index": int(i),
            "true": int(y_test[i]),
            "predicted": int(predicted[i]),
            "confidence": float(probabilities[i].max()),
        }
        for i in np.flatnonzero(predicted != y_test)
    ]
    save_json(metrics, METRICS_PATH)
    save_figures(metrics, load_json(HISTORY_PATH))

    print(metrics["classification_report_text"])
    print(f"Test accuracy:                      {metrics['accuracy']:.2%}")
    print(f"Test loss:                          {metrics['test_loss']:.4f}")
    print(f"Accuracy through app preprocessing: {metrics['pipeline_accuracy']:.2%}")
    return metrics


if __name__ == "__main__":
    try:
        evaluate_and_save()
    except DigitAppError as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1)
