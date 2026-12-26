"""The CNN architecture."""

from __future__ import annotations

import keras
from keras import layers

from src.utils.helpers import IMAGE_SIZE, NUM_CLASSES


def build_cnn() -> keras.Model:
    """Two convolution blocks that find features, then a classifier."""
    return keras.Sequential(
        [
            layers.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 1), name="image"),
            # Block 1: edges and short strokes.
            layers.Conv2D(32, 3, padding="same", activation="relu", name="conv1a"),
            layers.Conv2D(32, 3, padding="same", activation="relu", name="conv1b"),
            layers.MaxPooling2D(2, name="pool1"),
            layers.Dropout(0.25, name="dropout1"),
            # Block 2: curves, loops and corners.
            layers.Conv2D(64, 3, padding="same", activation="relu", name="conv2a"),
            layers.Conv2D(64, 3, padding="same", activation="relu", name="conv2b"),
            layers.MaxPooling2D(2, name="pool2"),
            layers.Dropout(0.25, name="dropout2"),
            # Classifier.
            layers.Flatten(name="flatten"),
            layers.Dense(128, activation="relu", name="dense"),
            layers.Dropout(0.5, name="dropout3"),
            layers.Dense(NUM_CLASSES, activation="softmax", name="probabilities"),
        ],
        name="digit_cnn",
    )


def build_checker() -> keras.Model:
    """A small CNN that answers one question: is this exactly one whole digit?

    The digit CNN always answers 0 to 9, even for half a digit or for two
    digits stuck together. This model spots those, so numbers split correctly.
    """
    return keras.Sequential(
        [
            layers.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 1), name="image"),
            layers.Conv2D(24, 3, padding="same", activation="relu"),
            layers.MaxPooling2D(2),
            layers.Conv2D(48, 3, padding="same", activation="relu"),
            layers.MaxPooling2D(2),
            layers.Conv2D(64, 3, padding="same", activation="relu"),
            layers.Flatten(),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.4),
            layers.Dense(1, activation="sigmoid", name="one_digit"),
        ],
        name="digit_checker",
    )


def compile_model(model: keras.Model, learning_rate: float = 1e-3) -> keras.Model:
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_augmenter() -> keras.Sequential:
    """Small random shifts, turns and zooms, applied to training images only.

    Real drawings are messier than MNIST, so this makes the model less fussy.
    There are no flips, because a mirrored digit is no longer the same digit.
    """
    return keras.Sequential(
        [
            layers.RandomRotation(0.04, fill_mode="constant"),  # about 14 degrees
            layers.RandomTranslation(0.08, 0.08, fill_mode="constant"),
            layers.RandomZoom(0.1, fill_mode="constant"),
        ],
        name="augmentation",
    )
