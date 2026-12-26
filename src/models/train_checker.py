"""Train the digit checker, which recognises correctly separated digits.

`train.py` calls this after training the digit CNN.
"""

from __future__ import annotations

import keras
import numpy as np

from src.data.practice import PracticePieces
from src.data.preprocess import normalize_pixels
from src.models.cnn_model import build_checker
from src.utils.helpers import CHECKER_PATH


def train_checker(train: PracticePieces, validation: PracticePieces, seed: int = 42) -> dict:
    """Train on numbers made from training digits only, then save the model."""
    keras.utils.set_random_seed(seed)
    print(f"\nTraining the digit checker on {len(train.pixels):,} pieces ...")
    model = build_checker()
    model.compile(keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=["accuracy"])
    result = model.fit(
        normalize_pixels(train.pixels),
        train.is_digit.astype(np.float32),
        validation_data=(
            normalize_pixels(validation.pixels),
            validation.is_digit.astype(np.float32),
        ),
        batch_size=256,
        epochs=8,
        verbose=2,
        callbacks=[
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=1),
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=2, restore_best_weights=True
            ),
        ],
    )
    final_model = build_checker()
    final_model.set_weights(model.get_weights())
    final_model.save(CHECKER_PATH)
    print(f"Saved the digit checker to {CHECKER_PATH}")
    best = int(np.argmin(result.history["val_loss"]))
    return {
        "training_pieces": len(train.pixels),
        "validation_accuracy": float(result.history["val_accuracy"][best]),
    }
