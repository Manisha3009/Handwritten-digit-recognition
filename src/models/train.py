"""Train both models on MNIST, save them, and evaluate them on the test set.

Run from the project folder:

    python -m src.models.train
"""

from __future__ import annotations

import argparse
import sys
import time

from src.utils.helpers import (  # Imported first: it sets the TensorFlow log level.
    HISTORY_PATH,
    MODEL_PATH,
    DigitAppError,
    save_json,
)

import keras
import numpy as np
import tensorflow as tf

from src.data.load_dataset import load_splits
from src.data.practice import make_practice_pieces
from src.data.preprocess import normalize_pixels, one_hot_labels
from src.models.cnn_model import build_augmenter, build_cnn, compile_model
from src.models.evaluate import evaluate_and_save
from src.models.train_checker import train_checker

PRACTICE_NUMBERS = 8_000


def make_training_pipeline(
    images: np.ndarray, labels: np.ndarray, batch_size: int, seed: int
) -> tf.data.Dataset:
    """Shuffle, batch and augment the training images."""
    augment = build_augmenter()
    x = normalize_pixels(images)
    y = one_hot_labels(labels)
    return (
        tf.data.Dataset.from_tensor_slices((x, y))
        .shuffle(len(x), seed=seed)
        .batch(batch_size)
        .map(
            lambda images, labels: (augment(images, training=True), labels),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
        .prefetch(tf.data.AUTOTUNE)
    )


def train(epochs: int = 15, batch_size: int = 128, seed: int = 42) -> dict:
    """Train both models, keep their best epochs, and write them to artifacts."""
    keras.utils.set_random_seed(seed)
    print("Loading MNIST ...")
    splits = load_splits(seed)
    print(
        f"  {len(splits.x_train):,} training, {len(splits.x_val):,} validation "
        f"and {len(splits.x_test):,} test images"
    )

    print("Building practice numbers and splitting them into digits (a few minutes) ...")
    practice = make_practice_pieces(splits.x_train, splits.y_train, PRACTICE_NUMBERS, seed)
    practice_val = make_practice_pieces(
        splits.x_val, splits.y_val, PRACTICE_NUMBERS // 8, seed + 1
    )
    # Digits cut out of a longer number look rougher than MNIST, so learn both.
    images = np.concatenate([splits.x_train, practice.pixels[practice.is_digit]])
    labels = np.concatenate([splits.y_train, practice.digits[practice.is_digit]])
    print(f"  {len(images) - len(splits.x_train):,} digits cut out of practice numbers added")

    model = compile_model(build_cnn())
    model.summary()
    callbacks = [
        # Lower the learning rate when validation loss stops improving.
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5),
        # Stop early, and go back to the weights of the best epoch.
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
    ]
    started = time.perf_counter()
    result = model.fit(
        make_training_pipeline(images, labels, batch_size, seed),
        validation_data=(normalize_pixels(splits.x_val), one_hot_labels(splits.y_val)),
        epochs=epochs,
        callbacks=callbacks,
        verbose=2,
    )
    seconds = time.perf_counter() - started

    # Copy the weights to an uncompiled model: without the optimizer's memory
    # the saved file is about a third of the size.
    final_model = build_cnn()
    final_model.set_weights(model.get_weights())
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    final_model.save(MODEL_PATH)

    metrics = {name: [float(v) for v in values] for name, values in result.history.items()}
    history = {
        **metrics,
        "best_epoch": metrics["val_loss"].index(min(metrics["val_loss"])) + 1,
        "epochs_run": len(metrics["loss"]),
        "batch_size": batch_size,
        "seed": seed,
        "training_seconds": round(seconds, 1),
        "training_images": len(splits.x_train),
        "cut_out_digits": len(images) - len(splits.x_train),
        "validation_images": len(splits.x_val),
        "parameters": int(final_model.count_params()),
        "tensorflow_version": tf.__version__,
        "keras_version": keras.__version__,
    }
    print(f"\nSaved the model to {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1e6:.1f} MB)")
    history["checker"] = train_checker(practice, practice_val, seed)
    save_json(history, HISTORY_PATH)
    return history


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the digit recognition CNN.")
    parser.add_argument("--epochs", type=int, default=15, help="maximum epochs (default 15)")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be at least 1")
    try:
        train(args.epochs, args.batch_size, args.seed)
        evaluate_and_save()
    except DigitAppError as error:
        print(f"\nError: {error}", file=sys.stderr)
        return 1
    print("\nDone. Start the app with: streamlit run app/Home.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
