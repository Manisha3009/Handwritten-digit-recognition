"""Load the trained models and read numbers of any length."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from src.data.preprocess import extract_ink, normalize_pixels
from src.data.segment import best_path, cut_out, find_layout, list_candidates
from src.utils.helpers import (
    CHECKER_PATH,
    IMAGE_SIZE,
    LOW_CONFIDENCE_THRESHOLD,
    MODEL_PATH,
    NUM_CLASSES,
    ModelLoadError,
    ModelNotFoundError,
    PredictionError,
)

BATCH_SIZE = 256


@dataclass(frozen=True)
class Models:
    """The two networks that work together."""

    digit: object  # Which digit is it? Ten probabilities.
    checker: object  # Is this exactly one digit? One probability.


@dataclass(frozen=True)
class DigitReading:
    """One digit inside a number."""

    digit: int
    confidence: float  # 0 to 1, the softmax output for `digit`.
    probabilities: np.ndarray  # Ten values that add up to 1.
    clarity: float  # 0 to 1, how much the shape looks like one single digit.
    pixels: np.ndarray  # The 28 x 28 image the CNN received.
    box: tuple[int, int, int, int]  # left, top, right, bottom in the cleaned image.
    stands_alone: bool  # It is one separate shape, so no splitting was needed.

    @property
    def is_unclear(self) -> bool:
        """The shape may be a fragment, or more than one digit.

        A plain 1 looks like a piece of another digit, so a shape that stands
        alone is trusted, unless the checker firmly rejects it.
        """
        return self.clarity < (0.02 if self.stands_alone else LOW_CONFIDENCE_THRESHOLD)

    @property
    def is_uncertain(self) -> bool:
        return self.confidence < LOW_CONFIDENCE_THRESHOLD or self.is_unclear

    @property
    def runner_up(self) -> int:
        """The second most likely digit."""
        return int(np.argsort(self.probabilities)[-2])


@dataclass(frozen=True)
class NumberReading:
    """One row of digits, from left to right."""

    digits: list[DigitReading]

    @property
    def text(self) -> str:
        """The number as text, which keeps leading zeros and has no size limit."""
        return "".join(str(d.digit) for d in self.digits)

    @property
    def confidence(self) -> float:
        """The chance that every digit is right, if their errors are independent."""
        return float(np.prod([d.confidence for d in self.digits]))

    @property
    def is_uncertain(self) -> bool:
        return self.confidence < LOW_CONFIDENCE_THRESHOLD or any(
            d.is_uncertain for d in self.digits
        )


@dataclass(frozen=True)
class Reading:
    """Everything found in one picture."""

    numbers: list[NumberReading]  # One per row, from top to bottom.
    cleaned: np.ndarray  # The picture after cleaning, bright ink on black.
    was_inverted: bool

    def joined(self) -> NumberReading:
        """All rows as one long number."""
        return NumberReading([digit for number in self.numbers for digit in number.digits])


def load_model_file(path: Path | str, output_size: int):
    """Load a saved model and check that it fits this app."""
    path = Path(path)
    if not path.is_file():
        raise ModelNotFoundError(
            f"No trained model was found at {path.name}. "
            "Create it by running: python -m src.models.train"
        )
    try:
        import keras

        # Inference needs no optimizer. safe_mode blocks code hidden in model files.
        model = keras.saving.load_model(path, compile=False, safe_mode=True)
    except ImportError as error:
        raise ModelLoadError(
            "TensorFlow is not installed correctly. Run: pip install -r requirements.txt"
        ) from error
    except Exception as error:  # Keras raises many types for a damaged file.
        raise ModelLoadError(
            "The model file could not be loaded. It may be damaged or from another Keras "
            "version. Rebuild it by running: python -m src.models.train"
        ) from error
    expected = ((None, IMAGE_SIZE, IMAGE_SIZE, 1), (None, output_size))
    if (model.input_shape, model.output_shape) != expected:
        raise ModelLoadError(f"{path.name} does not contain the model this app needs.")
    return model


def load_models(digit_path: Path | str = MODEL_PATH, checker_path: Path | str = CHECKER_PATH) -> Models:
    return Models(load_model_file(digit_path, NUM_CLASSES), load_model_file(checker_path, 1))


def run_model(model, images: np.ndarray) -> np.ndarray:
    """Run a model on a stack of 28 x 28 images and return its raw output."""
    try:
        inputs = normalize_pixels(images)
        # Calling the model directly is faster than model.predict for a few images.
        outputs = [
            np.asarray(model(inputs[i : i + BATCH_SIZE], training=False))
            for i in range(0, len(inputs), BATCH_SIZE)
        ]
    except Exception as error:
        raise PredictionError("The model could not process this image. Please try again.") from error
    result = np.concatenate(outputs).astype(np.float64)
    if not np.isfinite(result).all():
        raise PredictionError("The model returned an invalid result. Please retrain it.")
    return result


def predict_probabilities(model, images: np.ndarray) -> np.ndarray:
    """Return ten probabilities for each 28 x 28 image."""
    probabilities = run_model(model, images)
    # Remove the tiny float32 rounding error so each row adds up to exactly 1.
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def read_ink(models: Models, ink: np.ndarray, mask: np.ndarray) -> list[NumberReading]:
    """Split cleaned ink into digits and read each one."""
    layout = find_layout(ink, mask)
    candidates = list_candidates(layout)
    images = np.stack([cut_out(layout, candidate) for candidate in candidates])
    probabilities = predict_probabilities(models.digit, images)
    clarity = run_model(models.checker, images)[:, 0]
    # A good split has shapes that are whole digits and are easy to recognise.
    scores = np.log(clarity + 1e-6) + np.log(probabilities.max(axis=1))

    numbers = []
    for row_number, row in enumerate(layout.rows):
        members = [i for i, c in enumerate(candidates) if c.row == row_number]
        path = best_path([candidates[i] for i in members], scores[members], len(row))
        numbers.append(
            NumberReading(
                [
                    DigitReading(
                        digit=int(probabilities[i].argmax()),
                        confidence=float(probabilities[i].max()),
                        probabilities=probabilities[i],
                        clarity=float(clarity[i]),
                        pixels=images[i],
                        box=candidates[i].box,
                        stands_alone=candidates[i].cuts == candidates[i].joins == 0,
                    )
                    for i in (members[step] for step in path)
                ]
            )
        )
    return numbers


def read_numbers(models: Models, image: Image.Image | np.ndarray) -> Reading:
    """Read every number in a drawing or picture."""
    ink, mask, was_inverted = extract_ink(image)
    cleaned = np.where(mask > 0, ink, 0).astype(np.uint8)
    return Reading(read_ink(models, ink, mask), cleaned, was_inverted)
