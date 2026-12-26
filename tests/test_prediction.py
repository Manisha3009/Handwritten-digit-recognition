"""Tests for the trained models. They use the real files in artifacts/."""

import cv2
import numpy as np
import pytest

from src.data.preprocess import preprocess_image
from src.models.predict import load_model_file, load_models, predict_probabilities, read_numbers
from src.utils.helpers import (
    CHECKER_PATH,
    METRICS_PATH,
    MODEL_PATH,
    SAMPLES_DIR,
    EmptyImageError,
    ModelLoadError,
    ModelNotFoundError,
    PredictionError,
    load_json,
)

SAMPLES = sorted(SAMPLES_DIR.glob("mnist_*.png"))
needs_models = pytest.mark.skipif(
    not (MODEL_PATH.is_file() and CHECKER_PATH.is_file()),
    reason="Train the models first: python -m src.models.train",
)


@pytest.fixture(scope="module")
def models():
    return load_models()


def load(path):
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)


def number_on(path):
    """mnist_42_dark_on_light.png shows 42."""
    return path.name.split("_")[1]


def texts(reading):
    return [number.text for number in reading.numbers]


def sample(text):
    return load(next(path for path in SAMPLES if number_on(path) == text))


# Model loading -------------------------------------------------------------


@needs_models
def test_models_load_with_the_expected_shapes(models):
    assert models.digit.input_shape == models.checker.input_shape == (None, 28, 28, 1)
    assert models.digit.output_shape == (None, 10)
    assert models.checker.output_shape == (None, 1)


def test_missing_model_is_reported(tmp_path):
    with pytest.raises(ModelNotFoundError, match="src.models.train"):
        load_model_file(tmp_path / "missing.keras", 10)


def test_damaged_model_is_reported(tmp_path):
    path = tmp_path / "damaged.keras"
    path.write_bytes(b"not a model")
    with pytest.raises(ModelLoadError):
        load_model_file(path, 10)


@needs_models
def test_wrong_model_is_reported():
    with pytest.raises(ModelLoadError, match="does not contain"):
        load_model_file(CHECKER_PATH, 10)


# Reading numbers -----------------------------------------------------------


@needs_models
@pytest.mark.parametrize("path", SAMPLES, ids=lambda path: path.stem)
def test_samples_are_read(models, path):
    assert texts(read_numbers(models, load(path))) == [number_on(path)]


@needs_models
def test_colours_can_be_swapped(models):
    assert texts(read_numbers(models, 255 - sample("305"))) == ["305"]


@needs_models
def test_a_very_long_number_is_read(models):
    """Fifty digits: there is no built-in limit."""
    long_picture = np.hstack([sample("9071563284")] * 5)
    assert texts(read_numbers(models, long_picture)) == ["9071563284" * 5]


@needs_models
def test_rows_are_separate_and_can_be_joined(models):
    top, bottom = sample("42"), sample("8127")
    page = np.full((top.shape[0] + bottom.shape[0], bottom.shape[1]), 255, np.uint8)
    page[: top.shape[0], : top.shape[1]] = top
    page[top.shape[0] :] = bottom
    reading = read_numbers(models, page)
    assert texts(reading) == ["42", "8127"]
    assert reading.joined().text == "428127"


@needs_models
def test_a_plain_one_is_not_flagged_as_unclear(models):
    page = np.full((300, 300), 255, np.uint8)
    cv2.line(page, (152, 60), (148, 240), 0, 14, cv2.LINE_AA)
    number = read_numbers(models, page).numbers[0]
    assert number.text == "1"
    assert not number.is_uncertain


@needs_models
def test_blank_image_is_reported(models):
    with pytest.raises(EmptyImageError):
        read_numbers(models, np.full((300, 300), 255, np.uint8))


# Probabilities -------------------------------------------------------------


@needs_models
def test_probabilities_are_valid_and_match_the_answer(models):
    number = read_numbers(models, sample("8127")).numbers[0]
    for digit in number.digits:
        assert digit.probabilities.shape == (10,)
        assert (digit.probabilities >= 0).all()
        assert digit.probabilities.sum() == pytest.approx(1.0, abs=1e-9)
        assert digit.digit == digit.probabilities.argmax()
        assert digit.confidence == digit.probabilities.max()
        assert digit.runner_up != digit.digit
        assert 0 <= digit.clarity <= 1
    assert number.confidence == pytest.approx(np.prod([d.confidence for d in number.digits]))


@needs_models
def test_confidence_is_the_models_own_output(models):
    processed = preprocess_image(sample("6"))
    raw = models.digit.predict(processed.model_input, verbose=0)[0]
    probabilities = predict_probabilities(models.digit, processed.pixels)[0]
    np.testing.assert_allclose(probabilities, raw, atol=1e-5)


@needs_models
def test_wrong_input_size_is_reported(models):
    with pytest.raises(PredictionError):
        predict_probabilities(models.digit, np.zeros((1, 32, 32), np.uint8))


@needs_models
def test_saved_metrics_are_consistent():
    metrics = load_json(METRICS_PATH)
    matrix = np.array(metrics["confusion_matrix"])
    assert matrix.sum() == metrics["test_images"] == 10_000
    assert np.trace(matrix) / matrix.sum() == pytest.approx(metrics["accuracy"])
    assert len(metrics["mistakes"]) == matrix.sum() - np.trace(matrix)
    assert [row["digits"] for row in metrics["number_accuracy"]] == [1, 2, 3, 5, 10]
