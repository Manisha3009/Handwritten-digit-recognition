"""Tests for reading, cleaning, resizing and normalizing images."""

import io

import cv2
import numpy as np
import pytest
from PIL import Image

from src.data.preprocess import normalize_pixels, one_hot_labels, preprocess_image
from src.utils import image_utils as iu
from src.utils.helpers import (
    EmptyImageError,
    ImageDimensionError,
    InvalidImageError,
    UnsupportedFormatError,
)


def make_seven(size=300, ink=0, paper=255, thickness=24, shift=(0, 0)):
    """Draw a simple 7 with OpenCV."""
    image = np.full((size, size), paper, np.uint8)
    points = np.array([[80, 70], [210, 70], [130, 240]]) + shift
    cv2.polylines(image, [points.reshape(-1, 1, 2)], False, ink, thickness, cv2.LINE_AA)
    return image


def encode(image, file_format="PNG"):
    buffer = io.BytesIO()
    image.save(buffer, format=file_format)
    return buffer.getvalue()


# Output format -------------------------------------------------------------


def test_output_has_the_shape_type_and_range_of_the_training_data():
    result = preprocess_image(make_seven())
    assert result.pixels.shape == (28, 28)
    assert result.pixels.dtype == np.uint8
    assert result.model_input.shape == (1, 28, 28, 1)
    assert result.model_input.dtype == np.float32
    assert result.model_input.min() == 0.0
    assert 0.9 < result.model_input.max() <= 1.0


def test_digit_fits_the_20_pixel_box_and_is_centred():
    pixels = preprocess_image(make_seven(shift=(60, 40))).pixels
    rows, columns = np.nonzero(pixels)
    assert max(np.ptp(rows), np.ptp(columns)) + 1 <= 20
    weights = pixels / pixels.sum()
    y, x = np.indices(pixels.shape)
    assert abs((y * weights).sum() - 13.5) <= 1
    assert abs((x * weights).sum() - 13.5) <= 1


# Colours, noise and lighting -----------------------------------------------


def test_black_on_white_and_white_on_black_give_the_same_result():
    dark_ink = preprocess_image(make_seven(ink=0, paper=255))
    light_ink = preprocess_image(make_seven(ink=255, paper=0))
    assert dark_ink.was_inverted and not light_ink.was_inverted
    np.testing.assert_array_equal(dark_ink.pixels, light_ink.pixels)


def test_grayscale_rgb_and_rgba_inputs_agree():
    gray = make_seven()
    rgb = np.dstack([gray] * 3)
    rgba = np.dstack([rgb, np.full_like(gray, 255)])
    expected = preprocess_image(gray).pixels
    for image in (rgb, rgba, Image.fromarray(rgb)):
        np.testing.assert_array_equal(preprocess_image(image).pixels, expected)


@pytest.mark.parametrize("ink", [0, 255])
def test_transparent_png_keeps_its_ink_visible(ink):
    alpha = 255 - make_seven()
    rgba = np.dstack([np.full_like(alpha, ink)] * 3 + [alpha])
    difference = cv2.absdiff(preprocess_image(rgba).pixels, preprocess_image(make_seven()).pixels)
    assert difference.mean() < 2


def test_specks_and_grain_are_removed():
    noisy = make_seven().astype(np.float32)
    noisy += np.random.default_rng(0).normal(0, 12, noisy.shape)
    noisy = np.clip(noisy, 0, 255).astype(np.uint8)
    cv2.circle(noisy, (20, 280), 3, 0, -1)
    difference = cv2.absdiff(preprocess_image(noisy).pixels, preprocess_image(make_seven()).pixels)
    assert difference.mean() < 6


def test_shadow_across_the_page_is_removed():
    shadow = np.linspace(1.0, 0.45, 300)[np.newaxis, :]
    shaded = (make_seven(ink=20) * shadow).astype(np.uint8)
    difference = cv2.absdiff(preprocess_image(shaded).pixels, preprocess_image(make_seven()).pixels)
    assert difference.mean() < 10


def test_thin_pen_lines_stay_visible():
    pixels = preprocess_image(make_seven(size=300, thickness=2)).pixels
    assert np.percentile(pixels[pixels > 0], 75) > 120


# Resizing and centring -----------------------------------------------------


@pytest.mark.parametrize(
    ("shape", "expected"), [((200, 100), (20, 10)), ((50, 100), (10, 20)), ((10, 5), (20, 10))]
)
def test_resizing_keeps_the_aspect_ratio(shape, expected):
    assert iu.resize_keep_aspect(np.full(shape, 255, np.uint8)).shape == expected


def test_a_very_thin_digit_never_shrinks_to_zero_width():
    assert iu.resize_keep_aspect(np.full((400, 3), 255, np.uint8)).shape == (20, 1)


def test_centring_rejects_a_digit_that_is_too_big():
    with pytest.raises(ImageDimensionError):
        iu.center_on_canvas(np.full((30, 10), 255, np.uint8))


# Normalization and labels --------------------------------------------------


def test_normalization_maps_0_to_0_and_255_to_1():
    image = np.zeros((28, 28), np.uint8)
    image[0, 0], image[0, 1] = 255, 51
    result = normalize_pixels(image)
    assert result.shape == (1, 28, 28, 1)
    assert result[0, 0, 0, 0] == 1.0
    assert result[0, 0, 1, 0] == pytest.approx(0.2)
    assert result[0, 5, 5, 0] == 0.0


def test_normalization_rejects_the_wrong_size():
    with pytest.raises(ImageDimensionError):
        normalize_pixels(np.zeros((32, 32), np.uint8))


def test_one_hot_labels():
    np.testing.assert_array_equal(one_hot_labels(np.array([3]))[0], np.eye(10)[3])
    with pytest.raises(ValueError):
        one_hot_labels(np.array([10]))


# Bad input -----------------------------------------------------------------


@pytest.mark.parametrize("value", [0, 128, 255])
def test_blank_images_are_reported(value):
    with pytest.raises(EmptyImageError):
        preprocess_image(np.full((100, 100), value, np.uint8))


def test_blank_noisy_paper_is_reported():
    noise = np.random.default_rng(1).normal(230, 4, (300, 300))
    with pytest.raises(EmptyImageError):
        preprocess_image(np.clip(noise, 0, 255).astype(np.uint8))


@pytest.mark.parametrize("shape", [(5, 100), (100, 5), (10, 700), (10, 10, 2)])
def test_unusable_dimensions_are_reported(shape):
    with pytest.raises(ImageDimensionError):
        preprocess_image(np.zeros(shape, np.uint8))


@pytest.mark.parametrize("file_format", ["PNG", "JPEG"])
def test_supported_files_are_read(file_format):
    image = iu.read_image_bytes(encode(Image.fromarray(make_seven()), file_format))
    assert image.size == (300, 300)


def test_unsupported_format_is_reported_even_if_renamed():
    with pytest.raises(UnsupportedFormatError, match="GIF"):
        iu.read_image_bytes(encode(Image.fromarray(make_seven()), "GIF"))


@pytest.mark.parametrize("data", [b"", b"this is not an image", b"\x89PNG\r\n\x1a\n broken"])
def test_invalid_files_are_reported(data):
    with pytest.raises(InvalidImageError):
        iu.read_image_bytes(data)


def test_truncated_file_is_reported():
    data = encode(Image.fromarray(make_seven()))
    with pytest.raises(InvalidImageError):
        iu.read_image_bytes(data[: len(data) // 2])


def test_oversized_file_is_reported(monkeypatch):
    monkeypatch.setattr(iu, "MAX_UPLOAD_MB", 0.0001)
    with pytest.raises(InvalidImageError, match="larger than"):
        iu.read_image_bytes(encode(Image.fromarray(make_seven())))
