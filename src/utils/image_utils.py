"""Low-level image operations: reading files, finding ink, and resizing.

Throughout this module "ink" means the pen strokes. After `ink_on_black` the
ink is bright and the background is dark, which is how MNIST stores digits.
"""

from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from src.utils.helpers import (
    IMAGE_SIZE,
    MAX_UPLOAD_MB,
    EmptyImageError,
    ImageDimensionError,
    InvalidImageError,
    UnsupportedFormatError,
)

SUPPORTED_FORMATS = ("PNG", "JPEG")
MIN_SIDE = 8
MAX_PIXELS = 50_000_000
MAX_ASPECT_RATIO = 60  # Long numbers make wide pictures.
WORKING_SIDE = 640  # The shorter side is shrunk to this before analysis.
MAX_WORKING_WIDTH = 6000
MIN_CONTRAST = 25  # Grey levels between ink and paper.


def read_image_bytes(data: bytes) -> Image.Image:
    """Decode uploaded bytes, checking the size, format and dimensions."""
    if not data:
        raise InvalidImageError("This file is empty. Please choose another image.")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise InvalidImageError(
            f"This file is larger than {MAX_UPLOAD_MB:g} MB. Please upload a smaller image."
        )
    try:
        image = Image.open(io.BytesIO(data))
        # Trust the file's contents, not its name: a renamed PDF is still a PDF.
        if image.format not in SUPPORTED_FORMATS:
            raise UnsupportedFormatError(
                f"{image.format} images are not supported. Please upload a PNG or JPG file."
            )
        check_dimensions(*image.size)
        image.load()
        return ImageOps.exif_transpose(image)  # Undo phone camera rotation.
    except Image.DecompressionBombError as error:
        raise ImageDimensionError("This image has too many pixels to process.") from error
    except UnidentifiedImageError as error:
        raise InvalidImageError(
            "This file is not a readable image. Please upload a PNG or JPG file."
        ) from error
    except (OSError, SyntaxError, ValueError) as error:
        raise InvalidImageError(
            "This image looks damaged or incomplete. Please try another file."
        ) from error


def check_dimensions(width: int, height: int) -> None:
    """Reject sizes that cannot hold a readable digit."""
    if min(width, height) < MIN_SIDE:
        raise ImageDimensionError(
            f"This image is {width} x {height} pixels. "
            f"Each side must be at least {MIN_SIDE} pixels."
        )
    if width * height > MAX_PIXELS:
        raise ImageDimensionError("This image has too many pixels to process.")
    if max(width, height) / min(width, height) > MAX_ASPECT_RATIO:
        raise ImageDimensionError(
            "This image is too long and narrow. Please crop it closer to the digit."
        )


def to_grayscale(image: Image.Image | np.ndarray) -> np.ndarray:
    """Convert a PIL image or array to a 2D uint8 array, flattening transparency."""
    if isinstance(image, Image.Image):
        if image.mode.startswith("I;16") or image.mode in ("I", "F"):
            # High bit-depth PNG: stretch it, because a plain convert would clip.
            wide = np.asarray(image, dtype=np.float32)
            return cv2.normalize(wide, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        transparent = "A" in image.getbands() or "transparency" in image.info
        image = np.asarray(image.convert("RGBA" if transparent else "RGB"))

    array = np.asarray(image)
    if array.dtype != np.uint8:
        raise InvalidImageError("Image arrays must hold 8-bit values from 0 to 255.")
    if array.ndim == 2:
        gray = array
    elif array.ndim == 3 and array.shape[2] == 3:
        gray = cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)
    elif array.ndim == 3 and array.shape[2] == 4:
        gray = _flatten_transparency(array)
    else:
        raise ImageDimensionError(
            f"Expected a grayscale, RGB or RGBA image, but got an array of shape {array.shape}."
        )
    check_dimensions(gray.shape[1], gray.shape[0])
    return gray


def _flatten_transparency(rgba: np.ndarray) -> np.ndarray:
    """Place a transparent image on whichever paper makes its ink visible."""
    gray = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2GRAY).astype(np.float32)
    alpha = rgba[:, :, 3].astype(np.float32) / 255.0
    if alpha.min() == 1.0:
        return gray.astype(np.uint8)
    visible = gray[alpha > 0.5]
    paper = 0.0 if visible.size and visible.mean() > 127 else 255.0
    return (gray * alpha + paper * (1 - alpha)).round().astype(np.uint8)


def shrink_to_working_size(gray: np.ndarray) -> np.ndarray:
    """Limit the size so every later step has a predictable cost.

    The shorter side decides, so a wide picture of a long number stays sharp.
    """
    scale = min(WORKING_SIDE / min(gray.shape), MAX_WORKING_WIDTH / max(gray.shape))
    if scale >= 1:
        return gray
    size = (max(1, round(gray.shape[1] * scale)), max(1, round(gray.shape[0] * scale)))
    return cv2.resize(gray, size, interpolation=cv2.INTER_AREA)


def ink_on_black(gray: np.ndarray) -> tuple[np.ndarray, bool]:
    """Return the image with bright ink on black, and whether it was inverted.

    The border of a digit image is nearly always paper, so its median tells us
    if the paper is light or dark.
    """
    border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
    low, high = np.percentile(gray, [0.5, 99.5])
    inverted = bool(np.median(border) > (low + high) / 2)
    return (255 - gray if inverted else gray), inverted


def flatten_background(ink: np.ndarray) -> np.ndarray:
    """Remove uneven lighting, such as a shadow across a photographed page.

    A morphological opening with a window wider than any pen stroke erases the
    ink and leaves only the paper, which is then subtracted.
    """
    window = max(3, min(max(ink.shape) // 3, min(ink.shape))) | 1
    kernel = np.ones((window, window), np.uint8)
    paper = cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel, borderType=cv2.BORDER_REPLICATE)
    paper = cv2.blur(paper, (window, window), borderType=cv2.BORDER_REPLICATE)
    return cv2.subtract(ink, paper)


def reduce_noise(ink: np.ndarray) -> np.ndarray:
    """Smooth sensor noise. Tiny images are left alone to protect thin strokes."""
    if min(ink.shape) < 64:
        return ink
    return cv2.GaussianBlur(cv2.medianBlur(ink, 3), (3, 3), 0)


def find_ink(ink: np.ndarray) -> np.ndarray:
    """Return a mask of the pen strokes.

    Otsu's method picks the ink threshold from the image itself. Specks far
    smaller than the tallest shape are dropped, but detached strokes such as
    the top bar of a 5 are kept.
    """
    if float(np.percentile(ink, 99.9)) < MIN_CONTRAST:
        raise EmptyImageError("No digit was found. Please draw or upload a clear digit.")
    _, binary = cv2.threshold(ink, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count < 2:
        raise EmptyImageError("No digit was found. Please draw or upload a clear digit.")

    areas = stats[1:, cv2.CC_STAT_AREA]
    if areas.sum() < max(4, ink.size * 0.0003):
        raise EmptyImageError("Only tiny marks were found. Please draw the digit larger.")
    heights, widths = stats[1:, cv2.CC_STAT_HEIGHT], stats[1:, cv2.CC_STAT_WIDTH]
    lengths = np.maximum(heights, widths)
    keep = 1 + np.flatnonzero(lengths >= heights.max() * 0.15)
    return np.isin(labels, keep).astype(np.uint8) * 255


def crop_to_mask(ink: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Blank everything outside the digit and crop tightly around it."""
    # Growing the mask by one pixel keeps the soft edges of each stroke.
    soft_mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    x, y, width, height = cv2.boundingRect(mask)
    return cv2.bitwise_and(ink, soft_mask)[y : y + height, x : x + width]


def stretch_contrast(ink: np.ndarray) -> np.ndarray:
    """Scale the ink so its brightest strokes reach 255, as in MNIST."""
    peak = float(np.percentile(ink[ink > 0], 90)) if np.any(ink) else 0.0
    if peak <= 0:
        raise EmptyImageError("No digit was found. Please draw or upload a clear digit.")
    return np.clip(ink.astype(np.float32) * (255.0 / peak), 0, 255).astype(np.uint8)


def thicken_thin_strokes(digit: np.ndarray, target_size: int = 20) -> np.ndarray:
    """Widen very thin pen lines so they survive shrinking to 20 pixels.

    A ballpoint line in a large photo would otherwise fade to pale grey, which
    looks nothing like the marker-width strokes the model learned from.
    """
    binary = (digit > 100).astype(np.uint8)
    if not binary.any():
        return digit
    # Pad first: distance is measured to the nearest background pixel.
    distance = cv2.distanceTransform(cv2.copyMakeBorder(binary, 1, 1, 1, 1, 0), cv2.DIST_L2, 5)
    ridge = distance[(distance > 0) & (distance >= cv2.dilate(distance, np.ones((3, 3))))]
    stroke_width = 2 * float(np.median(ridge))
    wanted = 2.0 * max(digit.shape) / target_size
    extra = int(round(wanted - stroke_width))
    if extra < 1:
        return digit
    padded = cv2.copyMakeBorder(digit, extra, extra, extra, extra, cv2.BORDER_CONSTANT, value=0)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (extra + 1, extra + 1))
    return cv2.dilate(padded, kernel)


def resize_keep_aspect(digit: np.ndarray, target_size: int = 20) -> np.ndarray:
    """Resize so the longest side equals `target_size`, without distortion."""
    height, width = digit.shape
    scale = target_size / max(height, width)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    method = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(digit, size, interpolation=method)


def center_on_canvas(digit: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
    """Place the digit so its centre of mass is at the centre of the canvas.

    MNIST was built the same way, so this step matters as much as resizing.
    """
    height, width = digit.shape
    if height > size or width > size:
        raise ImageDimensionError(f"The digit must fit inside {size} x {size} pixels.")
    total = float(digit.sum())
    if total <= 0:
        raise EmptyImageError("No digit was found. Please draw or upload a clear digit.")
    rows, columns = np.indices(digit.shape)
    center_y = float((rows * digit).sum()) / total
    center_x = float((columns * digit).sum()) / total
    middle = (size - 1) / 2
    top = int(np.clip(round(middle - center_y), 0, size - height))
    left = int(np.clip(round(middle - center_x), 0, size - width))
    canvas = np.zeros((size, size), dtype=np.uint8)
    canvas[top : top + height, left : left + width] = digit
    return canvas
