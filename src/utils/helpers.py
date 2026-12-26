"""Shared paths, settings, errors and small file helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
SAMPLES_DIR = PROJECT_ROOT / "samples"

NUM_CLASSES = 10
IMAGE_SIZE = 28


def load_env_file(path: Path = PROJECT_ROOT / ".env") -> None:
    """Read KEY=VALUE lines from a .env file. Real environment variables win."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def _env_float(name: str, default: float) -> float:
    """Read a number from the environment, falling back when it is not usable."""
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


load_env_file()
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# Joining with an absolute path keeps the absolute path, so both kinds work.
MODEL_PATH = PROJECT_ROOT / os.environ.get("MODEL_PATH", "artifacts/digit_cnn.keras")
CHECKER_PATH = ARTIFACTS_DIR / "digit_checker.keras"
HISTORY_PATH = ARTIFACTS_DIR / "training_history.json"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
LOW_CONFIDENCE_THRESHOLD = _env_float("LOW_CONFIDENCE_THRESHOLD", 0.60)
MAX_UPLOAD_MB = _env_float("MAX_UPLOAD_MB", 10)


class DigitAppError(Exception):
    """Base class. The message is always written for the person using the app."""


class InvalidImageError(DigitAppError):
    """The file is not an image we can read."""


class UnsupportedFormatError(InvalidImageError):
    """The file is an image, but not PNG or JPEG."""


class ImageDimensionError(InvalidImageError):
    """The image is too small, too large or an unusable shape."""


class EmptyImageError(DigitAppError):
    """The image contains no visible digit."""


class DatasetError(DigitAppError):
    """MNIST could not be loaded."""


class ModelNotFoundError(DigitAppError):
    """No trained model file exists."""


class ModelLoadError(DigitAppError):
    """The model file exists but cannot be used."""


class PredictionError(DigitAppError):
    """The model failed on a valid input."""


def save_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_json(path: Path) -> Any | None:
    """Return the parsed file, or None when it is missing or damaged."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
