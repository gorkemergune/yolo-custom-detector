"""Shared helpers for the Rotring pen detector scripts."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image, UnidentifiedImageError

import config

if TYPE_CHECKING:
    from ultralytics import YOLO
    from ultralytics.engine.results import Results

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Detection:
    """A single detected object."""

    class_name: str
    confidence: float
    xyxy: tuple[int, int, int, int]


def setup_logging() -> None:
    """Configure a simple console logger for the CLI scripts."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")


def is_image_file(path: Path) -> bool:
    """Return True if the path points to a supported image file."""
    return path.is_file() and path.suffix.lower() in config.IMAGE_EXTENSIONS


def list_images(directory: Path) -> list[Path]:
    """Return all supported image files in a directory, sorted by name.

    Returns an empty list if the directory does not exist.
    """
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.iterdir() if is_image_file(p))


def is_corrupted(image_path: Path) -> bool:
    """Return True if the image cannot be opened and fully decoded."""
    try:
        with Image.open(image_path) as image:
            image.verify()
        # verify() closes the file, so reopen to force a full decode.
        with Image.open(image_path) as image:
            image.load()
    except (UnidentifiedImageError, OSError, SyntaxError):
        return True
    return False


def load_model(weights: Path | None = None) -> "YOLO":
    """Load a trained YOLO model from the given weights file.

    Args:
        weights: Path to a ``.pt`` file. Defaults to ``models/best.pt``.

    Returns:
        The loaded YOLO model.

    Raises:
        FileNotFoundError: If the weights file does not exist yet.
    """
    weights = weights or config.BEST_WEIGHTS
    if not weights.exists():
        raise FileNotFoundError(
            f"No trained model found at '{weights}'. "
            "Finish collecting and annotating the dataset, then train one "
            "with: python src/train.py"
        )
    from ultralytics import YOLO

    return YOLO(str(weights))


def extract_detections(result: "Results") -> list[Detection]:
    """Convert an Ultralytics result object into a list of detections."""
    detections: list[Detection] = []
    if result.boxes is None:
        return detections
    for box in result.boxes:
        class_id = int(box.cls.item())
        x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
        detections.append(
            Detection(
                class_name=result.names.get(class_id, str(class_id)),
                confidence=float(box.conf.item()),
                xyxy=(x1, y1, x2, y2),
            )
        )
    return detections


def save_annotated_image(result: "Results", source: Path, output_dir: Path) -> Path:
    """Save the annotated image for a prediction result.

    Args:
        result: Ultralytics prediction result.
        source: Path of the original input image (used for naming).
        output_dir: Directory in which to save the annotated image.

    Returns:
        Path of the saved image.
    """
    import cv2

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{source.stem}_detected{source.suffix}"
    if not cv2.imwrite(str(output_path), result.plot()):
        raise OSError(f"Failed to write annotated image to '{output_path}'.")
    return output_path


def format_detections(detections: list[Detection]) -> str:
    """Format detections for console output, e.g. ``Rotring pen (97.4%)``."""
    if not detections:
        return "No Rotring pen detected."
    return "\n".join(
        f"{d.class_name.replace('_', ' ').capitalize()} ({d.confidence * 100:.1f}%)"
        for d in detections
    )
