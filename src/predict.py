"""Detect the Rotring pen in an uploaded image (ready for Phase 2).

Loads ``models/best.pt`` once it exists. Until a model has been trained the
script simply tells the user that no trained model is available yet.

Usage:
    python src/predict.py image.jpg
    python src/predict.py image.jpg --conf 0.5
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import config
import utils

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for prediction."""
    parser = argparse.ArgumentParser(description="Detect the Rotring pen in an image.")
    parser.add_argument("image", type=Path, help="Path to the input image")
    parser.add_argument(
        "--weights",
        type=Path,
        default=config.BEST_WEIGHTS,
        help=f"Model weights to use (default: {config.BEST_WEIGHTS})",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=config.CONFIDENCE_THRESHOLD,
        help=f"Confidence threshold (default: {config.CONFIDENCE_THRESHOLD})",
    )
    return parser.parse_args()


def validate_input(args: argparse.Namespace) -> None:
    """Check the CLI arguments before loading anything heavy.

    Raises:
        ValueError: If the confidence threshold or file type is invalid.
        FileNotFoundError: If the input image does not exist.
    """
    if not 0.0 <= args.conf <= 1.0:
        raise ValueError(f"--conf must be between 0 and 1 (got {args.conf}).")
    if not args.image.exists():
        raise FileNotFoundError(f"Image not found: '{args.image}'")
    if not utils.is_image_file(args.image):
        raise ValueError(
            f"Unsupported file type '{args.image.suffix}'. "
            f"Supported: {', '.join(sorted(config.IMAGE_EXTENSIONS))}"
        )


def main() -> int:
    """Entry point for the prediction script."""
    utils.setup_logging()
    args = parse_args()

    try:
        validate_input(args)
        model = utils.load_model(args.weights)
    except (FileNotFoundError, ValueError) as error:
        logger.error("Error: %s", error)
        return 1

    result = model.predict(source=str(args.image), conf=args.conf, verbose=False)[0]
    detections = utils.extract_detections(result)

    try:
        output_path = utils.save_annotated_image(result, args.image, config.OUTPUT_DIR)
    except OSError as error:
        logger.error("Error: %s", error)
        return 1

    logger.info("Detected:")
    logger.info(utils.format_detections(detections))
    logger.info("Inference time: %.0f ms", float(result.speed.get("inference", 0.0)))
    logger.info("Saved:")
    logger.info("%s", output_path.relative_to(config.PROJECT_ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
