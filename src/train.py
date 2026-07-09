"""Train the YOLO11n Rotring pen detector (Phase 2 — run after annotation).

The script is fully prepared but expects an annotated dataset: images in
``dataset/train/images`` with matching YOLO label files in
``dataset/train/labels``. Until those exist it exits with a clear message.

Usage:
    python src/train.py
    python src/train.py --epochs 100 --imgsz 640 --batch 16
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

import config
import utils

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for training."""
    parser = argparse.ArgumentParser(description="Train the Rotring pen detector.")
    parser.add_argument(
        "--model",
        type=str,
        default=config.BASE_MODEL,
        help=f"Base model weights (default: {config.BASE_MODEL})",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=config.DATASET_YAML,
        help=f"Dataset YAML file (default: {config.DATASET_YAML})",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=config.EPOCHS,
        help=f"Number of training epochs (default: {config.EPOCHS})",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=config.IMAGE_SIZE,
        help=f"Training image size (default: {config.IMAGE_SIZE})",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=config.BATCH_SIZE,
        help="Batch size, -1 for auto (default: -1)",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=config.PATIENCE,
        help=f"Early stopping patience (default: {config.PATIENCE})",
    )
    return parser.parse_args()


def validate_dataset(data_yaml: Path) -> None:
    """Fail fast with a helpful message if the dataset is not ready.

    Args:
        data_yaml: Path to the dataset YAML file.

    Raises:
        FileNotFoundError: If the YAML, the training images, or their
            annotations are missing.
    """
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found: '{data_yaml}'")

    train_images = utils.list_images(config.DATASET_DIR / "train" / "images")
    if not train_images:
        raise FileNotFoundError(
            "No training images found in 'dataset/train/images'.\n"
            "This project is still in Phase 1: collect your Rotring pen "
            "photos into 'dataset/raw_images/', annotate them, and split "
            "them into train/valid/test before training."
        )

    labels_dir = config.DATASET_DIR / "train" / "labels"
    unlabeled = [p.name for p in train_images if not (labels_dir / f"{p.stem}.txt").exists()]
    if unlabeled:
        raise FileNotFoundError(
            f"{len(unlabeled)} training image(s) have no label file in "
            f"'{labels_dir}' (e.g. '{unlabeled[0]}'). Annotate the dataset "
            "before training."
        )


def train(args: argparse.Namespace) -> Path:
    """Run training and copy the best weights to ``models/best.pt``.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Path to the exported best weights.
    """
    validate_dataset(args.data)

    from ultralytics import YOLO

    logger.info("Loading base model '%s'...", args.model)
    model = YOLO(args.model)

    logger.info("Starting training for %d epochs...", args.epochs)
    results = model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        project=str(config.RUNS_DIR),
        name=config.TRAIN_RUN_NAME,
        exist_ok=False,
    )

    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    if not best_weights.exists():
        raise FileNotFoundError(
            f"Training finished but best weights were not found at '{best_weights}'."
        )

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_weights, config.BEST_WEIGHTS)
    logger.info("Best model saved to: %s", config.BEST_WEIGHTS)
    return config.BEST_WEIGHTS


def main() -> int:
    """Entry point for the training script."""
    utils.setup_logging()
    args = parse_args()
    try:
        train(args)
    except (FileNotFoundError, ValueError) as error:
        logger.error("Error: %s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
