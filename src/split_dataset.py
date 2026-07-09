"""Split annotated images into train/valid/test sets (Phase 3).

Takes images from ``dataset/raw_images/`` that have a matching YOLO label
file in ``dataset/labels/`` and copies them into ``dataset/train``,
``dataset/valid`` and ``dataset/test`` (70/20/10, deterministic shuffle).

Usage:
    python src/split_dataset.py
    python src/split_dataset.py --ratios 0.8 0.1 0.1
"""

from __future__ import annotations

import argparse
import logging
import random
import shutil
import sys
from pathlib import Path

import config
import utils

logger = logging.getLogger(__name__)

RANDOM_SEED = 42


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for dataset splitting."""
    parser = argparse.ArgumentParser(description="Split the dataset into train/valid/test.")
    parser.add_argument(
        "--ratios",
        type=float,
        nargs=3,
        default=(0.7, 0.2, 0.1),
        metavar=("TRAIN", "VALID", "TEST"),
        help="Split ratios, must sum to 1 (default: 0.7 0.2 0.1)",
    )
    return parser.parse_args()


def annotated_images() -> list[tuple[Path, Path]]:
    """Return (image, label) pairs for every raw image that has a label."""
    pairs: list[tuple[Path, Path]] = []
    missing: list[str] = []
    for image_path in utils.list_images(config.RAW_IMAGES_DIR):
        label_path = config.ANNOTATIONS_DIR / f"{image_path.stem}.txt"
        if label_path.exists():
            pairs.append((image_path, label_path))
        else:
            missing.append(image_path.name)
    if missing:
        logger.warning(
            "%d image(s) have no label file and will be skipped (e.g. '%s').",
            len(missing), missing[0],
        )
    return pairs


def clear_splits() -> None:
    """Remove previously split files so re-running stays consistent."""
    for split in config.SPLITS:
        for sub in ("images", "labels"):
            directory = config.DATASET_DIR / split / sub
            for path in directory.glob("*"):
                if path.name != ".gitkeep":
                    path.unlink()


def main() -> int:
    """Entry point for the dataset splitting script."""
    utils.setup_logging()
    args = parse_args()

    if abs(sum(args.ratios) - 1.0) > 1e-6:
        logger.error("Error: ratios must sum to 1 (got %s).", args.ratios)
        return 1

    pairs = annotated_images()
    if not pairs:
        logger.error(
            "Error: no annotated images found. Labels are expected in '%s'.",
            config.ANNOTATIONS_DIR,
        )
        return 1

    random.Random(RANDOM_SEED).shuffle(pairs)
    train_end = round(len(pairs) * args.ratios[0])
    valid_end = train_end + round(len(pairs) * args.ratios[1])
    splits = {
        "train": pairs[:train_end],
        "valid": pairs[train_end:valid_end],
        "test": pairs[valid_end:],
    }

    clear_splits()
    for split, split_pairs in splits.items():
        for image_path, label_path in split_pairs:
            shutil.copy2(image_path, config.DATASET_DIR / split / "images" / image_path.name)
            shutil.copy2(label_path, config.DATASET_DIR / split / "labels" / label_path.name)
        logger.info("%s: %d image(s)", split, len(split_pairs))

    logger.info("\nSplit complete. Start training with: python src/train.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
