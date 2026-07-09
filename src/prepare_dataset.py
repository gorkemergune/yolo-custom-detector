"""Verify and report on the Rotring pen dataset (Phase 1).

This script only *prepares and checks* the dataset. It does not annotate,
split, or train. It:

* verifies the expected folder structure and creates missing folders
* counts the images in every dataset folder
* flags files with unsupported extensions
* warns about duplicate filenames across folders
* detects corrupted images
* prints dataset statistics and collection progress

Usage:
    python src/prepare_dataset.py
"""

from __future__ import annotations

import logging
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image

import config
import utils

logger = logging.getLogger(__name__)

EXPECTED_DIRS: tuple[Path, ...] = (
    config.RAW_IMAGES_DIR,
    config.ANNOTATIONS_DIR,
    *(config.DATASET_DIR / split / sub for split in config.SPLITS for sub in ("images", "labels")),
    config.MODELS_DIR,
    config.RUNS_DIR,
    config.OUTPUT_DIR,
)


def ensure_structure() -> list[Path]:
    """Create any missing project folders.

    Returns:
        The folders that had to be created.
    """
    created: list[Path] = []
    for directory in EXPECTED_DIRS:
        if not directory.is_dir():
            directory.mkdir(parents=True, exist_ok=True)
            created.append(directory)
    return created


def image_dirs() -> dict[str, Path]:
    """Return every folder that may contain dataset images, keyed by label."""
    dirs = {"raw_images": config.RAW_IMAGES_DIR}
    for split in config.SPLITS:
        dirs[f"{split}/images"] = config.DATASET_DIR / split / "images"
    return dirs


def find_unsupported_files(directory: Path) -> list[Path]:
    """Return non-image files in a directory (hidden files are ignored)."""
    if not directory.is_dir():
        return []
    return sorted(
        p
        for p in directory.iterdir()
        if p.is_file() and not p.name.startswith(".") and not utils.is_image_file(p)
    )


def find_duplicate_filenames(images_by_dir: dict[str, list[Path]]) -> dict[str, list[str]]:
    """Find image filenames that appear in more than one train/valid/test split.

    A raw image copied into exactly one split is the expected result of
    splitting, so ``raw_images`` is not compared against the splits. The
    same filename in *two or more splits* leaks data between them and is
    always a mistake.

    Args:
        images_by_dir: Mapping of folder label to the images it contains.

    Returns:
        Mapping of duplicated filename to the split labels that contain it.
    """
    locations: dict[str, list[str]] = defaultdict(list)
    for dir_label, images in images_by_dir.items():
        if dir_label == "raw_images":
            continue
        for image in images:
            locations[image.name].append(dir_label)
    return {name: dirs for name, dirs in locations.items() if len(dirs) > 1}


def image_resolutions(images: list[Path]) -> list[tuple[int, int]]:
    """Return the (width, height) of every readable image."""
    resolutions: list[tuple[int, int]] = []
    for image_path in images:
        try:
            with Image.open(image_path) as image:
                resolutions.append(image.size)
        except OSError:
            continue  # Reported separately by the corruption check.
    return resolutions


def report_statistics(images_by_dir: dict[str, list[Path]]) -> None:
    """Print image counts, resolution range, and collection progress."""
    logger.info("\n--- Dataset statistics ---")
    total = 0
    for dir_label, images in images_by_dir.items():
        logger.info("%-14s %d image(s)", dir_label, len(images))
        total += len(images)
    logger.info("%-14s %d image(s)", "total", total)

    raw_images = images_by_dir["raw_images"]
    if raw_images:
        resolutions = image_resolutions(raw_images)
        if resolutions:
            widths, heights = zip(*resolutions)
            logger.info(
                "raw resolution: %dx%d (min) to %dx%d (max)",
                min(widths), min(heights), max(widths), max(heights),
            )

    target = config.TARGET_RAW_IMAGE_COUNT
    logger.info(
        "\nCollection progress: %d/%d raw image(s) (%.0f%%)",
        len(raw_images), target, 100 * len(raw_images) / target,
    )
    if len(raw_images) < target:
        logger.info(
            "Add about %d more photo(s) to '%s' to reach the recommended %d.",
            target - len(raw_images),
            config.RAW_IMAGES_DIR.relative_to(config.PROJECT_ROOT),
            target,
        )


def main() -> int:
    """Entry point for the dataset preparation script."""
    utils.setup_logging()
    issues = 0

    created = ensure_structure()
    if created:
        logger.info("Created %d missing folder(s):", len(created))
        for directory in created:
            logger.info("  %s", directory.relative_to(config.PROJECT_ROOT))
    else:
        logger.info("Folder structure OK.")

    images_by_dir = {label: utils.list_images(path) for label, path in image_dirs().items()}

    for dir_label, directory in image_dirs().items():
        for unsupported in find_unsupported_files(directory):
            issues += 1
            logger.warning(
                "Unsupported file in %s: '%s' (supported: %s)",
                dir_label, unsupported.name, ", ".join(sorted(config.IMAGE_EXTENSIONS)),
            )

    for name, dirs in find_duplicate_filenames(images_by_dir).items():
        issues += 1
        logger.warning("Duplicate filename '%s' found in: %s", name, ", ".join(dirs))

    for dir_label, images in images_by_dir.items():
        for image_path in images:
            if utils.is_corrupted(image_path):
                issues += 1
                logger.warning("Corrupted image in %s: '%s'", dir_label, image_path.name)

    report_statistics(images_by_dir)

    if issues:
        logger.warning("\nFound %d issue(s) — see warnings above.", issues)
        return 1
    logger.info("\nNo issues found. The dataset folders are ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
