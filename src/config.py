"""Central configuration for the Rotring pen detector project.

All paths are resolved relative to the project root so that the scripts
work no matter which directory they are launched from.
"""

from pathlib import Path
from typing import Final

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent

DATASET_DIR: Final[Path] = PROJECT_ROOT / "dataset"
RAW_IMAGES_DIR: Final[Path] = DATASET_DIR / "raw_images"
ANNOTATIONS_DIR: Final[Path] = DATASET_DIR / "labels"
DATASET_YAML: Final[Path] = PROJECT_ROOT / "dataset.yaml"
MODELS_DIR: Final[Path] = PROJECT_ROOT / "models"
RUNS_DIR: Final[Path] = PROJECT_ROOT / "runs"
OUTPUT_DIR: Final[Path] = PROJECT_ROOT / "output"

BEST_WEIGHTS: Final[Path] = MODELS_DIR / "best.pt"

SPLITS: Final[tuple[str, ...]] = ("train", "valid", "test")

# ---------------------------------------------------------------------------
# Dataset expectations
# ---------------------------------------------------------------------------
TARGET_RAW_IMAGE_COUNT: Final[int] = 100

IMAGE_EXTENSIONS: Final[frozenset[str]] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
)

# ---------------------------------------------------------------------------
# Classes
# ---------------------------------------------------------------------------
CLASS_NAMES: Final[dict[int, str]] = {0: "rotring_pen"}

# ---------------------------------------------------------------------------
# Model / training defaults (used in Phase 2, after annotation)
# ---------------------------------------------------------------------------
BASE_MODEL: Final[str] = "yolo11n.pt"
EPOCHS: Final[int] = 50
IMAGE_SIZE: Final[int] = 640
BATCH_SIZE: Final[int] = -1  # -1 lets Ultralytics pick the batch size automatically
PATIENCE: Final[int] = 20
TRAIN_RUN_NAME: Final[str] = "rotring_pen_detection"

# ---------------------------------------------------------------------------
# Inference defaults
# ---------------------------------------------------------------------------
CONFIDENCE_THRESHOLD: Final[float] = 0.25
