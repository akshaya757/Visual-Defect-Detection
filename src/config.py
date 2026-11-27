"""Central configuration and paths for the Visual Defect Detection System."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_ROOT = (
    PROJECT_ROOT
    / "dataset"
    / "mvtec"
    / "mvtec_anomaly_detection"
    / "bottle"
)
TRAIN_GOOD_DIR = DATASET_ROOT / "train" / "good"
TEST_DIR = DATASET_ROOT / "test"

TEST_CATEGORIES = [
    "good",
    "broken_large",
    "broken_small",
    "contamination",
]

MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "bottle_autoencoder.pth"
THRESHOLD_PATH = MODELS_DIR / "threshold.txt"
MODEL_CONFIG_PATH = MODELS_DIR / "model_config.json"
TRAINING_HISTORY_PATH = MODELS_DIR / "training_history.json"
EVAL_METRICS_PATH = MODELS_DIR / "evaluation_metrics.json"
INSPECTION_HISTORY_PATH = MODELS_DIR / "inspection_history.json"

STATIC_DIR = PROJECT_ROOT / "static"
PLOTS_DIR = STATIC_DIR / "plots"
UPLOADS_DIR = PROJECT_ROOT / "uploads"

IMAGE_SIZE = (128, 128)
RANDOM_SEED = 42
TRAIN_SPLIT_RATIO = 0.80
THRESHOLD_PERCENTILE = 95.0

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_INSPECTION_HISTORY = 50
