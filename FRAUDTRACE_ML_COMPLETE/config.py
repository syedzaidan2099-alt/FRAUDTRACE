"""Central configuration for FRAUDTRACE_ML (paths, seeds, split ratios, limits)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Environment overrides let tests / smoke runs use throw-away folders without touching shipped models.
DATA_ROOT = Path(os.environ.get("FRAUDTRACE_DATA_ROOT", ROOT / "datasets" / "FRAUDTRACE_DATASETS"))
MODELS_DIR = Path(os.environ.get("FRAUDTRACE_MODELS_DIR", ROOT / "models"))
REPORTS_DIR = Path(os.environ.get("FRAUDTRACE_REPORTS_DIR", ROOT / "evaluation" / "reports"))

DATA_DIRS = {
    "url": DATA_ROOT / "01_phishing_urls",
    "sms": DATA_ROOT / "02_scam_sms",
    "email": DATA_ROOT / "03_phishing_emails",
    "image_forgery": DATA_ROOT / "04_image_forgery",
    "deepfake_image": DATA_ROOT / "05_deepfake_images",
    "audio_deepfake": DATA_ROOT / "06_audio_deepfake",
    "document": DATA_ROOT / "07_fake_documents",
}

SEED = 42
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.70, 0.15, 0.15

# Input limits enforced by the API / inference layer
MAX_URL_CHARS = 4096
MAX_TEXT_CHARS = 200_000
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}

# Below this probability margin we say "uncertain" instead of giving a verdict.
UNCERTAIN_BAND = (0.35, 0.65)
