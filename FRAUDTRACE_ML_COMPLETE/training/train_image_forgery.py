"""Module 4 - image manipulation / forgery detection (needs 04_image_forgery/{authentic,tampered}/...)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from training.media_training import run, media_cli

LIMITS = [
    "Classical forensic features (ELA, noise residual, spectrum) - detects some splicing/re-compression traces, "
    "not semantic edits, and is fooled by re-saving, resizing or social-media recompression.",
    "Copy-move / splicing localisation is not provided (image-level decision only).",
    "Accuracy on the user's real images is unknown until evaluated on data from the same source.",
]
if __name__ == "__main__":
    a = media_cli(__doc__)
    sys.exit(run("image_manipulation", "image_forgery_model", a.data_dir or config.DATA_DIRS["image_forgery"], "image",
                 "authentic vs tampered still images", LIMITS, a.max_per_class, a.min_per_class, a.force))
