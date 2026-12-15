"""Module 6 - audio deepfake detection (needs 06_audio_deepfake/**/{real,fake}/*.wav|flac)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from training.media_training import run, media_cli

LIMITS = [
    "Trained on a small dataset of clean read speech with a limited set of synthesis systems; generalisation to "
    "unseen voice-cloning tools, phone-call codecs, noise and compression is expected to be poor.",
    "Speaker identity is not recorded, so the same speaker may appear in train and test (optimistic scores).",
    "Only the first 10 seconds of audio at 16 kHz mono are analysed.",
]
if __name__ == "__main__":
    a = media_cli(__doc__)
    sys.exit(run("audio_deepfake", "audio_deepfake_model", a.data_dir or config.DATA_DIRS["audio_deepfake"], "audio",
                 "real vs synthetic speech", LIMITS, a.max_per_class, a.min_per_class, a.force))
