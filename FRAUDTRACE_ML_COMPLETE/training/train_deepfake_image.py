"""Module 5 - deepfake / AI-generated image detection.

Trains ONE model per top-level sub-folder of 05_deepfake_images (e.g. cifake/, faces_140k_sample/) because the
sources differ in content and resolution (mixing them would let the model cheat on image size).
Needs real/ and fake/ class folders inside each sub-folder.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from training.media_training import run, media_cli

LIMITS = [
    "Detects statistical traces learned from ONE generator family (see model name); new generators, face-swap "
    "video frames, heavy compression or resizing will often defeat it.",
    "Trained on a small (1,289-image) real/fake FACE set taken from a public GitHub repository whose author does not state "
    "the original source, generator or manipulation type; 'fake' may mean edited/photoshopped faces rather than GAN output.",
    "Small test split (~185 images): metrics have wide error bars; identities may overlap across splits (no identity IDs).",
    "CIFAKE-style 32x32 non-face imagery is NOT covered by this model.",
    "Lightweight forensic features, not a deep CNN: expect clearly lower accuracy than published CNN results.",
]
if __name__ == "__main__":
    a = media_cli(__doc__)
    root = a.data_dir or config.DATA_DIRS["deepfake_image"]
    subs = sorted(p for p in root.glob("*") if p.is_dir()) if root.exists() else []
    if not subs:
        print(f"[NO DATA] {root} has no dataset sub-folders. The supplied ZIP contains no deepfake-image data, so "
              f"NO model was trained. See README.md > 'Modules without data'.")
        sys.exit(2)
    rc = 0
    for s in subs:
        name = f"deepfake_image_{s.name}_model"
        print(f"\n=== {s.name} -> {name}")
        rc |= run("deepfake_image", name, s, "image", f"real vs generated images ({s.name})", LIMITS,
                  a.max_per_class, a.min_per_class, a.force, extra_meta={"subset": s.name})
    sys.exit(rc)
