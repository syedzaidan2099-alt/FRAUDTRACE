"""Module 5 (deepfake image, faces subset): model present, scores a real dataset image, near-duplicate grouping works."""
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import config
from inference import registry
from inference.media_predictor import predict_image
from training.media_training import _near_dup_groups

NAME = "deepfake_image_faces_real_fake_model"
SAMPLE = config.DATA_DIRS["deepfake_image"] / "faces_real_fake"


def test_model_saved_with_real_test_metrics():
    assert registry.available(NAME)
    meta = json.loads((config.MODELS_DIR / f"{NAME}.meta.json").read_text(encoding="utf-8"))
    m = meta["test_metrics"]
    assert all(0.0 <= m[k] <= 1.0 for k in ("accuracy", "precision", "recall", "f1")) and m["f1"] > 0.8


@pytest.mark.skipif(not SAMPLE.exists(), reason="faces dataset not present")
def test_predict_image_uses_deepfake_model():
    img = next((SAMPLE / "fake").glob("*.jpg")).read_bytes()
    res = [r for r in predict_image(img) if r["module"] == "deepfake_image"]
    assert len(res) == 1 and res[0]["status"] == "ok"
    assert res[0]["prediction"] in ("synthetic", "real", "uncertain")
    assert res[0]["model_used"]["name"] == NAME


def test_near_duplicate_grouping(tmp_path):
    rng = np.random.default_rng(0)
    a = (rng.random((64, 64, 3)) * 255).astype(np.uint8); b = (rng.random((64, 64, 3)) * 255).astype(np.uint8)
    Image.fromarray(a).save(tmp_path / "a.png"); Image.fromarray(a).save(tmp_path / "a2.jpg", quality=90)
    Image.fromarray(b).save(tmp_path / "b.png")
    g = _near_dup_groups([tmp_path / "a.png", tmp_path / "a2.jpg", tmp_path / "b.png"])
    assert g[0] == g[1] and g[0] != g[2]
