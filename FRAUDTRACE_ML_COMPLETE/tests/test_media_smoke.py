"""SMOKE tests for the image/audio training + inference code paths.

They train on tiny SYNTHETIC data in a temp folder purely to prove the code runs end-to-end. The resulting models
are thrown away (config paths are redirected) and their scores mean nothing. No synthetic model is ever shipped.
"""
import numpy as np
import pytest
from PIL import Image

import config
from inference import media_predictor, registry
from training import media_training


@pytest.fixture()
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path / "reports")
    registry.clear_cache()
    yield tmp_path
    registry.clear_cache()


def test_trainer_refuses_without_data(sandbox):
    (sandbox / "empty").mkdir()
    rc = media_training.run("document_fraud", "document_fraud_model", sandbox / "empty", "image", "x", [], force=True)
    assert rc == 2 and not registry.available("document_fraud_model")
    assert media_training.run("x", "x_model", sandbox / "does_not_exist", "image", "x", []) == 2


def test_image_pipeline_end_to_end_on_synthetic_data(sandbox):
    rng = np.random.default_rng(0)
    for cls, noise in (("authentic", 3), ("tampered", 40)):
        d = sandbox / "imgs" / cls; d.mkdir(parents=True)
        for i in range(70):
            base = np.tile(np.linspace(0, 255, 64, dtype=np.float32), (64, 1))[..., None].repeat(3, 2)
            arr = np.clip(base + rng.normal(0, noise, base.shape) + i, 0, 255).astype(np.uint8)
            Image.fromarray(arr).save(d / f"{i}.jpg", quality=90)
    rc = media_training.run("image_manipulation", "image_forgery_model", sandbox / "imgs", "image", "smoke", ["smoke"],
                            force=True)
    assert rc == 0 and registry.available("image_forgery_model")
    raw = (sandbox / "imgs" / "tampered" / "1.jpg").read_bytes()
    res = media_predictor.predict_image(raw, "image_manipulation")
    scored = [r for r in res if r["module"] == "image_manipulation"][0]
    assert scored["status"] == "ok" and scored["prediction"] in {"manipulated", "authentic", "uncertain"}
    assert (sandbox / "reports" / "image_forgery_model_report.json").exists()


def test_audio_pipeline_end_to_end_on_synthetic_data(sandbox):
    sf = pytest.importorskip("soundfile")
    rng = np.random.default_rng(1)
    t = np.arange(16000) / 16000
    for cls in ("real", "fake"):
        d = sandbox / "aud" / cls; d.mkdir(parents=True)
        for i in range(60):
            f0 = 120 + 3 * i
            x = np.sin(2 * np.pi * f0 * t) + (0.4 * np.sin(2 * np.pi * 2 * f0 * t) if cls == "real" else 0.3 * rng.standard_normal(t.size))
            sf.write(d / f"{i}.wav", (x / np.abs(x).max()).astype(np.float32), 16000)
    rc = media_training.run("audio_deepfake", "audio_deepfake_model", sandbox / "aud", "audio", "smoke", ["smoke"], force=True)
    assert rc == 0
    out = media_predictor.predict_audio((sandbox / "aud" / "fake" / "3.wav").read_bytes())
    assert out["status"] == "ok" and out["prediction"] in {"synthetic", "real", "uncertain"}
