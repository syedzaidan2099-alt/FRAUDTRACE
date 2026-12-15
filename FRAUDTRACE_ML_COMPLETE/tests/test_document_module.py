"""Module 7 (document fraud, synthetic-only patch model): saved with metrics, scores full pages, is excluded from the risk summary."""
import json
import io

import pytest
from PIL import Image

import config
from inference import registry
from inference.media_predictor import predict_image
from inference.unified import analyze
from preprocessing.document_patches import DocPatchModel, page_patches

NAME = "document_fraud_model"
SAMPLES = config.DATA_DIRS["document"] / "synthetic_receipts"


def test_model_saved_flagged_synthetic_with_metrics():
    assert registry.available(NAME)
    meta = json.loads((config.MODELS_DIR / f"{NAME}.meta.json").read_text(encoding="utf-8"))
    assert meta["synthetic_only"] is True and meta["patch_based"] is True
    m = meta["test_metrics"]
    assert all(0.0 <= m[k] <= 1.0 for k in ("accuracy", "precision", "recall", "f1", "roc_auc"))
    assert any("SYNTHETIC-ONLY" in x for x in meta["limitations"])


@pytest.mark.skipif(not SAMPLES.exists(), reason="synthetic receipts not present")
def test_pages_are_scored_with_localisation_and_never_drive_the_risk_summary():
    forged = next((SAMPLES / "forged").glob("*.jpg")).read_bytes()
    res = [r for r in predict_image(forged) if r["module"] == "document_fraud"]
    assert len(res) == 1 and res[0]["status"] == "ok" and res[0]["prediction"] in ("forged", "pristine", "uncertain")
    assert res[0]["risk_level"] == "unknown" and res[0]["reliability"]["level"] == "very_low"
    assert res[0]["supporting_evidence"]["patches_scanned"] > 0 and "highest_scoring_region" in res[0]["supporting_evidence"]
    full = analyze(forged)
    assert full["status"] == "ok"
    assert full["summary"]["risk_level"] != "high"


def test_blank_page_has_no_text_patches_and_scores_zero():
    img = Image.new("RGB", (400, 400), "white")
    assert list(page_patches(img)) == []
    model, _ = registry.load(NAME)
    assert isinstance(model, DocPatchModel) and model.page_score(img) == 0.0


def test_garbage_bytes_are_an_error_not_a_crash():
    from inference.common import InvalidEvidenceError
    with pytest.raises((InvalidEvidenceError, ValueError)):
        predict_image(b"not an image at all" * 10, task="document_fraud")
