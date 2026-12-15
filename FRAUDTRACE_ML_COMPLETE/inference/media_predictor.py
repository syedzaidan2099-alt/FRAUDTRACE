"""Modules 4-7 - image manipulation, deepfake image, audio deepfake and document fraud predictors.

These only produce predictions when a model trained on real data exists in models/. Otherwise they return an
explicit `model_unavailable` result (no prediction, no confidence). Nothing is guessed.
"""
from __future__ import annotations
import numpy as np

import config
from inference import registry
from inference.common import InvalidEvidenceError, decide, model_info, result, risk_from, unavailable

IMAGE_TASKS = {
    "image_manipulation": ("image_forgery_model", "image_manipulation", "manipulated", "authentic", "04_image_forgery"),
    "document_fraud": ("document_fraud_model", "document_fraud", "forged", "pristine", "07_fake_documents"),
}
NO_DATA_WHY = {
    "image_manipulation": "No image-forgery training data was in the supplied ZIP (04_image_forgery is empty), so no model exists.",
    "deepfake_image": "No deepfake-image training data was in the supplied ZIP (05_deepfake_images is empty), so no model exists.",
    "audio_deepfake": "No audio training data was in the supplied ZIP (06_audio_deepfake is empty), so no model exists.",
    "document_fraud": "No fake-document training data was in the supplied ZIP (07_fake_documents is empty), so no model exists.",
}
HOW = {
    "image_manipulation": "Put authentic/ and tampered/ images in datasets/FRAUDTRACE_DATASETS/04_image_forgery then run `python main.py train --only image_forgery`.",
    "deepfake_image": "Run datasets/FRAUDTRACE_DATASETS/download_datasets.py (or add real/ and fake/ folders under 05_deepfake_images/<name>/) then `python main.py train --only deepfake_image`.",
    "audio_deepfake": "Add real/ and fake/ audio under 06_audio_deepfake/<name>/ then run `python main.py train --only audio_deepfake`.",
    "document_fraud": "Add pristine/ and forged/ document images under 07_fake_documents/<name>/ then run `python main.py train --only document_fraud`.",
}
REL = {"level": "low", "reason": "Lightweight forensic-feature model trained on a small dataset; generalisation to "
       "new sources, generators and compression pipelines is unproven."}


def validate_bytes(data, what: str) -> bytes:
    if not isinstance(data, (bytes, bytearray)) or len(data) == 0:
        raise InvalidEvidenceError(f"{what} is empty or not binary data")
    if len(data) > config.MAX_UPLOAD_BYTES:
        raise InvalidEvidenceError(f"{what} larger than {config.MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
    return bytes(data)


REL_SYNTHETIC = {"level": "very_low", "reason": "Trained only on a small synthetic dataset (one generator, one kind of "
                 "edit). It demonstrates the pipeline but has NOT been shown to detect real forgeries."}


def _score(module, category, model_name, X, pos, neg, extra_evidence):
    loaded = registry.load(model_name)
    model, meta = loaded
    p = float(model.predict_proba(X.reshape(1, -1))[:, 1][0])
    band = tuple(meta.get("uncertain_band", config.UNCERTAIN_BAND))
    label, conf = decide(p, band, pos, neg)
    synthetic = bool(meta.get("synthetic_only"))
    return result(module=module, category=category, prediction=label, confidence=conf, probability_positive=p,
                  risk_level="unknown" if synthetic else risk_from(p, band, "low"),
                  evidence={**extra_evidence, **({"note": "Synthetic-only model: output is a pipeline demonstration, not a "
                                                 "forgery verdict; excluded from the overall risk summary."} if synthetic else {})},
                  model_used=model_info(meta, model_name),
                  reliability=REL_SYNTHETIC if synthetic else REL, limitations=meta.get("limitations", []))


def _score_document(raw: bytes, model_name: str) -> dict:
    """Patch-based document model: scans the FULL page (no centre-crop) and reports the highest-scoring patch region."""
    import io
    from PIL import Image
    model, meta = registry.load(model_name)
    try:
        with Image.open(io.BytesIO(raw)) as im:
            im.load(); page = im.convert("RGB")
        coords, ps = model.patch_scores(page)
    except Exception as e:  # noqa: BLE001 - unreadable / oversized page
        raise InvalidEvidenceError(f"cannot analyse document image: {e}") from e
    raw_score = float(ps.max()) if len(ps) else 0.0
    p = float(model.calibrated(raw_score))
    band = tuple(meta.get("uncertain_band", config.UNCERTAIN_BAND))
    label, conf = decide(p, band, "forged", "pristine")
    ev = {"page_score": round(raw_score, 4), "page_threshold": round(model.thr, 4), "patches_scanned": int(len(ps)),
          "note": "Page score = highest score over 128px text-bearing windows; the score is monotone, not a calibrated probability."}
    if len(ps):
        x, y = coords[int(ps.argmax())]
        ev["highest_scoring_region"] = {"x": int(x), "y": int(y), "size": 128}
    synthetic = bool(meta.get("synthetic_only"))
    if synthetic:
        ev["note"] += " SYNTHETIC-ONLY model: output is a pipeline demonstration, not a forgery verdict; excluded from the overall risk summary."
    return result(module="document_fraud", category="document_fraud", prediction=label, confidence=conf, probability_positive=p,
                  risk_level="unknown" if synthetic else risk_from(p, band, "low"), evidence=ev,
                  model_used=model_info(meta, model_name), reliability=REL_SYNTHETIC if synthetic else REL,
                  limitations=meta.get("limitations", []))


def image_observation_result(raw: bytes) -> dict:
    """Non-verdict facts about the image (dimensions, EXIF software tag, ELA summary)."""
    from preprocessing.image_features import load_image, image_observations
    img = load_image(raw)
    obs = image_observations(img, raw)
    notes = []
    if obs.get("exif_software"):
        notes.append(f"EXIF 'Software' tag present: {obs['exif_software']} (editing software leaves this tag; "
                     "its absence proves nothing)")
    if obs.get("has_exif") is False:
        notes.append("No EXIF metadata (common after social-media upload or screenshots; not suspicious by itself)")
    return result(module="image_observations", category="image_signals", status="ok", prediction=None,
                  evidence={"facts": obs, "notes": notes},
                  limitations=["Descriptive facts only. ELA values are NOT a verdict: uniform JPEG compression and "
                               "resaving change them and no threshold has been validated on labelled data."],
                  message="No prediction: descriptive signals only.")


def predict_image(raw: bytes, task: str = "all") -> list[dict]:
    raw = validate_bytes(raw, "image")
    from preprocessing.image_features import load_image, extract_features
    img = load_image(raw)             # raises ValueError for unreadable input
    X = extract_features(img)
    wanted = ["image_manipulation", "deepfake_image", "document_fraud"] if task == "all" else [task]
    if any(t not in ("image_manipulation", "deepfake_image", "document_fraud") for t in wanted):
        raise InvalidEvidenceError(f"unknown image task '{task}'")
    out = [image_observation_result(raw)]
    for t in wanted:
        if t == "deepfake_image":
            names = registry.list_models("deepfake_image_")
            if not names:
                out.append(unavailable("deepfake_image", "deepfake_image", NO_DATA_WHY[t], HOW[t]))
            for n in names:
                out.append(_score("deepfake_image", "deepfake_image", n, X, "synthetic", "real",
                                  {"note": "Detects one generator family only; see model_used.subset"}))
            continue
        name, cat, pos, neg, _ = IMAGE_TASKS[t]
        if not registry.available(name):
            out.append(unavailable(t, cat, NO_DATA_WHY[t], HOW[t]))
        elif t == "document_fraud":
            out.append(_score_document(raw, name))
        else:
            out.append(_score(t, cat, name, X, pos, neg, {}))
    return out


def predict_audio(raw: bytes) -> dict:
    raw = validate_bytes(raw, "audio")
    if not registry.available("audio_deepfake_model"):      # nothing to score with: skip decoding entirely
        return unavailable("audio_deepfake", "audio_deepfake", NO_DATA_WHY["audio_deepfake"], HOW["audio_deepfake"])
    from preprocessing.audio_features import load_audio, extract_features
    x = load_audio(raw)               # raises ValueError for unreadable / too short
    return _score("audio_deepfake", "audio_deepfake", "audio_deepfake_model", extract_features(x), "synthetic", "real",
                  {"seconds_analysed": round(len(x) / 16000, 2)})
