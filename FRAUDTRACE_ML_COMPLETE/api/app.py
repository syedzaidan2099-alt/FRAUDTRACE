"""FastAPI service exposing the FRAUDTRACE ML modules.

Run:  uvicorn api.app:app --host 127.0.0.1 --port 8000      (or: python main.py serve)
Docs: http://127.0.0.1:8000/docs
Env : FRAUDTRACE_CORS_ORIGINS (comma list, default http://localhost:3000)
      FRAUDTRACE_API_KEY      (if set, every request except /health needs header X-API-Key)
"""
from __future__ import annotations
import json
import os
import sys
from pathlib import Path
from typing import Any, Literal, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

import config
from inference import media_predictor, registry, text_predictor, url_predictor
from inference.common import InvalidEvidenceError
from inference.unified import ALL_TYPES, analyze

app = FastAPI(title="FRAUDTRACE ML API", version="1.0.0",
              description="Multimodal fraud-screening models. Outputs are screening signals, not proof of fraud.")
origins = [o.strip() for o in os.environ.get("FRAUDTRACE_CORS_ORIGINS", "http://localhost:3000").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"], allow_headers=["*"])

_STATUS_HTTP = {"invalid_evidence": 400, "unreadable_evidence": 422, "model_load_failed": 500, "internal_error": 500}


def require_key(x_api_key: Optional[str] = Header(default=None)):
    key = os.environ.get("FRAUDTRACE_API_KEY")
    if key and x_api_key != key:
        raise HTTPException(status_code=401, detail={"status": "error", "error": {"code": "unauthorized",
                                                     "message": "missing or invalid X-API-Key"}})


def _respond(payload: dict) -> JSONResponse:
    code = 200 if payload.get("status") == "ok" else _STATUS_HTTP.get(payload.get("error", {}).get("code"), 400)
    return JSONResponse(payload, status_code=code)


@app.exception_handler(HTTPException)
async def http_exc(_, exc: HTTPException):
    body = exc.detail if isinstance(exc.detail, dict) else {"status": "error", "error": {"code": "http_error", "message": str(exc.detail)}}
    return JSONResponse(body, status_code=exc.status_code)


@app.exception_handler(RequestValidationError)
async def validation_exc(_, exc: RequestValidationError):
    details = [{"field": ".".join(str(x) for x in e["loc"][1:]) or "body", "problem": e["msg"]} for e in exc.errors()]
    return JSONResponse({"status": "error", "error": {"code": "validation_error",
                         "message": "request body failed validation", "details": details}, "results": []}, status_code=422)


class AnalyzeRequest(BaseModel):
    evidence: Any = Field(..., description="URL, SMS/message text, e-mail (raw text with headers if available) "
                                          "or a {feature: value} object for the tabular URL model")
    evidence_type: Optional[Literal["url", "sms", "email", "url_features"]] = Field(
        default=None, description="Optional override of automatic type detection")


class TextRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=config.MAX_TEXT_CHARS)


class UrlRequest(BaseModel):
    url: str = Field(..., min_length=1, max_length=config.MAX_URL_CHARS)


class FeaturesRequest(BaseModel):
    features: dict[str, float]


async def _read_upload(file: UploadFile) -> bytes:
    data = await file.read(config.MAX_UPLOAD_BYTES + 1)
    if len(data) > config.MAX_UPLOAD_BYTES:
        raise HTTPException(413, detail={"status": "error", "error": {"code": "file_too_large",
                            "message": f"file exceeds {config.MAX_UPLOAD_BYTES // (1024 * 1024)} MB"}})
    return data


def _wrap(fn, *a, kind: str, **kw) -> JSONResponse:
    """Run a single-module predictor and wrap it in the same envelope as /analyze."""
    from inference.unified import _summarize
    import uuid
    try:
        res = fn(*a, **kw)
        res = res if isinstance(res, list) else [res]
        return JSONResponse({"request_id": uuid.uuid4().hex[:12], "status": "ok", "evidence_type": kind,
                             "summary": _summarize(res), "results": res, "warnings": []})
    except InvalidEvidenceError as e:
        return _respond({"status": "error", "error": {"code": "invalid_evidence", "message": str(e)}, "results": []})
    except ValueError as e:
        return _respond({"status": "error", "error": {"code": "unreadable_evidence", "message": str(e)}, "results": []})
    except registry.ModelLoadError as e:
        return _respond({"status": "error", "error": {"code": "model_load_failed", "message": str(e)}, "results": []})
    except ImportError as e:
        return _respond({"status": "error", "error": {"code": "internal_error", "message":
                         f"missing optional dependency: {e}. Run `pip install -r requirements.txt`"}, "results": []})
    except Exception as e:  # noqa: BLE001 - never leak a stack trace to API clients
        return _respond({"status": "error", "error": {"code": "internal_error",
                         "message": f"{type(e).__name__}: {e}"}, "results": []})


# ----------------------------------------------------------------------------- meta
@app.get("/health")
def health():
    return {"status": "ok", "service": "fraudtrace-ml", "version": app.version}


@app.get("/models", dependencies=[Depends(require_key)])
def models():
    """Which modules have trained models, with held-out test metrics."""
    modules = {
        "phishing_url_text": "url_text_model", "phishing_url_tabular": "url_tabular_model", "scam_sms": "sms_model",
        "phishing_email": "email_model", "image_manipulation": "image_forgery_model",
        "audio_deepfake": "audio_deepfake_model", "document_fraud": "document_fraud_model",
    }
    out = {}
    for mod, name in modules.items():
        meta_p = config.MODELS_DIR / f"{name}.meta.json"
        if registry.available(name) and meta_p.exists():
            m = json.loads(meta_p.read_text(encoding="utf-8"))
            out[mod] = {"status": "trained", "model": name, "algorithm": m.get("algorithm"),
                        "trained_at_utc": m.get("trained_at_utc"),
                        "test_metrics": {k: (m.get("test_metrics") or {}).get(k) for k in ("accuracy", "precision", "recall", "f1", "n")}}
        else:
            out[mod] = {"status": "not_trained", "reason": "no training data in the supplied dataset package"
                        if mod in ("image_manipulation", "audio_deepfake", "document_fraud") else "run `python main.py train`"}
    deep = registry.list_models("deepfake_image_")
    out["deepfake_image"] = {"status": "trained" if deep else "not_trained", "models": deep,
                             **({} if deep else {"reason": "no training data in the supplied dataset package"})}
    return out


# ----------------------------------------------------------------------------- unified
@app.post("/analyze", dependencies=[Depends(require_key)])
def analyze_json(req: AnalyzeRequest):
    """Unified endpoint for text-like evidence (URL, SMS, e-mail, feature vector)."""
    return _respond(analyze(req.evidence, evidence_type=req.evidence_type))


@app.post("/analyze/file", dependencies=[Depends(require_key)])
async def analyze_file(file: UploadFile = File(...), evidence_type: Optional[Literal["image", "audio"]] = Form(None),
                       image_task: Literal["all", "image_manipulation", "deepfake_image", "document_fraud"] = Form("all")):
    """Unified endpoint for uploaded images / audio (type sniffed from the file bytes)."""
    data = await _read_upload(file)
    return _respond(analyze(data, evidence_type=evidence_type, filename=file.filename, image_task=image_task))


# ----------------------------------------------------------------------------- per-module
@app.post("/predict/url", dependencies=[Depends(require_key)])
def predict_url(req: UrlRequest):
    return _wrap(url_predictor.predict_url, req.url, kind="url")


@app.post("/predict/url-features", dependencies=[Depends(require_key)])
def predict_url_features(req: FeaturesRequest):
    return _wrap(url_predictor.predict_url_features, req.features, kind="url_features")


@app.post("/predict/sms", dependencies=[Depends(require_key)])
def predict_sms(req: TextRequest):
    return _wrap(text_predictor.predict_sms, req.text, kind="sms")


@app.post("/predict/email", dependencies=[Depends(require_key)])
def predict_email(req: TextRequest):
    return _wrap(text_predictor.predict_email, req.text, kind="email")


@app.post("/predict/image", dependencies=[Depends(require_key)])
async def predict_image(file: UploadFile = File(...),
                        task: Literal["all", "image_manipulation", "deepfake_image", "document_fraud"] = Form("all")):
    return _wrap(media_predictor.predict_image, await _read_upload(file), task, kind="image")


@app.post("/predict/audio", dependencies=[Depends(require_key)])
async def predict_audio(file: UploadFile = File(...)):
    return _wrap(media_predictor.predict_audio, await _read_upload(file), kind="audio")
