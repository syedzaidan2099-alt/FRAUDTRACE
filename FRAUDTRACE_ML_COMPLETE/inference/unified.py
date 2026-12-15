"""Unified inference: accept any evidence, detect its type, route to the specialised model(s), return JSON.

    from inference.unified import analyze
    analyze("http://example.com/login")                       # text / url / sms / e-mail auto-detected
    analyze(b"<image bytes>", filename="invoice.png")         # images / audio detected from magic bytes
    analyze({"qty_dot_url": 3, ...})                          # 111-feature URL vector
"""
from __future__ import annotations
import re
import uuid
from pathlib import Path
from typing import Any, Optional

import config
from inference import media_predictor, text_predictor, url_predictor
from inference.common import DISCLAIMER, InvalidEvidenceError
from inference.registry import ModelLoadError

TEXT_TYPES = {"url", "sms", "email"}
MEDIA_TYPES = {"image", "audio"}
ALL_TYPES = TEXT_TYPES | MEDIA_TYPES | {"url_features"}

_URL_RE = re.compile(r"^(?:[a-z][a-z0-9+.-]*://)?(?:[^\s/@:]+@)?[^\s/@:.]+(?:\.[^\s/@:.]+)*\.[a-z]{2,}(?::\d+)?(?:[/?#]\S*)?$", re.I)
_SCHEME_URL_RE = re.compile(r"^[a-z][a-z0-9+.-]*://\S+$", re.I)
_IPV4_URL_RE = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?(?:[/?#]\S*)?$")
_EMAIL_ADDR_RE = re.compile(r"^[\w.+-]+@[\w-]+(?:\.[\w-]+)+$")
_HEADER_RE = re.compile(r"^(From|To|Subject|Date|Reply-To|Received|Return-Path|MIME-Version):", re.I | re.M)


def sniff_binary(data: bytes, filename: Optional[str] = None) -> Optional[str]:
    h = data[:16]
    if h.startswith((b"\x89PNG", b"\xff\xd8\xff", b"BM", b"II*\x00", b"MM\x00*", b"GIF8")) or \
            (h[:4] == b"RIFF" and data[8:12] == b"WEBP"):
        return "image"
    if (h[:4] == b"RIFF" and data[8:12] == b"WAVE") or h.startswith((b"fLaC", b"OggS", b"ID3")) or \
            h[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2") or data[4:8] == b"ftyp":
        return "audio"
    if h.startswith(b"%PDF"):
        return "pdf"
    ext = Path(filename).suffix.lower() if filename else ""
    return "image" if ext in config.IMAGE_EXTS else "audio" if ext in config.AUDIO_EXTS else None


def detect_text_type(s: str) -> tuple[str, str, str]:
    """Return (type, confidence, reason) for a text submission."""
    t = s.strip()
    single = "\n" not in t and " " not in t and "\t" not in t
    if single and _SCHEME_URL_RE.match(t):
        return "url", "high", "single token with a URL scheme"
    if single and (_URL_RE.match(t) or _IPV4_URL_RE.match(t)) and not _EMAIL_ADDR_RE.match(t):
        return "url", "medium", "single token that parses as a URL/host/IP address"
    if len(_HEADER_RE.findall(t)) >= 2:
        return "email", "high", "contains e-mail header lines (From:/Subject:/...)"
    if re.match(r"^Subject:", t, re.I | re.M) and len(t) > 80:
        return "email", "medium", "contains a Subject: line"
    if len(t) <= 1000 and t.count("\n") <= 15:
        return "sms", "medium", "short free text without e-mail headers"
    return "email", "low", "long free text without headers; treated as an e-mail body (pass evidence_type to override)"


def _linked_urls(text: str, limit: int = 3) -> list[dict]:
    from preprocessing.text_cleaning import find_urls
    out = []
    for u in find_urls(text, 20):
        u = u.rstrip(".,);]>\"'")
        try:
            r = url_predictor.predict_url(u if "://" in u else "http://" + u)
        except InvalidEvidenceError:
            continue
        out.append({"url": u[:200], "prediction": r["prediction"], "probability_positive": r["probability_positive"],
                    "risk_level": r["risk_level"], "reliability": (r.get("reliability") or {}).get("level")})
        if len(out) >= limit:
            break
    return out


def _summarize(results: list[dict]) -> dict:
    order = {"unknown": 0, "low": 1, "medium": 2, "high": 3}
    scored = [r for r in results if r["status"] == "ok" and r["prediction"] is not None]
    if not scored:
        unavailable = [r["module"] for r in results if r["status"] == "model_unavailable"]
        return {"risk_level": "unknown", "headline": "No model produced a prediction for this evidence."
                + (f" Unavailable modules: {', '.join(unavailable)}." if unavailable else ""),
                "disclaimer": DISCLAIMER}
    top = max(scored, key=lambda r: order[r["risk_level"]])
    p = top["probability_positive"]
    rel = (top.get("reliability") or {}).get("level", "unknown")
    pred = top["prediction"]
    if pred == "uncertain":
        head = f"{top['category']}: the model cannot decide (probability {p:.2f}); treat as unverified."
    else:
        head = (f"{top['category']}: model leans '{pred}' (probability of fraud class {p:.2f}; "
                f"module reliability: {rel}).")
    return {"risk_level": top["risk_level"], "headline": head, "disclaimer": DISCLAIMER}


def analyze(evidence: Any, *, evidence_type: Optional[str] = None, filename: Optional[str] = None,
            image_task: str = "all") -> dict:
    """Main entry point. Never raises for bad evidence: returns {"status": "error", ...} instead."""
    rid = uuid.uuid4().hex[:12]
    warnings: list[str] = []
    try:
        if evidence_type is not None and evidence_type not in ALL_TYPES:
            raise InvalidEvidenceError(f"evidence_type must be one of {sorted(ALL_TYPES)}")
        if evidence is None:
            raise InvalidEvidenceError("no evidence supplied")

        if isinstance(evidence, (bytes, bytearray)):
            kind = sniff_binary(bytes(evidence), filename)
            det = {"method": "magic bytes / extension", "confidence": "high" if kind else "none"}
            if evidence_type in MEDIA_TYPES:
                if kind and kind != evidence_type:
                    raise InvalidEvidenceError(f"declared evidence_type '{evidence_type}' but the file looks like {kind}")
                kind = evidence_type
            if kind == "pdf":
                raise InvalidEvidenceError("PDF is not supported; convert the page(s) to PNG/JPG and submit the image")
            if kind is None:
                raise InvalidEvidenceError("unrecognised binary file; supported: images "
                                           f"{sorted(config.IMAGE_EXTS)} and audio {sorted(config.AUDIO_EXTS)}")
        elif isinstance(evidence, dict):
            kind, det = "url_features", {"method": "JSON object", "confidence": "high"}
        elif isinstance(evidence, str):
            if evidence_type:
                kind, det = evidence_type, {"method": "caller supplied", "confidence": "high"}
                if kind in MEDIA_TYPES | {"url_features"}:
                    raise InvalidEvidenceError(f"evidence_type '{kind}' cannot be submitted as plain text")
            else:
                kind, conf, why = detect_text_type(evidence)
                det = {"method": why, "confidence": conf}
                if conf == "low":
                    warnings.append("Evidence type was a low-confidence guess; pass evidence_type to be explicit.")
        else:
            raise InvalidEvidenceError(f"unsupported evidence python type: {type(evidence).__name__}")

        if kind == "url":
            results = [url_predictor.predict_url(evidence)]
        elif kind == "url_features":
            results = [url_predictor.predict_url_features(evidence)]
        elif kind == "sms":
            r = text_predictor.predict_sms(evidence)
            r["supporting_evidence"]["linked_urls"] = _linked_urls(evidence)
            results = [r]
        elif kind == "email":
            r = text_predictor.predict_email(evidence)
            r["supporting_evidence"]["linked_urls"] = _linked_urls(evidence)
            results = [r]
        elif kind == "image":
            results = media_predictor.predict_image(bytes(evidence), image_task)
        elif kind == "audio":
            results = [media_predictor.predict_audio(bytes(evidence))]
        else:   # pragma: no cover
            raise InvalidEvidenceError(f"unsupported evidence type {kind}")
        mu = [r for r in results if r["status"] == "model_unavailable"]
        if mu:
            warnings.append(f"{len(mu)} module(s) have no trained model (see results[].message).")
        return {"request_id": rid, "status": "ok", "evidence_type": kind, "type_detection": det,
                "summary": _summarize(results), "results": results, "warnings": warnings}
    except InvalidEvidenceError as e:
        return {"request_id": rid, "status": "error", "error": {"code": "invalid_evidence", "message": str(e)},
                "results": [], "warnings": warnings}
    except ValueError as e:            # unreadable image/audio from the feature extractors
        return {"request_id": rid, "status": "error", "error": {"code": "unreadable_evidence", "message": str(e)},
                "results": [], "warnings": warnings}
    except ModelLoadError as e:
        return {"request_id": rid, "status": "error", "error": {"code": "model_load_failed", "message": str(e)},
                "results": [], "warnings": warnings}
    except Exception as e:             # noqa: BLE001 - never leak a stack trace to API clients
        return {"request_id": rid, "status": "error",
                "error": {"code": "internal_error", "message": f"{type(e).__name__}: {e}"},
                "results": [], "warnings": warnings}
