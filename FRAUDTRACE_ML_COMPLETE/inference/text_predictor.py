"""Modules 2 & 3 - scam SMS / message and phishing e-mail prediction."""
from __future__ import annotations
import re
from email import message_from_string
from email.utils import parseaddr

import numpy as np

import config
from inference import registry
from inference.common import InvalidEvidenceError, decide, model_info, result, risk_from, unavailable
from preprocessing.text_cleaning import clean_text, clean_email_text, find_urls, registered_domain

SMS_MODEL, EMAIL_MODEL = "sms_model", "email_model"

RELIABILITY_SMS = {"level": "moderate", "reason": "F1 ~0.95 on held-out classic spam, but the data is 2000s-era SMS; "
                   "modern smishing (parcel fees, bank KYC, UPI/OTP) is outside the training distribution."}
RELIABILITY_EMAIL = {"level": "low", "reason": "Near-perfect test scores come from a source confound (phishing from "
                     "2016-2022 feeds vs legitimate 2002 mailing-list mail); they do not measure real phishing detection."}

_URGENT = ("urgent", "immediately", "act now", "final notice", "last chance", "expires", "within 24", "suspended",
           "blocked", "deactivat", "limited time", "verify now", "claim now")
_REWARD = ("winner", "won ", "prize", "free", "reward", "cashback", "lottery", "gift card", "£", "$", "₹", "rs.")
_CRED = ("otp", "password", "pin ", "kyc", "verify your", "confirm your", "login", "sign in", "bank", "account")


def validate_text(text, what: str = "text") -> str:
    if not isinstance(text, str):
        raise InvalidEvidenceError(f"{what} must be a string")
    t = text.replace("\x00", "").strip()
    if not t:
        raise InvalidEvidenceError(f"{what} is empty")
    if len(t) > config.MAX_TEXT_CHARS:
        raise InvalidEvidenceError(f"{what} longer than {config.MAX_TEXT_CHARS} characters")
    return t


def _observations(text: str) -> list[str]:
    low = text.lower(); obs = []
    for label, words in (("urgency / threat wording", _URGENT), ("reward / money wording", _REWARD),
                         ("credential or account wording", _CRED)):
        hits = [w.strip() for w in words if w in low]
        if hits:
            obs.append(f"{label}: " + ", ".join(hits[:5]))
    urls = find_urls(text)
    if urls:
        obs.append(f"Contains {len(urls)} link(s): " + ", ".join(u[:60] for u in urls[:3]))
    if re.search(r"(?<!\d)(?:\+?\d[\d\s-]{8,}\d)(?!\d)", text):
        obs.append("Contains a phone number")
    if re.search(r"[A-Z]{6,}", text):
        obs.append("Contains long ALL-CAPS words")
    return obs


def _top_terms(pipe, text: str, step_vec, k: int = 8) -> list[str]:
    x = step_vec.transform([text]).tocoo()
    names = step_vec.get_feature_names_out()
    clf = pipe.named_steps["clf"]
    pairs = sorted(((v * clf.coef_[0][j], names[j]) for v, j in zip(x.data, x.col)), reverse=True)
    return [n for s, n in pairs if s > 0][:k]


def predict_sms(text: str, include_links: bool = True) -> dict:
    t = validate_text(text, "message")
    loaded = registry.load(SMS_MODEL)
    if loaded is None:
        return unavailable("scam_sms", "scam_message", "SMS model has not been trained.", "python main.py train --only sms")
    model, meta = loaded
    clean = clean_text(t)
    p = float(model.predict_proba([clean])[:, 1][0])
    thr = float(meta.get("threshold", 0.5))
    band = tuple(meta.get("uncertain_band", [thr - .15, thr + .15]))
    label, conf = decide(p, band, "scam_or_spam", "legitimate")
    word_vec = model.named_steps["feats"].transformer_list[0][1]
    ev = {"observations": _observations(t) or ["No notable rule-based red flags"],
          "model_signals": {"terms_pushing_towards_spam": _top_terms(model, clean, word_vec)},
          "word_count": len(t.split())}
    if len(t) > 1000:
        ev["note"] = "Message is much longer than typical SMS; the model was trained on short texts."
    return result(module="scam_sms", category="scam_message", prediction=label, confidence=conf,
                  probability_positive=p, risk_level=risk_from(p, band, RELIABILITY_SMS["level"]), evidence=ev,
                  model_used=model_info(meta, SMS_MODEL), reliability=RELIABILITY_SMS,
                  limitations=meta.get("limitations", []))


def parse_email(raw: str) -> dict:
    """Split RFC-822-ish text into headers/body. Returns subject, body, headers dict, has_headers flag."""
    has_headers = bool(re.search(r"^(From|Subject|To|Date|Reply-To):", raw, re.I | re.M))
    if not has_headers:
        return {"subject": "", "body": raw, "headers": {}, "has_headers": False}
    msg = message_from_string(raw)
    body = ""
    if msg.is_multipart():
        parts = [p for p in msg.walk() if p.get_content_type() in ("text/plain", "text/html")]
        body = "\n".join((p.get_payload(decode=True) or b"").decode(p.get_content_charset() or "utf-8", "replace")
                         for p in parts)
    else:
        pl = msg.get_payload(decode=True)
        body = pl.decode(msg.get_content_charset() or "utf-8", "replace") if pl else str(msg.get_payload())
    return {"subject": msg.get("Subject", "") or "", "body": body or raw,
            "headers": {k.lower(): str(v) for k, v in msg.items()}, "has_headers": True}


def _header_observations(h: dict) -> list[str]:
    obs = []
    name, addr = parseaddr(h.get("from", ""))
    rt_name, rt = parseaddr(h.get("reply-to", ""))
    if addr and rt and registered_domain("http://" + addr.split("@")[-1]) != registered_domain("http://" + rt.split("@")[-1]):
        obs.append(f"Reply-To domain ({rt.split('@')[-1]}) differs from From domain ({addr.split('@')[-1]})")
    brands = ("paypal", "amazon", "apple", "microsoft", "google", "netflix", "bank", "dhl", "fedex", "irs", "docusign")
    if name and addr:
        dom = addr.split("@")[-1].lower()
        for b in brands:
            if b in name.lower() and b not in dom:
                obs.append(f"Display name mentions '{b}' but the sender domain is {dom}")
                break
    auth = h.get("authentication-results", "").lower()
    for k in ("spf", "dkim", "dmarc"):
        if f"{k}=fail" in auth or f"{k}=softfail" in auth:
            obs.append(f"Authentication-Results reports {k.upper()} failure")
    return obs


def predict_email(text: str) -> dict:
    raw = validate_text(text, "email")
    loaded = registry.load(EMAIL_MODEL)
    if loaded is None:
        return unavailable("phishing_email", "phishing_email", "E-mail model has not been trained.",
                           "python main.py train --only email")
    model, meta = loaded
    parsed = parse_email(raw)
    body_text = (parsed["subject"] + " \n " + parsed["body"][:20_000])
    clean = clean_email_text(body_text)
    if len(clean) < 20:
        raise InvalidEvidenceError("email has too little readable text to analyse (need >= 20 characters)")
    p = float(model.predict_proba([clean])[:, 1][0])
    band = tuple(meta.get("uncertain_band", config.UNCERTAIN_BAND))
    label, conf = decide(p, band, "phishing", "legitimate")
    obs = _observations(body_text) + _header_observations(parsed["headers"])
    ev = {"observations": obs or ["No notable rule-based red flags"],
          "model_signals": {"terms_pushing_towards_phishing": _top_terms(model, clean, model.named_steps["tfidf"])},
          "parsed_subject": parsed["subject"][:200], "headers_present": parsed["has_headers"]}
    if not parsed["has_headers"]:
        ev["note"] = "No e-mail headers supplied: sender, Reply-To and authentication checks were skipped."
    return result(module="phishing_email", category="phishing_email", prediction=label, confidence=conf,
                  probability_positive=p, risk_level=risk_from(p, band, RELIABILITY_EMAIL["level"]), evidence=ev,
                  model_used=model_info(meta, EMAIL_MODEL), reliability=RELIABILITY_EMAIL,
                  limitations=meta.get("limitations", []))
