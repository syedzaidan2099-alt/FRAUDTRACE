"""Module 1 - phishing URL prediction (raw URL text model + pre-computed-feature tabular model)."""
from __future__ import annotations
import re

import numpy as np
import pandas as pd

import config
from inference import registry
from inference.common import InvalidEvidenceError, decide, model_info, result, risk_from, unavailable
from preprocessing.text_cleaning import normalize_url, registered_domain, url_host
from preprocessing.url_features import url_observations

TEXT_MODEL, TAB_MODEL = "url_text_model", "url_tabular_model"
_URL_OK = re.compile(r"^[^\s<>\"']+$")

RELIABILITY_TEXT = {"level": "low", "reason": "Test F1 ~0.91 on a domain-disjoint split of a dataset whose legitimate "
                    "and phishing URLs were sampled differently; real-world performance is unknown."}


# Domains where a lexical model trained on this data is known to over-flag (see README "Known weaknesses").
MAJOR_FIRST_PARTY = {
    "google.com", "youtube.com", "microsoft.com", "live.com", "office.com", "microsoftonline.com", "apple.com",
    "icloud.com", "amazon.com", "amazon.in", "amazon.co.uk", "amazon.de", "github.com", "wikipedia.org",
    "wikimedia.org", "facebook.com", "instagram.com", "linkedin.com", "twitter.com", "x.com", "paypal.com",
    "netflix.com", "reddit.com", "stackoverflow.com", "yahoo.com", "bing.com", "zoom.us", "adobe.com",
    "whatsapp.com", "flipkart.com", "paytm.com", "bbc.com", "bbc.co.uk", "nytimes.com", "mozilla.org",
}
# Platforms where ANYONE can publish pages - both legitimate and phishing content live here.
USER_CONTENT_HOSTS = ("docs.google.com", "drive.google.com", "sites.google.com", "forms.gle", "forms.office.com",
                      "sharepoint.com", "onedrive.live.com", "1drv.ms", "dropbox.com", "github.io", "notion.site",
                      "storage.googleapis.com", "firebaseapp.com", "web.app", "appspot.com", "weebly.com",
                      "wixsite.com", "blogspot.com", "netlify.app", "herokuapp.com", "000webhostapp.com")


def domain_context(url: str) -> tuple[str | None, str]:
    host, reg = url_host(url), registered_domain(url)
    if any(host == h or host.endswith("." + h) for h in USER_CONTENT_HOSTS):
        return "user_content_platform", (f"{host} is a platform where anyone can publish pages; the domain alone "
                                         "says nothing about a specific page")
    if reg in MAJOR_FIRST_PARTY:
        return "major_first_party", (f"{reg} is a major, well-known domain; path-level text cannot show whether a "
                                     "specific page or account is malicious")
    return None, ""


def validate_url(url) -> str:
    if not isinstance(url, str):
        raise InvalidEvidenceError("url must be a string")
    u = url.strip()
    if not u:
        raise InvalidEvidenceError("url is empty")
    if len(u) > config.MAX_URL_CHARS:
        raise InvalidEvidenceError(f"url longer than {config.MAX_URL_CHARS} characters")
    if not _URL_OK.match(u):
        raise InvalidEvidenceError("url contains whitespace or illegal characters (<>\"')")
    return u


def _top_fragments(pipe, text: str, k: int = 6) -> list[str]:
    vec, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    x = vec.transform([text])
    contrib = x.multiply(clf.coef_[0]).tocoo()
    pairs = sorted(zip(contrib.data, contrib.col), reverse=True)
    names = vec.get_feature_names_out()
    out, seen = [], []
    for v, j in pairs:
        frag = names[j]
        if v > 0 and not any(frag in s or s in frag for s in seen):
            out.append(frag); seen.append(frag)
        if len(out) >= k:
            break
    return out


def predict_url(url: str) -> dict:
    u = validate_url(url)
    loaded = registry.load(TEXT_MODEL)
    obs = url_observations(u)
    if loaded is None:
        return unavailable("phishing_url", "phishing_url", "URL model has not been trained.",
                           "python main.py train --only url")
    model, meta = loaded
    norm = normalize_url(u)
    p = float(model.predict_proba([norm])[:, 1][0])
    band = tuple(meta.get("uncertain_band", config.UNCERTAIN_BAND))
    label, conf = decide(p, band, "phishing", "legitimate")
    ev = {"observations": obs or ["No notable lexical red flags from the rule checks"],
          "model_signals": {"url_fragments_pushing_towards_phishing": _top_fragments(model, norm)},
          "normalised_input": norm}
    risk = risk_from(p, band, RELIABILITY_TEXT["level"])
    ctx, note = domain_context(u)
    if ctx and label == "phishing":
        # Guard against the model's known false positives on big platforms: do not assert phishing.
        ev["domain_context"] = {"kind": ctx, "note": note,
                                "raw_model_prediction": {"prediction": label, "probability_positive": round(p, 4)},
                                "guard_applied": "prediction downgraded from 'phishing' to 'uncertain'"}
        label, conf = "uncertain", None
        risk = "medium" if ctx == "user_content_platform" else "low"
    elif ctx:
        ev["domain_context"] = {"kind": ctx, "note": note}
    return result(module="phishing_url_text", category="phishing_url", prediction=label, confidence=conf,
                  probability_positive=p, risk_level=risk,
                  evidence=ev, model_used=model_info(meta, TEXT_MODEL), reliability=RELIABILITY_TEXT,
                  limitations=meta.get("limitations", []))


def predict_url_features(features: dict) -> dict:
    """Score the Vrbancic 111-feature vector (cannot be derived from a raw URL string)."""
    loaded = registry.load(TAB_MODEL)
    if loaded is None:
        return unavailable("phishing_url_tabular", "phishing_url", "Tabular URL model has not been trained.",
                           "python main.py train --only url_tabular")
    model, meta = loaded
    cols = meta["features"]
    if not isinstance(features, dict):
        raise InvalidEvidenceError("features must be an object mapping feature name -> number")
    missing = [c for c in cols if c not in features]
    extra = [c for c in features if c not in cols]
    if missing:
        raise InvalidEvidenceError(f"missing {len(missing)} required features, e.g. {missing[:5]}")
    try:
        row = pd.DataFrame([{c: float(features[c]) for c in cols}], columns=cols)
    except (TypeError, ValueError) as e:
        raise InvalidEvidenceError(f"all feature values must be numeric: {e}") from e
    if not np.isfinite(row.values).all():
        raise InvalidEvidenceError("feature values must be finite numbers")
    p = float(model.predict_proba(row)[:, 1][0])
    band = tuple(meta.get("uncertain_band", config.UNCERTAIN_BAND))
    label, conf = decide(p, band, "phishing", "legitimate")
    rel = {"level": "moderate", "reason": "Test F1 ~0.96 on a random split (no domain grouping possible); "
           "depends on network-derived features supplied by the caller."}
    return result(module="phishing_url_tabular", category="phishing_url", prediction=label, confidence=conf,
                  probability_positive=p, risk_level=risk_from(p, band, "moderate"),
                  evidence={"ignored_unknown_features": extra[:10]}, model_used=model_info(meta, TAB_MODEL),
                  reliability=rel, limitations=meta.get("limitations", []))
