import pytest

from inference.unified import analyze, detect_text_type

SPAM = "URGENT! You have WON a £1000 prize. Call 09061701461 now to claim. Reply STOP to opt out"
HAM = "Hey are we still meeting at 6 for dinner? I'll bring the notes from class"
PHISH_MAIL = ("From: \"PayPal Support\" <service@paypa1-alerts.com>\nReply-To: help@random-mail.ru\n"
              "Subject: Action required: verify your account\n\nDear customer,\nWe noticed unusual activity on your account. "
              "Please click the link below to verify your account within 24 hours or it will be suspended.\n"
              "http://paypa1-alerts.com/verify/login.php")

REQUIRED_KEYS = {"module", "category", "status", "prediction", "confidence", "probability_positive", "risk_level",
                 "supporting_evidence", "model_used", "reliability", "limitations"}


@pytest.mark.parametrize("text,expected,", [
    ("http://example.com/login", "url"), ("example.com/path?x=1", "url"), ("http://192.0.2.45/login/bank/update.php", "url"),
    ("192.0.2.45/login", "url"), ("https://localhost:8080/x", "url"), (SPAM, "sms"), (PHISH_MAIL, "email"),
])
def test_type_detection(text, expected):
    assert detect_text_type(text)[0] == expected


def test_response_schema_and_url():
    r = analyze("http://paypa1-secure-login.verify-account.xyz/signin.php?id=88123")
    assert r["status"] == "ok" and r["evidence_type"] == "url"
    res = r["results"][0]
    assert REQUIRED_KEYS <= set(res)
    assert res["prediction"] in {"phishing", "legitimate", "uncertain"}
    assert 0 <= res["probability_positive"] <= 1
    assert res["limitations"] and res["model_used"]["name"] == "url_text_model"
    assert "disclaimer" in r["summary"]


def test_sms_spam_vs_ham():
    assert analyze(SPAM)["results"][0]["prediction"] == "scam_or_spam"
    assert analyze(HAM)["results"][0]["prediction"] == "legitimate"


def test_email_with_headers_gets_header_evidence():
    r = analyze(PHISH_MAIL)["results"][0]
    obs = " ".join(r["supporting_evidence"]["observations"])
    assert "Reply-To" in obs and r["reliability"]["level"] == "low"
    assert r["risk_level"] != "high"          # low-reliability modules are capped at 'medium'


def test_major_domain_guard_never_asserts_phishing():
    r = analyze("https://docs.google.com/document/d/1AbC/edit")["results"][0]
    assert r["prediction"] != "phishing"
    assert r["supporting_evidence"].get("domain_context")


@pytest.mark.parametrize("bad", ["", "   ", None, 123, [1, 2], b"%PDF-1.4 x", b"random bytes", {"a": 1}])
def test_bad_evidence_returns_structured_error(bad):
    r = analyze(bad)
    assert r["status"] == "error" and r["error"]["code"] and r["results"] == []


def test_oversized_inputs_rejected():
    assert analyze("a" * 5000, evidence_type="url")["status"] == "error"
    assert analyze("x " * 150_000, evidence_type="sms")["status"] == "error"


def test_unreadable_image_is_an_error_not_a_crash():
    png_header_only = b"\x89PNG\r\n\x1a\n" + b"\x00" * 20
    r = analyze(png_header_only)
    assert r["status"] == "error" and r["error"]["code"] == "unreadable_evidence"


def test_untrained_media_modules_say_so_instead_of_predicting(tmp_path, monkeypatch):
    import io
    import numpy as np
    from PIL import Image
    import config
    from inference import registry
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)       # empty models dir
    registry.clear_cache()
    buf = io.BytesIO(); Image.fromarray(np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)).save(buf, "PNG")
    r = analyze(buf.getvalue())
    assert r["status"] == "ok"
    unavailable = [x for x in r["results"] if x["status"] == "model_unavailable"]
    assert {x["module"] for x in unavailable} == {"image_manipulation", "deepfake_image", "document_fraud"}
    assert all(x["prediction"] is None and x["confidence"] is None for x in unavailable)
    assert r["summary"]["risk_level"] == "unknown"
    registry.clear_cache()


def test_tabular_features_roundtrip_and_validation():
    import json
    import config
    meta = json.loads((config.MODELS_DIR / "url_tabular_model.meta.json").read_text())
    ok = analyze({c: 0 for c in meta["features"]})
    assert ok["status"] == "ok" and ok["evidence_type"] == "url_features"
    bad = analyze({**{c: 0 for c in meta["features"]}, meta["features"][0]: "abc"})
    assert bad["status"] == "error"
