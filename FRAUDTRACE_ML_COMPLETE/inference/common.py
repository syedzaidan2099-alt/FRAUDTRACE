"""Result construction helpers shared by all predictors."""
from __future__ import annotations
from typing import Any, Optional

DISCLAIMER = ("Automated screening result from statistical models. It is a signal for human review, "
              "not proof that the evidence is or is not fraudulent.")


class InvalidEvidenceError(ValueError):
    """The submitted evidence is missing, malformed, too large or of an unsupported type."""


def decide(p_pos: float, band: tuple[float, float], pos_label: str, neg_label: str) -> tuple[str, Optional[float]]:
    """Map a positive-class probability to (label, confidence). Inside `band` the answer is 'uncertain'."""
    if band[0] <= p_pos <= band[1]:
        return "uncertain", None
    return (pos_label, p_pos) if p_pos > band[1] else (neg_label, 1.0 - p_pos)


def risk_from(p_pos: Optional[float], band: tuple[float, float], reliability: str) -> str:
    """high >= 0.85, medium above the uncertain band, otherwise low. Low-reliability modules cap at 'medium'."""
    if p_pos is None:
        return "unknown"
    r = "high" if p_pos >= 0.85 else "medium" if p_pos > band[1] else "low"
    if reliability == "low" and r == "high":
        r = "medium"
    return r


def model_info(meta: dict, name: str) -> dict:
    return {"name": name, "algorithm": meta.get("algorithm"), "trained_at_utc": meta.get("trained_at_utc"),
            "test_f1": (meta.get("test_metrics") or {}).get("f1"),
            "test_accuracy": (meta.get("test_metrics") or {}).get("accuracy"),
            **({"subset": meta["subset"]} if "subset" in meta else {}),
            **({"warnings": meta["_warnings"]} if meta.get("_warnings") else {})}


def result(*, module: str, category: str, status: str = "ok", prediction: Optional[str] = None,
           confidence: Optional[float] = None, probability_positive: Optional[float] = None,
           risk_level: str = "unknown", evidence: Optional[dict[str, Any]] = None, model_used: Optional[dict] = None,
           reliability: Optional[dict] = None, limitations: Optional[list[str]] = None,
           message: Optional[str] = None) -> dict:
    return {
        "module": module, "category": category, "status": status, "prediction": prediction,
        "confidence": None if confidence is None else round(float(confidence), 4),
        "probability_positive": None if probability_positive is None else round(float(probability_positive), 4),
        "confidence_note": ("model probability for the predicted class; not guaranteed to be calibrated"
                            if confidence is not None else None),
        "risk_level": risk_level, "supporting_evidence": evidence or {}, "model_used": model_used,
        "reliability": reliability, "limitations": limitations or [], "message": message,
    }


def unavailable(module: str, category: str, why: str, how: str, limitations: Optional[list[str]] = None) -> dict:
    """Honest 'no model' result: no prediction, no confidence."""
    return result(module=module, category=category, status="model_unavailable", message=why,
                  evidence={"how_to_enable": how}, limitations=limitations or [])
