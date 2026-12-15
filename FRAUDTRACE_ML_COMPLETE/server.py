"""FRAUDTRACE Full-Stack Integration Server
Place `server.py` and `fraudtrace_integrated.html` inside `FRAUDTRACE_ML_COMPLETE/`,
then run:
    python server.py
Open: http://127.0.0.1:8000
"""
from __future__ import annotations

import io
import json
import re
import sqlite3
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi import File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
import uvicorn

HERE = Path(__file__).resolve().parent
ML_ROOT = HERE if (HERE / "inference").exists() else (HERE / "FRAUDTRACE_ML_COMPLETE")
if not (ML_ROOT / "inference").exists():
    raise RuntimeError(
        f"Could not find FRAUDTRACE_ML_COMPLETE/inference directory near {HERE}. "
        "Place server.py inside the extracted FRAUDTRACE_ML_COMPLETE folder."
    )
sys.path.insert(0, str(ML_ROOT))

from api.app import app  # noqa: E402
from inference.unified import analyze  # noqa: E402
from preprocessing.text_cleaning import find_urls, registered_domain  # noqa: E402

FRONTEND_HTML = HERE / "fraudtrace_integrated.html"
DB_PATH = HERE / "fraudtrace_cases.db"


def _db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _db() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS cases (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                type TEXT NOT NULL,
                verdict TEXT NOT NULL,
                score INTEGER,
                date TEXT NOT NULL,
                status TEXT NOT NULL,
                summary TEXT NOT NULL,
                preview TEXT NOT NULL,
                notes TEXT NOT NULL,
                signals_json TEXT NOT NULL,
                entities_json TEXT NOT NULL,
                checks_json TEXT NOT NULL,
                raw_ml_json TEXT NOT NULL
            )
            """
        )


init_db()


def _row_to_case(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "title": row["title"],
        "type": row["type"],
        "verdict": row["verdict"],
        "score": row["score"],
        "date": row["date"],
        "status": row["status"],
        "summary": row["summary"],
        "preview": row["preview"],
        "notes": row["notes"],
        "signals": json.loads(row["signals_json"]),
        "entities": json.loads(row["entities_json"]),
        "checks": json.loads(row["checks_json"]),
        "raw_ml": json.loads(row["raw_ml_json"]),
    }


_EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
_UPI_RE = re.compile(
    r"\b[a-zA-Z0-9._-]{2,}@(?:okicici|oksbi|okhdfcbank|okaxis|ybl|ibl|axl|paytm|upi|apl|fbl|icici|sbi|hdfcbank)\b",
    re.I,
)
_PHONE_RE = re.compile(r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)")


def extract_entities(text: str) -> list[list[str]]:
    entities: list[list[str]] = []
    seen: set[tuple[str, str]] = set()

    def add(kind: str, val: str) -> None:
        val = val.strip()
        if val and (kind, val) not in seen:
            seen.add((kind, val))
            entities.append([kind, val])

    for u in find_urls(text, 15):
        clean_u = u.rstrip(".,);]>\"'")
        add("url", clean_u)
        dom = registered_domain(clean_u if "://" in clean_u else "http://" + clean_u)
        if dom:
            add("domain", dom)

    for upi in _UPI_RE.findall(text):
        add("upi", upi.lower())

    for em in _EMAIL_RE.findall(text):
        if not _UPI_RE.match(em):
            add("email", em.lower())

    for ph in _PHONE_RE.findall(text):
        add("phone", ph)

    return entities[:25]


def pdf_first_page_to_png(pdf_bytes: bytes) -> bytes:
    """Convert page 1 of a PDF to PNG bytes so `document_fraud_model` can scan it."""
    try:
        import pypdfium2 as pdfium  # type: ignore
    except ImportError as exc:
        raise ValueError(
            "PDF uploaded, but `pypdfium2` is not installed. Run `pip install pypdfium2` or upload a PNG/JPG scan."
        ) from exc
    try:
        pdf = pdfium.PdfDocument(pdf_bytes)
        try:
            if len(pdf) == 0:
                raise ValueError("The PDF has no pages.")
            bitmap = pdf[0].render(scale=2.0)
            pil_img = bitmap.to_pil()
        finally:
            pdf.close()
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        return buf.getvalue()
    except ValueError:
        raise
    except Exception as exc:  # noqa: BLE001 - PdfiumError etc. (corrupt, truncated or password-protected PDF)
        raise ValueError(
            "Could not read this PDF (it may be corrupt or password-protected). Upload a PNG/JPG scan instead."
        ) from exc


def map_ml_to_case(
    *,
    case_id: str,
    title: str,
    ui_type: str,
    preview: str,
    notes: str,
    ml_out: dict[str, Any],
) -> dict[str, Any]:
    results = ml_out.get("results", [])
    summary_obj = ml_out.get("summary", {})
    risk_level = summary_obj.get("risk_level", "unknown")

    scored = [r for r in results if r.get("status") == "ok" and r.get("probability_positive") is not None]
    top_prob = max((float(r["probability_positive"]) for r in scored), default=None)
    score = round(top_prob * 100) if top_prob is not None else None

    if risk_level == "high":
        verdict = "high_risk"
    elif risk_level == "medium":
        verdict = "suspicious"
    elif risk_level == "low":
        verdict = "low_risk"
    else:
        verdict = "inconclusive"

    signals: list[list[str]] = []
    checks: list[list[str]] = []
    entities = extract_entities(preview)

    for r in results:
        mod = r.get("module", "unknown")
        st = r.get("status", "unknown")
        pred = r.get("prediction")
        prob = r.get("probability_positive")
        rel = (r.get("reliability") or {}).get("level", "n/a")
        sev = (
            "high"
            if r.get("risk_level") == "high"
            else ("medium" if r.get("risk_level") == "medium" else ("low" if r.get("risk_level") == "low" else "info"))
        )

        if st == "model_unavailable":
            checks.append([mod, "Model not trained", r.get("message") or "Dataset not included"])
            continue

        checks.append([
            mod,
            f"Prediction: {pred or 'signals only'}" + (f" (p={prob:.2f})" if prob is not None else ""),
            f"Module reliability: {rel}",
        ])

        ev = r.get("supporting_evidence") or {}
        for obs in ev.get("observations", []):
            signals.append([obs, f"Detected by {mod} rule & lexical analyzer", sev, mod])

        msig = ev.get("model_signals") or {}
        for k, terms in msig.items():
            if terms:
                signals.append([
                    f"Top weighted features ({k.replace('_', ' ')})",
                    ", ".join(str(t) for t in terms[:8]),
                    sev,
                    mod,
                ])

        if "page_score" in ev:
            reg = ev.get("highest_scoring_region")
            loc = f" at patch (x={reg['x']}, y={reg['y']}, {reg['size']}px)" if reg else ""
            signals.append([
                f"Document patch anomaly score: {ev['page_score']} (threshold {ev.get('page_threshold')})",
                f"Scanned {ev.get('patches_scanned', 0)} text-bearing patches{loc}.",
                sev,
                mod,
            ])

        facts = ev.get("facts")
        if isinstance(facts, dict):
            w, h = facts.get("width"), facts.get("height")
            ela = facts.get("ela_mean")
            soft = facts.get("exif_software")
            signals.append([
                f"Image metadata & ELA ({w}×{h}px)",
                f"Mean Error Level Analysis: {ela if ela is not None else 'n/a'}"
                + (f" · EXIF Software: {soft}" if soft else " · No EXIF editing software tag"),
                "info",
                mod,
            ])

        for note in ev.get("notes", []):
            signals.append([note, "Image forensic observation", "info", mod])

        if ev.get("note"):
            signals.append(["Model caveat", str(ev["note"]), "info", mod])

        for lu in ev.get("linked_urls", []):
            u_str = lu.get("url", "")
            if u_str:
                entities.append(["url", u_str])
                if lu.get("risk_level") in ("high", "medium"):
                    signals.append([
                        f"Embedded URL flagged ({lu.get('prediction')})",
                        f"{u_str} — probability {lu.get('probability_positive')}",
                        "high" if lu.get("risk_level") == "high" else "medium",
                        "phishing_url_text",
                    ])

    return {
        "id": case_id,
        "title": title,
        "type": ui_type,
        "verdict": verdict,
        "score": score,
        "date": datetime.now(timezone.utc).isoformat(),
        "status": "completed",
        "summary": summary_obj.get("headline") or "Analysis complete.",
        "preview": preview[:4000],
        "notes": notes,
        "signals": signals,
        "entities": entities,
        "checks": checks,
        "raw_ml": ml_out,
    }


@app.get("/", include_in_schema=False)
def serve_frontend():
    if not FRONTEND_HTML.exists():
        raise HTTPException(404, "fraudtrace_integrated.html not found next to server.py")
    return FileResponse(FRONTEND_HTML, media_type="text/html")


@app.get("/api/investigations")
def list_investigations():
    with _db() as conn:
        rows = conn.execute("SELECT * FROM cases ORDER BY date DESC").fetchall()
    return [_row_to_case(r) for r in rows]


@app.get("/api/investigations/{case_id}")
def get_investigation(case_id: str):
    with _db() as conn:
        row = conn.execute("SELECT * FROM cases WHERE id = ?", (case_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Investigation not found")
    return _row_to_case(row)


@app.delete("/api/investigations")
def clear_investigations():
    with _db() as conn:
        conn.execute("DELETE FROM cases")
    return {"status": "ok"}


@app.post("/api/investigate")
async def create_investigation(
    evidence_type: str = Form(...),
    title: str = Form(""),
    text: str = Form(""),
    notes: str = Form(""),
    file: Optional[UploadFile] = File(None),
):
    case_id = "FT-" + uuid.uuid4().hex[:8].upper()
    ui_type = evidence_type.strip().lower()
    clean_title = title.strip() or f"Untitled {ui_type} investigation"

    try:
        if ui_type in ("text", "url", "email"):
            content = text.strip()
            if file is not None and file.filename:
                raw_bytes = await file.read()
                content = raw_bytes.decode("utf-8", errors="replace").strip()
            if not content:
                return JSONResponse(
                    {"status": "error", "error": {"message": "No text content provided."}}, status_code=400
                )

            mapped_type = "sms" if ui_type == "text" else ui_type
            ml_out = analyze(content, evidence_type=mapped_type)
            preview = content

        elif ui_type in ("image", "document", "audio"):
            if file is None or not file.filename:
                return JSONResponse({"status": "error", "error": {"message": "Please upload a file."}}, status_code=400)

            raw_bytes = await file.read()
            fname = file.filename
            preview = f"Uploaded file: {fname} ({len(raw_bytes) / 1024:.1f} KB)"

            if ui_type == "document":
                if fname.lower().endswith(".pdf") or raw_bytes[:4] == b"%PDF":
                    raw_bytes = pdf_first_page_to_png(raw_bytes)
                    fname = Path(fname).stem + "_page1.png"
                ml_out = analyze(raw_bytes, evidence_type="image", filename=fname, image_task="document_fraud")
            elif ui_type == "image":
                ml_out = analyze(raw_bytes, evidence_type="image", filename=fname, image_task="all")
            else:
                ml_out = analyze(raw_bytes, evidence_type="audio", filename=fname)
        else:
            return JSONResponse({"status": "error", "error": {"message": f"Unsupported type: {ui_type}"}}, status_code=400)

        if ml_out.get("status") == "error":
            return JSONResponse(ml_out, status_code=400)

        case_record = map_ml_to_case(
            case_id=case_id,
            title=clean_title,
            ui_type=ui_type,
            preview=preview,
            notes=notes.strip(),
            ml_out=ml_out,
        )

        with _db() as conn:
            conn.execute(
                """
                INSERT INTO cases (id, title, type, verdict, score, date, status, summary, preview, notes,
                                   signals_json, entities_json, checks_json, raw_ml_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    case_record["id"],
                    case_record["title"],
                    case_record["type"],
                    case_record["verdict"],
                    case_record["score"],
                    case_record["date"],
                    case_record["status"],
                    case_record["summary"],
                    case_record["preview"],
                    case_record["notes"],
                    json.dumps(case_record["signals"]),
                    json.dumps(case_record["entities"]),
                    json.dumps(case_record["checks"]),
                    json.dumps(case_record["raw_ml"]),
                ),
            )

        return {"status": "ok", "investigation": case_record}

    except ValueError as exc:
        return JSONResponse({"status": "error", "error": {"message": str(exc)}}, status_code=422)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"status": "error", "error": {"message": f"{type(exc).__name__}: {exc}"}}, status_code=500)


if __name__ == "__main__":
    print("Starting FRAUDTRACE Integrated Server at http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000)