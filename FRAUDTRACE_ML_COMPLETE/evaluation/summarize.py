"""Collect the JSON reports written by the training scripts into evaluation/reports/SUMMARY.md."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

ROWS = [("url_text_model", "Phishing URL (raw URL text)"), ("url_tabular_model", "Phishing URL (111 precomputed features)"),
        ("sms_model", "Scam / spam SMS"), ("email_model", "Phishing e-mail"),
        ("image_forgery_model", "Image manipulation"), ("document_fraud_model", "Document fraud"),
        ("audio_deepfake_model", "Audio deepfake")]


def main() -> Path:
    lines = ["# FRAUDTRACE_ML - held-out test results", "",
             "| Module | Test n | Accuracy | Precision | Recall | F1 | ROC-AUC | Train-Test F1 gap | Split |", "|---|---|---|---|---|---|---|---|---|"]
    reports = sorted(config.REPORTS_DIR.glob("deepfake_image_*_report.json"))
    named = [(config.REPORTS_DIR / f"{k}_report.json", t) for k, t in ROWS] + \
            [(p, f"Deepfake image ({p.stem.replace('deepfake_image_', '').replace('_model_report', '')})") for p in reports]
    for p, title in named:
        if not p.exists():
            lines.append(f"| {title} | - | not trained: no training data in the supplied package | | | | | | |")
            continue
        r = json.loads(p.read_text()); t = r["test"]
        lines.append(f"| {title} | {t['n']} | {t['accuracy']:.4f} | {t['precision']:.4f} | {t['recall']:.4f} | {t['f1']:.4f} | "
                     f"{t.get('roc_auc', float('nan')):.4f} | {r['overfitting_gap_f1_train_minus_test']:+.4f} | {r.get('split', 'stratified random')} |")
    if not reports:
        lines.append("| Deepfake image | - | not trained: no training data in the supplied package | | | | | | |")
    lines += ["", "Scores describe the held-out test split of the supplied datasets only. See README 'Known weaknesses' - "
              "several datasets have collection biases that make these numbers optimistic."]
    out = config.REPORTS_DIR / "SUMMARY.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    print(main().read_text())
