"""FRAUDTRACE_ML command line.

  python main.py status                         which models are trained / missing
  python main.py train [--only url sms ...] [--force]
  python main.py predict "http://suspicious.example/login"      (type auto-detected)
  python main.py predict --file evidence.png [--type image]
  python main.py serve [--host 127.0.0.1] [--port 8000]
  python main.py test                           run the pytest suite
  python main.py report                         rebuild evaluation/reports/SUMMARY.md
"""
from __future__ import annotations
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

TRAINERS = {
    "url": "training/train_url.py", "url_tabular": "training/train_url_tabular.py", "sms": "training/train_sms.py",
    "email": "training/train_email.py", "image_forgery": "training/train_image_forgery.py",
    "deepfake_image": "training/train_deepfake_image.py", "audio_deepfake": "training/train_audio_deepfake.py",
    "document_fraud": "training/train_document_fraud.py",
}


def cmd_train(a) -> int:
    names = a.only or list(TRAINERS)
    summary = {}
    for n in names:
        if n not in TRAINERS:
            print(f"unknown module '{n}'. choices: {', '.join(TRAINERS)}"); return 1
        print(f"\n{'=' * 70}\n>>> {n}\n{'=' * 70}", flush=True)
        cmd = [sys.executable, str(ROOT / TRAINERS[n])] + (["--force"] if a.force else [])
        rc = subprocess.call(cmd, cwd=ROOT)
        summary[n] = {0: "trained (or already saved)", 2: "NOT TRAINED - no dataset available"}.get(rc, f"FAILED (exit {rc})")
    from evaluation.summarize import main as summarize
    summarize()
    print("\n" + "=" * 70 + "\nTRAINING SUMMARY")
    for k, v in summary.items():
        print(f"  {k:<16} {v}")
    return 1 if any("FAILED" in v for v in summary.values()) else 0


def cmd_status(_) -> int:
    import config
    from inference import registry
    for n in ("url_text_model", "url_tabular_model", "sms_model", "email_model", "image_forgery_model",
              "audio_deepfake_model", "document_fraud_model"):
        print(f"  {n:<24} {'trained' if registry.available(n) else 'NOT TRAINED (no data in package)' if n in ('image_forgery_model', 'audio_deepfake_model', 'document_fraud_model') else 'NOT TRAINED - run: python main.py train'}")
    deep = registry.list_models("deepfake_image_")
    print(f"  {'deepfake_image_*':<24} {', '.join(deep) if deep else 'NOT TRAINED (no data in package)'}")
    return 0


def cmd_predict(a) -> int:
    from inference.unified import analyze
    if a.file:
        data = Path(a.file).read_bytes()
        res = analyze(data, evidence_type=a.type, filename=a.file, image_task=a.image_task)
    elif a.evidence:
        res = analyze(a.evidence, evidence_type=a.type)
    else:
        print("give evidence text or --file"); return 1
    print(json.dumps(res, indent=2))
    return 0 if res["status"] == "ok" else 1


def cmd_serve(a) -> int:
    import uvicorn
    uvicorn.run("api.app:app", host=a.host, port=a.port, reload=False)
    return 0


def cmd_test(_) -> int:
    return subprocess.call([sys.executable, "-m", "pytest", "-q"], cwd=ROOT)


def cmd_report(_) -> int:
    from evaluation.summarize import main as summarize
    print(summarize().read_text()); return 0


def main() -> int:
    for stream in (sys.stdout, sys.stderr):            # Windows consoles default to a legacy code page
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("train"); t.add_argument("--only", nargs="+", choices=list(TRAINERS)); t.add_argument("--force", action="store_true")
    t.set_defaults(fn=cmd_train)
    sp.add_parser("status").set_defaults(fn=cmd_status)
    p = sp.add_parser("predict"); p.add_argument("evidence", nargs="?"); p.add_argument("--file")
    p.add_argument("--type", choices=["url", "sms", "email", "image", "audio", "url_features"])
    p.add_argument("--image-task", default="all", choices=["all", "image_manipulation", "deepfake_image", "document_fraud"])
    p.set_defaults(fn=cmd_predict)
    s = sp.add_parser("serve"); s.add_argument("--host", default="127.0.0.1"); s.add_argument("--port", type=int, default=8000)
    s.set_defaults(fn=cmd_serve)
    sp.add_parser("test").set_defaults(fn=cmd_test)
    sp.add_parser("report").set_defaults(fn=cmd_report)
    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
