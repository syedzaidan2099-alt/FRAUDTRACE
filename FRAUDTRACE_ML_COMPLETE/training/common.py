"""Shared training utilities: model persistence with metadata, skip-if-trained logic, CLI flags."""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

import config


def parse_args(description: str) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--force", action="store_true", help="retrain even if a saved model exists")
    return ap.parse_args()


def model_paths(name: str) -> tuple[Path, Path]:
    return config.MODELS_DIR / f"{name}.joblib", config.MODELS_DIR / f"{name}.meta.json"


def already_trained(name: str, force: bool) -> bool:
    mp, _ = model_paths(name)
    if mp.exists() and not force:
        print(f"[skip] {name}: saved model exists at {mp}. Use --force to retrain.")
        return True
    return False


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()[:16]


def save_model(name: str, model, meta: dict) -> None:
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    mp, jp = model_paths(name)
    meta = {
        **meta,
        "model_file": mp.name,
        "trained_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__},
    }
    joblib.dump(model, mp, compress=3)
    jp.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    print(f"[saved] {mp} ({mp.stat().st_size/1e6:.2f} MB) + {jp.name}")


def print_metrics(tag: str, m: dict) -> None:
    extra = f" roc_auc={m['roc_auc']:.4f}" if "roc_auc" in m else ""
    print(f"  {tag:<28} n={m['n']:<6} acc={m['accuracy']:.4f} P={m['precision']:.4f} "
          f"R={m['recall']:.4f} F1={m['f1']:.4f}{extra}  CM={m['confusion_matrix']}")
