"""Model registry: lazy loading + caching of saved models and their metadata."""
from __future__ import annotations
import json
import threading
import warnings
from pathlib import Path

import joblib
import sklearn

import config


class ModelLoadError(RuntimeError):
    """A model file exists but could not be loaded (corrupt, incompatible scikit-learn, ...)."""


_cache: dict[str, tuple] = {}
_lock = threading.Lock()


def available(name: str) -> bool:
    return (config.MODELS_DIR / f"{name}.joblib").exists()


def list_models(prefix: str = "") -> list[str]:
    return sorted(p.name[: -len(".joblib")] for p in config.MODELS_DIR.glob(f"{prefix}*.joblib"))


def load(name: str):
    """Return (model, meta) or None if the model has not been trained."""
    with _lock:
        if name in _cache:
            return _cache[name]
        mp = config.MODELS_DIR / f"{name}.joblib"
        if not mp.exists():
            return None
        meta_p = config.MODELS_DIR / f"{name}.meta.json"
        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
        trained_with = meta.get("versions", {}).get("scikit-learn")
        meta["_warnings"] = []
        if trained_with and trained_with.split(".")[:2] != sklearn.__version__.split(".")[:2]:
            meta["_warnings"].append(f"model trained with scikit-learn {trained_with} but {sklearn.__version__} "
                                     "is installed; retrain with `python main.py train` if results look wrong")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = joblib.load(mp)
        except Exception as e:  # noqa: BLE001
            raise ModelLoadError(f"Could not load model '{name}': {e}. Retrain it with "
                                 f"`python main.py train --force`.") from e
        _cache[name] = (model, meta)
        return _cache[name]


def clear_cache() -> None:
    with _lock:
        _cache.clear()
