"""Generic trainer for the image / audio modules (4-7).

These modules need data that was NOT in the supplied ZIP (see datasets/.../README.txt). The trainer therefore:
  1. scans the module's dataset folder for class sub-folders (e.g. real/ fake/, pristine/ forged/),
  2. REFUSES to train (exit code 2, clear message) if the data is missing or too small,
  3. otherwise extracts lightweight forensic features (cached on disk), trains HistGradientBoosting,
     evaluates on a held-out test split, runs shortcut/leakage diagnostics and saves the model.
Nothing is ever trained on synthetic or placeholder data when run normally.
"""
from __future__ import annotations
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

import config
from evaluation.metrics import classification_summary, save_confusion_png, write_report
from training.common import already_trained, save_model, print_metrics

NEG_WORDS = {"real", "authentic", "original", "pristine", "genuine", "bonafide", "bona-fide", "bona_fide", "live", "ham"}
POS_WORDS = {"fake", "forged", "tampered", "manipulated", "spoof", "spoofed", "synthetic", "deepfake", "generated",
             "forgery", "ai", "edited"}


def _label_from_path(p: Path, root: Path) -> int | None:
    """Closest ancestor folder whose lower-cased name is a known class word decides the label."""
    for part in reversed(p.relative_to(root).parts[:-1]):
        w = part.lower()
        if w in POS_WORDS:
            return 1
        if w in NEG_WORDS:
            return 0
    return None


def scan(root: Path, exts: set[str]) -> tuple[list[Path], list[int]]:
    files, labels = [], []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in exts and "_raw" not in p.parts:
            y = _label_from_path(p, root)
            if y is not None:
                files.append(p); labels.append(y)
    return files, labels


def _dedup_by_content(files, labels):
    seen, f2, l2 = set(), [], []
    for f, y in zip(files, labels):
        h = hashlib.md5(f.read_bytes()).hexdigest()
        if h not in seen:
            seen.add(h); f2.append(f); l2.append(y)
    return f2, l2


def _near_dup_groups(paths, max_hamming: int = 6) -> np.ndarray:
    """Group visually near-identical images (64-bit difference hash, Hamming <= max_hamming) so that an image and
    its edited / re-saved copy never land on opposite sides of the split. Images only; audio gets one group each."""
    from PIL import Image
    n = len(paths); H = np.zeros((n, 64), np.uint8)
    for i, p in enumerate(paths):
        try:
            with Image.open(p) as im:
                a = np.asarray(im.convert("L").resize((9, 8), Image.BILINEAR), np.float32)
            H[i] = (a[:, 1:] > a[:, :-1]).ravel()
        except Exception:  # noqa: BLE001 - not an image: keeps its own group
            H[i] = np.random.default_rng(i).integers(0, 2, 64)
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for i in range(n):
        d = (H[i + 1:] != H[i]).sum(1)
        for j in np.nonzero(d <= max_hamming)[0] + i + 1:
            parent[find(int(j))] = find(i)
    return np.array([find(i) for i in range(n)])


def _features(files, kind: str, cache: Path) -> tuple[np.ndarray, list[int]]:
    key = hashlib.md5("|".join(f"{f}:{f.stat().st_size}" for f in files).encode()).hexdigest()[:12]
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if str(z["key"]) == key:
            print(f"[cache] reusing cached features ({cache.name})")
            return z["X"], z["ok"].tolist()
    if kind == "image":
        from preprocessing.image_features import load_image, extract_features
        ex = lambda p: extract_features(load_image(p))
    else:
        from preprocessing.audio_features import load_audio, extract_features
        ex = lambda p: extract_features(load_audio(p))
    X, ok = [], []
    for i, f in enumerate(files):
        try:
            X.append(ex(f)); ok.append(i)
        except Exception as e:  # noqa: BLE001
            print(f"  [skip unreadable] {f.name}: {e}")
        if (i + 1) % 200 == 0:
            print(f"  features {i + 1}/{len(files)}")
    X = np.vstack(X)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, X=X, ok=np.array(ok), key=key)
    return X, ok


def run(module: str, model_name: str, data_dir: Path, kind: str, description: str,
        limitations: list[str], max_per_class: int = 3000, min_per_class: int = 50,
        force: bool = False, extra_meta: dict | None = None, fixed_split: dict | None = None) -> int:
    if already_trained(model_name, force):
        return 0
    exts = config.IMAGE_EXTS if kind == "image" else config.AUDIO_EXTS
    if not data_dir.exists():
        print(f"[NO DATA] {data_dir} does not exist."); return 2
    files, labels = scan(data_dir, exts)
    n_pos, n_neg = sum(labels), len(labels) - sum(labels)
    print(f"[scan] {data_dir}: {len(files)} labelled files (class0={n_neg}, class1={n_pos})")
    if min(n_pos, n_neg) < min_per_class:
        print(f"[NO TRAINING] Module '{module}' needs >= {min_per_class} files per class in class-named sub-folders "
              f"(e.g. real/ + fake/). Found {n_neg} / {n_pos}. The supplied ZIP contains no {kind} data for this "
              f"module, so NO model was trained and none will be fabricated. See README.md > 'Modules without data'.")
        return 2
    files, labels = _dedup_by_content(files, labels)
    rng = np.random.default_rng(config.SEED)
    keep = []
    for c in (0, 1):
        idx = [i for i, y in enumerate(labels) if y == c]
        rng.shuffle(idx); keep += idx[:max_per_class]
    files = [files[i] for i in keep]; labels = [labels[i] for i in keep]
    print(f"[data] {len(files)} files after content-dedup and cap of {max_per_class}/class")

    X, ok = _features(files, kind, config.MODELS_DIR / "_cache" / f"{model_name}_features.npz")
    y = np.array([labels[i] for i in ok]); paths = [files[i] for i in ok]
    ids = np.arange(len(y))
    groups = _near_dup_groups(paths) if kind == "image" else None
    if fixed_split is not None:
        sp = np.array([fixed_split.get(p.name, "") for p in paths])
        assert set(sp) <= {"train", "val", "test"} and all((sp == k).any() for k in ("train", "val", "test")), \
            "fixed_split must cover every file with train/val/test"
        tr_i, va_i, te_i = ids[sp == "train"], ids[sp == "val"], ids[sp == "test"]
        assert not (set(paths[i].name for i in tr_i) & set(paths[i].name for i in te_i))
        near = 0
        if groups is not None:
            near = len(set(groups[tr_i]) & set(groups[te_i]))
        print(f"[split] supplied manifest: train={len(tr_i)} val={len(va_i)} test={len(te_i)} "
              f"(image-level; {near} near-duplicate hash groups span train and test - not group-disjoint)")
        groups = None
    elif groups is not None and min(len(set(groups[y == c])) for c in (0, 1)) < 30:
        print("[split] too few distinct near-duplicate groups (images hash alike) - falling back to stratified random split")
        groups = None
    if fixed_split is not None:
        pass
    elif groups is not None:
        fold = np.full(len(y), -1)
        for k, (_, te) in enumerate(StratifiedGroupKFold(7, shuffle=True, random_state=config.SEED).split(ids, y, groups)):
            fold[te] = k
        te_i, va_i, tr_i = ids[fold == 0], ids[fold == 1], ids[fold >= 2]
        assert not (set(groups[tr_i]) & set(groups[te_i])) and not (set(groups[tr_i]) & set(groups[va_i])) \
            and not (set(groups[va_i]) & set(groups[te_i])), "near-duplicate group leaked across splits"
        print(f"[split] train={len(tr_i)} val={len(va_i)} test={len(te_i)} (stratified, near-duplicate-group-disjoint: "
              f"{len(set(groups))} groups; asserted)")
    else:
        tr_i, rest = train_test_split(ids, test_size=0.30, stratify=y, random_state=config.SEED)
        va_i, te_i = train_test_split(rest, test_size=0.5, stratify=y[rest], random_state=config.SEED)
        print(f"[split] train={len(tr_i)} val={len(va_i)} test={len(te_i)} (stratified random; "
              f"no speaker/source-image IDs available, so group leakage cannot be excluded)")

    best = None
    for lr, leaves in ((0.1, 15), (0.05, 31)):
        m = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves, max_iter=400, early_stopping=True,
                                           validation_fraction=0.15, n_iter_no_change=20, l2_regularization=1.0,
                                           random_state=config.SEED).fit(X[tr_i], y[tr_i])
        f1 = f1_score(y[va_i], m.predict(X[va_i]), zero_division=0)
        print(f"  lr={lr} leaves={leaves} val F1={f1:.4f}")
        if best is None or f1 > best[0]:
            best = (f1, m, (lr, leaves))
    model = best[1]

    def ev(i):
        p = model.predict_proba(X[i])[:, 1]
        return classification_summary(y[i], (p >= .5).astype(int), p)
    report = {"module": module, "data_dir": str(data_dir), "hyperparams": best[2],
              "n_files": int(len(y)), "class_counts": {"0": int((y == 0).sum()), "1": int((y == 1).sum())}}
    report["train"], report["val"], report["test"] = ev(tr_i), ev(va_i), ev(te_i)
    for k in ("train", "val", "test"):
        print_metrics(k, report[k])
    report["overfitting_gap_f1_train_minus_test"] = report["train"]["f1"] - report["test"]["f1"]
    print(f"[overfit] train-test F1 gap = {report['overfitting_gap_f1_train_minus_test']:.4f}")

    # ---- shortcut / leakage diagnostics: can the label be predicted from file format / size alone?
    ext = np.array([[p.suffix.lower() == ".png", p.suffix.lower() in (".jpg", ".jpeg"), np.log1p(p.stat().st_size)]
                    for p in paths], np.float32)
    sc = LogisticRegression(max_iter=500).fit(ext[tr_i], y[tr_i])
    ps = sc.predict_proba(ext[te_i])[:, 1]
    diag = {"baseline_file_format_and_size_only": classification_summary(y[te_i], (ps >= .5).astype(int), ps)}
    print_metrics("DIAG format+size only", diag["baseline_file_format_and_size_only"])
    if diag["baseline_file_format_and_size_only"]["accuracy"] > 0.85:
        msg = ("WARNING: class labels are predictable from file type/size alone "
               f"(acc={diag['baseline_file_format_and_size_only']['accuracy']:.2f}). "
               "The model may be learning compression/format differences rather than tampering.")
        print("  " + msg); diag["warning"] = msg
    report["diagnostics"] = diag
    report["limitations"] = limitations
    write_report(model_name, report)
    save_confusion_png(report["test"]["confusion_matrix"], ["class0", "class1"], f"{module} - test",
                       config.REPORTS_DIR / f"{model_name}_confusion.png")
    save_model(model_name, model, {"module": module, "algorithm": "forensic features + HistGradientBoosting",
                                   "description": description, "input": kind, "classes": {"0": "genuine", "1": "manipulated/synthetic"},
                                   "threshold": 0.5, "uncertain_band": list(config.UNCERTAIN_BAND),
                                   "test_metrics": report["test"], "limitations": limitations, **(extra_meta or {})})
    return 0


def media_cli(description: str) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--data-dir", type=Path, default=None, help="override the module's dataset folder")
    ap.add_argument("--max-per-class", type=int, default=3000)
    ap.add_argument("--min-per-class", type=int, default=50)
    return ap.parse_args()
