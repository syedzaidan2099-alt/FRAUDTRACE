"""Module 7 - document fraud detection from document IMAGES (needs 07_fake_documents/**/{pristine,forged}/*).
Patch-level model: uses the dataset's pixel masks to label 128px patches; page score = max patch score.
Mask files: <data_dir>/_synthetic_receipts_meta/{labels.csv,masks/}."""
import csv
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score

import config
from evaluation.metrics import classification_summary, save_confusion_png, write_report
from preprocessing.document_patches import DocPatchModel, PATCH, STRIDE, page_patches
from preprocessing.image_features import extract_features
from training.common import already_trained, save_model, print_metrics
from training.media_training import media_cli

MODEL = "document_fraud_model"
LIMITS = [
    "SYNTHETIC-ONLY MODEL: trained on 160 procedurally generated receipt images whose only forgery is an altered grand-total "
    "box at the same place on every page (dataset README: 'smoke test, pipeline integration, baseline classifier only'). "
    "Scores say nothing about real-world forgery detection and must not be used to decide whether a real document is genuine.",
    "Patch classifier sees texture/compression/noise statistics of 128px windows only; it does not read the document or verify "
    "names, numbers, seals, QR codes or issuers. The page score is a monotone score, not a calibrated probability.",
    "Tiny test split (24 pages) from the same generator as training: metrics are optimistic and have very wide error bars.",
    "PDF input is not supported (convert pages to PNG/JPG first).",
]


def _patch_data(rows, root: Path, cache: Path):
    """Features for every text-bearing patch of every page, with patch label from the mask (>=20% overlap = forged,
    0 overlap = pristine, partial overlaps dropped) and the owning page index."""
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if int(z["n"]) == len(rows):
            return z["X"], z["y"], z["page"]
    X, y, page = [], [], []
    for i, r in enumerate(rows):
        img = Image.open(next(root.rglob(r["filename"]))).convert("RGB")
        mk = np.asarray(Image.open(root / "_synthetic_receipts_meta" / "masks" / r["mask_filename"]).convert("L")) > 127
        for x, yy, p in page_patches(img):
            ov = mk[yy:yy + PATCH, x:x + PATCH].mean()
            if 0 < ov < 0.20:
                continue
            X.append(extract_features(p)); y.append(int(ov >= 0.20)); page.append(i)
        if i % 40 == 0:
            print(f"  features {i}/{len(rows)}", flush=True)
    X, y, page = np.stack(X), np.array(y), np.array(page)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, X=X, y=y, page=page, n=len(rows))
    return X, y, page


def _page_scores(model: DocPatchModel, rows, root: Path, idx):
    out = []
    for i in idx:
        img = Image.open(next(root.rglob(rows[i]["filename"]))).convert("RGB")
        out.append(model.page_score(img))
    return np.array(out)


def main(a) -> int:
    if already_trained(MODEL, a.force):
        return 0
    root = a.data_dir or config.DATA_DIRS["document"]
    lab = root / "_synthetic_receipts_meta" / "labels.csv"
    if not lab.exists():
        print(f"[NO DATA] {lab} not found: this trainer needs the page labels + masks; no model trained."); return 2
    rows = list(csv.DictReader(open(lab, encoding="utf-8")))
    page_y = np.array([int(r["label"] == "forged") for r in rows])        # authentic->pristine(0), forged->forged(1)
    split = np.array([r["split"] for r in rows])
    print(f"[scan] {len(rows)} pages: pristine={(page_y == 0).sum()} forged={(page_y == 1).sum()}; "
          f"train/val/test = {(split == 'train').sum()}/{(split == 'val').sum()}/{(split == 'test').sum()} (supplied manifest, image-level)")
    X, y, pg = _patch_data(rows, root, config.MODELS_DIR / "_cache" / f"{MODEL}_patches.npz")
    print(f"[patches] {len(y)} text-bearing patches (forged-region={int(y.sum())}) from {len(rows)} pages")
    tr = np.isin(split[pg], ["train"]); va = split[pg] == "val"
    assert not set(pg[tr]) & set(pg[va]), "page leaked between train and val"
    # balance: keep all positive patches, up to 4x negatives (from pristine pages and from non-edited regions of forged pages)
    rng = np.random.default_rng(config.SEED)
    pos = np.nonzero(tr & (y == 1))[0]; neg = np.nonzero(tr & (y == 0))[0]
    neg = rng.choice(neg, min(len(neg), 4 * len(pos)), replace=False)
    fit = np.concatenate([pos, neg])
    best = None
    for lr, leaves in ((0.1, 15), (0.05, 31)):
        clf = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves, max_iter=300, early_stopping=True,
                                             validation_fraction=0.15, n_iter_no_change=20, l2_regularization=1.0,
                                             random_state=config.SEED).fit(X[fit], y[fit])
        f1 = f1_score(y[va], clf.predict(X[va]), zero_division=0)
        print(f"  lr={lr} leaves={leaves} val patch F1={f1:.4f}")
        if best is None or f1 > best[0]:
            best = (f1, clf, (lr, leaves))
    clf = best[1]
    model = DocPatchModel(clf)
    idx = {k: np.nonzero(split == k)[0] for k in ("train", "val", "test")}
    sc = {k: _page_scores(model, rows, root, idx[k]) for k in idx}
    # page threshold chosen on VALIDATION pages only (max F1; ties -> midpoint of the optimal range)
    cand = np.unique(np.round(sc["val"], 4)); f1s = [f1_score(page_y[idx["val"]], sc["val"] >= t, zero_division=0) for t in cand]
    thr = float(np.mean(cand[np.array(f1s) >= max(f1s) - 1e-9])); model.thr = thr
    print(f"[threshold] page-score threshold {thr:.4f} (chosen on validation pages only)")
    report = {"module": "document_fraud", "data_dir": str(root), "hyperparams": best[1].get_params()["learning_rate"],
              "n_pages": len(rows), "class_counts": {"0": int((page_y == 0).sum()), "1": int((page_y == 1).sum())},
              "n_patches": int(len(y)), "page_threshold": thr}
    for k in idx:
        report[k] = classification_summary(page_y[idx[k]], (sc[k] >= thr).astype(int), sc[k]); print_metrics(f"page {k}", report[k])
    te = split[pg] == "test"
    pp = clf.predict_proba(X[te])[:, 1]
    report["test_patch_level"] = classification_summary(y[te], (pp >= .5).astype(int), pp); print_metrics("patch test", report["test_patch_level"])
    report["overfitting_gap_f1_train_minus_test"] = report["train"]["f1"] - report["test"]["f1"]
    # shortcut diagnostic: whole-file size alone
    sz = np.array([[np.log1p(next(root.rglob(r["filename"])).stat().st_size)] for r in rows])
    from sklearn.linear_model import LogisticRegression
    ps = LogisticRegression(max_iter=500).fit(sz[idx["train"]], page_y[idx["train"]]).predict_proba(sz[idx["test"]])[:, 1]
    report["diagnostics"] = {"baseline_file_size_only": classification_summary(page_y[idx["test"]], (ps >= .5).astype(int), ps)}
    print_metrics("DIAG file-size only", report["diagnostics"]["baseline_file_size_only"])
    report["limitations"] = LIMITS
    write_report(MODEL, report)
    save_confusion_png(report["test"]["confusion_matrix"], ["pristine", "forged"], "document_fraud (synthetic) - test",
                       config.REPORTS_DIR / f"{MODEL}_confusion.png")
    save_model(MODEL, model, {"module": "document_fraud", "algorithm": "128px patch forensic features + HistGradientBoosting, page score = max",
                              "description": "pristine vs forged document pages (synthetic receipts, altered total)", "input": "image",
                              "classes": {"0": "pristine", "1": "forged"}, "threshold": thr, "uncertain_band": [0.35, 0.65],
                              "test_metrics": report["test"], "limitations": LIMITS, "synthetic_only": True, "patch_based": True,
                              "dataset": "FRAUDTRACE_Document_Forgery_Synthetic (160 pages)"})
    return 0


if __name__ == "__main__":
    sys.exit(main(media_cli(__doc__)))
