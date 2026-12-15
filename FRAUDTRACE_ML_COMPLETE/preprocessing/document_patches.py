"""Patch-level document forensics (module 07). A page is scanned with a sliding window; each text-bearing patch gets the shared
forensic features (ELA/noise/FFT/colour) and a classifier score; the page score is the maximum patch score. No position is
hard-coded: patches are classified without their coordinates."""
from __future__ import annotations
import numpy as np
from PIL import Image

from preprocessing.image_features import extract_features

PATCH, STRIDE, MIN_STD = 128, 64, 6.0
MAX_PAGE_SIDE = 2400          # refuse absurd inputs (cost grows with area)


def page_patches(img: Image.Image):
    """Yield (x, y, patch_image) for windows containing ink/texture (gray std >= MIN_STD). Full resolution, no crop."""
    img = img.convert("RGB"); w, h = img.size
    if max(w, h) > MAX_PAGE_SIDE:
        raise ValueError(f"page larger than {MAX_PAGE_SIDE}px side")
    g = np.asarray(img.convert("L"), np.float32)
    for y in range(0, max(1, h - PATCH + 1), STRIDE):
        for x in range(0, max(1, w - PATCH + 1), STRIDE):
            if g[y:y + PATCH, x:x + PATCH].std() >= MIN_STD:
                yield x, y, img.crop((x, y, x + PATCH, y + PATCH))


class DocPatchModel:
    """clf: fitted sklearn classifier on patch features; thr: page-score threshold chosen on validation pages."""
    def __init__(self, clf, thr: float = 0.5):
        self.clf, self.thr = clf, float(thr)

    def patch_scores(self, img: Image.Image) -> tuple[np.ndarray, np.ndarray]:
        pts = list(page_patches(img))
        if not pts:
            return np.zeros((0, 2), int), np.zeros(0)
        X = np.stack([extract_features(p) for _, _, p in pts])
        return np.array([(x, y) for x, y, _ in pts]), self.clf.predict_proba(X)[:, 1]

    def page_score(self, img: Image.Image) -> float:
        _, s = self.patch_scores(img)
        return float(s.max()) if len(s) else 0.0

    def calibrated(self, score: float) -> float:
        """Piecewise-linear map so the chosen threshold sits at 0.5 (a monotone score, NOT a calibrated probability)."""
        t = min(max(self.thr, 1e-6), 1 - 1e-6)
        return 0.5 * score / t if score < t else 0.5 + 0.5 * (score - t) / (1 - t)
