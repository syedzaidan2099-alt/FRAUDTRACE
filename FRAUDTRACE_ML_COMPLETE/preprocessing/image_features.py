"""Lightweight image-forensics features (NumPy + Pillow only; CPU friendly, no GPU / PyTorch needed).

Feature groups (fixed length, see FEATURE_NAMES):
  * ELA   - Error Level Analysis: difference between the image and a JPEG re-save at quality 90
  * noise - high-pass residual (image minus 3x3 median) statistics, global and block-wise
  * fft   - radial log-power spectrum profile (GAN / up-sampling artefacts live here)
  * color - channel mean/std and saturation statistics
The same function is used for training and inference.
"""
from __future__ import annotations
import io
from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image, ImageFilter, UnidentifiedImageError

MAX_SIDE = 1024
N_FFT_BINS = 16


def load_image(src: Union[str, Path, bytes, io.BytesIO]) -> Image.Image:
    """Open + validate an image; returns an RGB PIL image. Raises ValueError on unreadable input."""
    try:
        if isinstance(src, (bytes, bytearray)):
            src = io.BytesIO(src)
        img = Image.open(src)
        img.load()
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as e:
        raise ValueError("Not a readable image (unsupported format or corrupt file).") from e
    img = img.convert("RGB")
    w, h = img.size
    if w < 8 or h < 8:
        raise ValueError(f"Image too small ({w}x{h}); minimum is 8x8")
    if max(w, h) > MAX_SIDE:                       # centre crop (resizing would erase forensic traces)
        l, t = max(0, (w - MAX_SIDE) // 2), max(0, (h - MAX_SIDE) // 2)
        img = img.crop((l, t, l + min(w, MAX_SIDE), t + min(h, MAX_SIDE)))
    return img


def _ela_map(img: Image.Image, quality: int = 90) -> np.ndarray:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    re = Image.open(buf).convert("RGB")
    return np.abs(np.asarray(img, np.int16) - np.asarray(re, np.int16)).astype(np.float32)


def _blocks(a2d: np.ndarray, b: int) -> np.ndarray:
    h, w = a2d.shape
    h, w = h - h % b, w - w % b
    a = a2d[:h, :w].reshape(h // b, b, w // b, b)
    return a.mean(axis=(1, 3))


def _moments(x: np.ndarray) -> list[float]:
    x = x.ravel().astype(np.float64)
    m, s = x.mean(), x.std() + 1e-9
    return [m, s, float(((x - m) ** 3).mean() / s ** 3), float(((x - m) ** 4).mean() / s ** 4)]


def ela_array(img: Image.Image, quality: int = 90) -> np.ndarray:
    """Public helper (used for evidence/visualisation): per-pixel ELA magnitude, shape HxW."""
    return _ela_map(img, quality).mean(axis=2)


def extract_features(img: Image.Image) -> np.ndarray:
    gray = np.asarray(img.convert("L"), np.float32)
    h, w = gray.shape
    b = int(max(4, min(16, min(h, w) // 4)))

    ela = _ela_map(img)
    ela_g = ela.mean(axis=2)
    blk = _blocks(ela_g, b)
    f_ela = [*_moments(ela_g), float(np.percentile(ela_g, 95)), float(np.percentile(ela_g, 99)),
             float(ela_g.max()), float(blk.max() / (blk.mean() + 1e-6)), float(blk.std() / (blk.mean() + 1e-6)),
             *[float(ela[..., c].mean()) for c in range(3)]]

    med = np.asarray(img.convert("L").filter(ImageFilter.MedianFilter(3)), np.float32)
    res = gray - med
    rb = _blocks(np.abs(res), b)
    f_noise = [*_moments(res), float(np.abs(res).mean()), float(rb.max() / (rb.mean() + 1e-6)),
               float(rb.std() / (rb.mean() + 1e-6)),
               float(np.abs(np.diff(gray, axis=1)).mean()), float(np.abs(np.diff(gray, axis=0)).mean())]

    n = min(h, w)
    n = 1 << int(np.floor(np.log2(n))) if n >= 8 else n
    t, l = (h - n) // 2, (w - n) // 2
    patch = gray[t:t + n, l:l + n]
    win = np.hanning(n)[:, None] * np.hanning(n)[None, :]
    ps = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2((patch - patch.mean()) * win))) ** 2)
    yy, xx = np.indices(ps.shape)
    r = np.hypot(yy - n / 2, xx - n / 2) / (n / 2)
    edges = np.linspace(0, 1, N_FFT_BINS + 1)
    prof = np.array([ps[(r >= edges[i]) & (r < edges[i + 1])].mean() if np.any((r >= edges[i]) & (r < edges[i + 1])) else 0.0
                     for i in range(N_FFT_BINS)], np.float32)
    prof = prof / (prof[0] + 1e-6)
    f_fft = [*prof.tolist(), float(prof[-4:].mean() - prof[4:8].mean())]

    rgb = np.asarray(img, np.float32)
    hsv = np.asarray(img.convert("HSV"), np.float32)
    f_col = [*rgb.mean(axis=(0, 1)).tolist(), *rgb.std(axis=(0, 1)).tolist(),
             float(hsv[..., 1].mean()), float(hsv[..., 1].std())]

    return np.nan_to_num(np.asarray(f_ela + f_noise + f_fft + f_col, np.float32), nan=0.0, posinf=1e6, neginf=-1e6)


def _names() -> list[str]:
    ela = [f"ela_{k}" for k in ("mean", "std", "skew", "kurt", "p95", "p99", "max", "blockmax_ratio", "blockstd_ratio")] \
        + [f"ela_ch{c}" for c in range(3)]
    noise = [f"noise_{k}" for k in ("mean", "std", "skew", "kurt", "absmean", "blockmax_ratio", "blockstd_ratio",
                                    "grad_x", "grad_y")]
    fft = [f"fft_bin{i}" for i in range(N_FFT_BINS)] + ["fft_hf_minus_mid"]
    col = [f"rgb_mean{c}" for c in range(3)] + [f"rgb_std{c}" for c in range(3)] + ["sat_mean", "sat_std"]
    return ela + noise + fft + col


FEATURE_NAMES = _names()


def image_observations(img: Image.Image, raw: bytes | None = None) -> dict:
    """Descriptive, non-verdict facts about an image (metadata + ELA summary)."""
    info: dict = {"width": img.size[0], "height": img.size[1]}
    ela = ela_array(img)
    blk = _blocks(ela, int(max(4, min(16, min(ela.shape) // 4))))
    info["ela_mean"] = round(float(ela.mean()), 3)
    info["ela_block_max_over_mean"] = round(float(blk.max() / (blk.mean() + 1e-6)), 2)
    if raw is not None:
        try:
            src = Image.open(io.BytesIO(raw))
            info["format"] = src.format
            exif = getattr(src, "getexif", lambda: {})()
            info["has_exif"] = bool(exif)
            sw = exif.get(305) if exif else None          # EXIF tag 305 = Software
            if sw:
                info["exif_software"] = str(sw)[:80]
        except Exception:   # noqa: BLE001 - metadata is best-effort
            pass
    return info
