"""Lightweight audio features for synthetic-speech detection (NumPy + SciPy + soundfile; no PyTorch).

Mean/std of log-mel, MFCC (+deltas), linear-frequency cepstral coeffs (LFCC, good at high-frequency
vocoder artefacts) and basic spectral statistics, computed on a mono 16 kHz signal (max 10 s).
"""
from __future__ import annotations
import io
from pathlib import Path
from typing import Union

import numpy as np
from scipy.fft import dct
from scipy.signal import resample_poly, stft

SR = 16_000
MAX_SECONDS = 10
N_FFT, HOP = 512, 160
N_MELS, N_CEP = 40, 20


def load_audio(src: Union[str, Path, bytes]) -> np.ndarray:
    import soundfile as sf
    try:
        data, sr = sf.read(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else str(src),
                           dtype="float32", always_2d=True)
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"Not a readable audio file: {e}") from e
    x = data.mean(axis=1)
    if sr != SR:
        from math import gcd
        g = gcd(int(sr), SR)
        x = resample_poly(x, SR // g, int(sr) // g).astype(np.float32)
    if len(x) < SR // 2:
        raise ValueError("Audio too short (need >= 0.5 s)")
    x = x[: SR * MAX_SECONDS]
    peak = float(np.abs(x).max())
    return x / peak if peak > 0 else x


def _mel_fb(n_mels: int, n_fft: int, sr: int) -> np.ndarray:
    hz2mel = lambda f: 2595 * np.log10(1 + f / 700)
    mel2hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = mel2hz(np.linspace(hz2mel(0), hz2mel(sr / 2), n_mels + 2))
    bins = np.floor((n_fft + 1) * pts / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), np.float32)
    for m in range(1, n_mels + 1):
        l, c, r = bins[m - 1], bins[m], bins[m + 1]
        for k in range(l, c):
            fb[m - 1, k] = (k - l) / max(c - l, 1)
        for k in range(c, r):
            fb[m - 1, k] = (r - k) / max(r - c, 1)
    return fb


_FB = _mel_fb(N_MELS, N_FFT, SR)


def _delta(a: np.ndarray) -> np.ndarray:
    return np.gradient(a, axis=1)


def extract_features(x: np.ndarray) -> np.ndarray:
    _, _, Z = stft(x, fs=SR, nperseg=N_FFT, noverlap=N_FFT - HOP, boundary=None)
    P = np.abs(Z) ** 2 + 1e-10                      # (freq, frames)
    mel = np.log(_FB @ P + 1e-10)
    mfcc = dct(mel, axis=0, norm="ortho")[:N_CEP]
    lin_edges = np.linspace(0, P.shape[0], N_MELS + 1).astype(int)
    lin = np.log(np.stack([P[lin_edges[i]:max(lin_edges[i + 1], lin_edges[i] + 1)].mean(axis=0)
                           for i in range(N_MELS)]))
    lfcc = dct(lin, axis=0, norm="ortho")[:N_CEP]
    freqs = np.linspace(0, SR / 2, P.shape[0])[:, None]
    cent = (freqs * P).sum(0) / P.sum(0)
    cum = np.cumsum(P, axis=0) / P.sum(0)
    roll = freqs[np.argmax(cum >= 0.85, axis=0), 0]
    flat = np.exp(np.log(P).mean(0)) / P.mean(0)
    zcr = ((x[:-1] * x[1:]) < 0).mean()
    rms = np.sqrt((x ** 2).mean())
    hf = P[int(P.shape[0] * 0.75):].sum() / P.sum()
    parts = [mfcc.mean(1), mfcc.std(1), _delta(mfcc).std(1), lfcc.mean(1), lfcc.std(1),
             mel.mean(1)[::4], mel.std(1)[::4],
             np.array([cent.mean(), cent.std(), roll.mean(), roll.std(), flat.mean(), flat.std(), zcr, rms, hf])]
    return np.nan_to_num(np.concatenate(parts).astype(np.float32))


def feature_dim() -> int:
    return extract_features(np.random.default_rng(0).standard_normal(SR).astype(np.float32)).shape[0]
