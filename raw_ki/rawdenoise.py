"""Noise reduction on the RAW sensor data, *before* demosaicing.

Each of the four Bayer colour planes is variance-stabilised with the
generalised Anscombe transform (the Poisson-Gaussian noise model is fitted
to the photo itself), smoothed with a soft-thresholded à-trous wavelet
decomposition and transformed back.

Measured with synthetic sensor noise (ISO 1600/6400 levels on an ISO 100
a6700 RAW): on its own or together with the classic denoiser it gains about
1 dB, but in front of the AI denoiser (SCUNet, trained on demosaiced camera
noise) it costs 0.3–2 dB. It is therefore only used automatically when the
AI model is missing, and offered as an optional slider otherwise.
"""
from __future__ import annotations

import logging

import cv2
import numpy as np

log = logging.getLogger(__name__)
_KERN = np.float32([1, 4, 6, 4, 1]) / 16
# std of the B3-spline detail bands for unit white noise
_BAND_NOISE = (0.80, 0.27, 0.12, 0.06)
_BAND_WEIGHT = (1.0, 0.6, 0.35, 0.2)


def fit_noise(plane: np.ndarray):
    """(a, b) of var = a * signal + b from 16x16 blocks of pixel differences."""
    d = plane[:, 1::2] - plane[:, 0:-1:2]
    m = (plane[:, 1::2] + plane[:, 0:-1:2]) * 0.5
    h, w = d.shape
    h -= h % 16
    w -= w % 16
    if h < 64 or w < 64:
        return None
    d = d[:h, :w].reshape(h // 16, 16, w // 16, 16)
    m = m[:h, :w].reshape(h // 16, 16, w // 16, 16)
    v = (np.median(d * d, axis=(1, 3)) / 2 / 0.4549).ravel()   # median of chi²(1) = 0.4549
    mm = m.mean(axis=(1, 3)).ravel()
    ok = mm > 1
    if ok.sum() < 64:
        return None
    bins = np.quantile(mm[ok], np.linspace(0, 0.9, 16))
    xs, ys = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        s = ok & (mm >= lo) & (mm < hi)
        if s.sum() >= 6:
            xs.append(float(np.median(mm[s])))
            ys.append(float(np.percentile(v[s], 15)))   # low percentile: texture is not noise
    if len(xs) < 4:
        return None
    a, b = np.polyfit(xs, ys, 1)
    return max(float(a), 0.05), max(float(b), 0.5)


def _gat(x, a, b):
    return 2.0 / a * np.sqrt(np.maximum(a * x + 0.375 * a * a + b, 0.0))


def _igat(y, a, b):
    y = np.maximum(y, 1e-3)
    return ((a * y / 2.0) ** 2 - 0.375 * a * a - b) / a


def _atrous(y: np.ndarray, strength: float) -> np.ndarray:
    out = np.zeros_like(y)
    cur = y
    for i, (nl, wt) in enumerate(zip(_BAND_NOISE, _BAND_WEIGHT)):
        k = np.zeros(4 * 2 ** i + 1, np.float32)
        k[:: 2 ** i] = _KERN
        nxt = cv2.sepFilter2D(cur, -1, k, k, borderType=cv2.BORDER_REFLECT)
        det = cur - nxt
        t = np.float32(3.0 * strength * nl * wt)
        out += np.sign(det) * np.maximum(np.abs(det) - t, 0)
        cur = nxt
    return out + cur


def denoise_cfa(raw: np.ndarray, black, pattern: np.ndarray, white: int, strength: float) -> np.ndarray:
    """Denoised copy of a Bayer mosaic (uint16, same shape)."""
    out = raw.astype(np.float32)
    for i in range(2):
        for j in range(2):
            bl = float(black[int(pattern[i, j])])
            p = out[i::2, j::2] - bl
            prm = fit_noise(p)
            if prm is None:
                continue
            a, b = prm
            out[i::2, j::2] = _igat(_atrous(_gat(p, a, b).astype(np.float32), strength), a, b) + bl
    return np.clip(np.round(out), 0, white).astype(raw.dtype)


def apply(raw_obj, strength: float) -> bool:
    """Denoise a ``rawpy`` object in place before ``postprocess``.

    Only for 2x2 Bayer sensors (X-Trans and Foveon are left alone)."""
    if strength <= 0.001:
        return False
    try:
        pat = np.asarray(raw_obj.raw_pattern)
        if pat is None or pat.shape != (2, 2) or raw_obj.num_colors < 3:
            return False
        img = raw_obj.raw_image
        black = list(raw_obj.black_level_per_channel)
        img[...] = denoise_cfa(img, black, pat, int(raw_obj.white_level), float(min(strength, 1.0)))
        return True
    except Exception as e:
        log.warning("RAW-Vorentrauschen nicht möglich: %s", e)
        return False
