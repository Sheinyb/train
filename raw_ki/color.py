"""Colour helpers: sRGB transfer, white balance, saturation."""
from __future__ import annotations

import math

import cv2
import numpy as np

TEMP_STOPS = 1.5   # +-100 on the temperature slider = +-1.5 stops red/blue ratio
TINT_STOPS = 0.75


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0).astype(np.float32, copy=False)
    out = np.empty_like(x)
    lo = x <= 0.04045
    out[lo] = x[lo] / 12.92
    out[~lo] = np.power((x[~lo] + 0.055) / 1.055, 2.4)
    return out


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0).astype(np.float32, copy=False)
    out = np.empty_like(x)
    lo = x <= 0.0031308
    out[lo] = x[lo] * 12.92
    out[~lo] = 1.055 * np.power(x[~lo], 1 / 2.4) - 0.055
    return out


def wb_gains(temp: float, tint: float) -> np.ndarray:
    """RGB multipliers relative to the camera white balance."""
    ev = temp / 100.0 * TEMP_STOPS
    r, b = 2.0 ** (ev / 2), 2.0 ** (-ev / 2)
    g = 2.0 ** (-tint / 100.0 * TINT_STOPS)
    gains = np.array([r, g, b], np.float32)
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return gains / np.float32(lum)


def wb_from_neutral(rgb_linear, temp: float, tint: float) -> tuple[float, float]:
    """Pipette: new (temp, tint) so that the sampled colour becomes grey."""
    r, g, b = (max(float(v), 1e-6) for v in rgb_linear)
    cur = wb_gains(temp, tint)
    new = cur * np.array([g / r, 1.0, g / b], np.float32)
    ev = math.log2(new[0] / new[2])
    t = ev / TEMP_STOPS * 100.0
    ti = -math.log2(new[1] / math.sqrt(new[0] * new[2])) / TINT_STOPS * 100.0
    return float(np.clip(t, -100, 100)), float(np.clip(ti, -100, 100))


def saturation(img: np.ndarray, amount: float) -> np.ndarray:
    """amount -1 = black & white, 0 = unchanged, +1 = double saturation."""
    if abs(amount) < 1e-3:
        return img
    gray = cv2.cvtColor(img.astype(np.float32, copy=False), cv2.COLOR_RGB2GRAY)[..., None]
    return np.clip(gray + (img - gray) * np.float32(1.0 + amount), 0.0, 1.0)
