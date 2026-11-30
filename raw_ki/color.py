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


def curve_table(points, n: int = 1024) -> np.ndarray | None:
    """Monotone cubic (Fritsch–Carlson) interpolation through the control
    points -> lookup table with ``n`` entries (None for a linear curve)."""
    if not points or len(points) < 2:
        return None
    pts = sorted((float(x), float(y)) for x, y in points)
    if pts[0][0] > 0:
        pts.insert(0, (0.0, pts[0][1]))
    if pts[-1][0] < 1:
        pts.append((1.0, pts[-1][1]))
    x = np.array([p[0] for p in pts])
    y = np.array([p[1] for p in pts])
    h = np.diff(x)
    if np.any(h <= 0):
        return None
    d = np.diff(y) / h
    m = np.empty_like(y)
    m[0], m[-1] = d[0], d[-1]
    m[1:-1] = (d[:-1] + d[1:]) / 2
    for i in range(len(d)):  # keep the curve monotone between equal points
        if d[i] == 0:
            m[i] = m[i + 1] = 0
        else:
            a, b = m[i] / d[i], m[i + 1] / d[i]
            s = a * a + b * b
            if s > 9:
                t = 3 / np.sqrt(s)
                m[i], m[i + 1] = t * a * d[i], t * b * d[i]
    xs = np.linspace(0, 1, n)
    idx = np.clip(np.searchsorted(x, xs) - 1, 0, len(h) - 1)
    t = (xs - x[idx]) / h[idx]
    t2, t3 = t * t, t * t * t
    out = ((2 * t3 - 3 * t2 + 1) * y[idx] + (t3 - 2 * t2 + t) * h[idx] * m[idx]
           + (-2 * t3 + 3 * t2) * y[idx + 1] + (t3 - t2) * h[idx] * m[idx + 1])
    return np.clip(out, 0, 1).astype(np.float32)


def apply_curve(img: np.ndarray, points) -> np.ndarray:
    table = curve_table(points)
    if table is None:
        return img
    idx = np.clip(img, 0, 1) * np.float32(len(table) - 1)
    i0 = np.minimum(idx.astype(np.int32), len(table) - 2)
    f = idx - i0
    return table[i0] + (table[i0 + 1] - table[i0]) * f
