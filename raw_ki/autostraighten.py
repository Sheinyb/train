"""Automatic straightening: horizon and vertical lines (Hough transform)."""
from __future__ import annotations

import math

import cv2
import numpy as np


def detect_angle(img: np.ndarray, max_angle: float = 12.0) -> float | None:
    """Rotation (degrees, same convention as Settings.angle) that makes the
    dominant near-horizontal/near-vertical lines straight; None if unsure."""
    h, w = img.shape[:2]
    scale = 1200 / max(h, w) if max(h, w) > 1200 else 1.0
    small = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else img
    gray = cv2.cvtColor((np.clip(small, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(gray, 50, 150)
    sh, sw = gray.shape
    min_len = 0.12 * max(sh, sw)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 720, threshold=60, minLineLength=min_len, maxLineGap=6)
    if lines is None:
        return None
    devs, weights = [], []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        a = math.degrees(math.atan2(y2 - y1, x2 - x1))
        a = (a + 90) % 180 - 90           # -90..90, 0 = horizontal
        length = math.hypot(x2 - x1, y2 - y1)
        if abs(a) <= max_angle:
            dev = a                       # horizontal line tilted by a
        elif abs(abs(a) - 90) <= max_angle:
            dev = a - 90 if a > 0 else a + 90
            length *= 0.7                 # verticals can be perspective-skewed
        else:
            continue
        devs.append(dev)
        weights.append(length)
    if len(devs) < 2 and (not weights or weights[0] < 0.3 * max(sh, sw)):
        return None
    devs, weights = np.array(devs), np.array(weights)
    order = np.argsort(devs)
    cum = np.cumsum(weights[order])
    median = devs[order][np.searchsorted(cum, cum[-1] / 2)]
    near = np.abs(devs - median) < 1.0
    if weights[near].sum() < 0.4 * weights.sum():
        return None                       # no consistent direction
    angle = float(np.average(devs[near], weights=weights[near]))
    # Image y points down: a line rising to the right has a negative angle.
    # Settings.angle rotates the canvas the other way, hence the minus.
    angle = -angle
    return round(angle, 2) if abs(angle) >= 0.05 else 0.0
