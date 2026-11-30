"""Automatic straightening: horizon and vertical lines (Hough transform).

Tuned on real photos: perspective lines (bridges, roads), converging
verticals of tall buildings and foliage must not trigger a rotation, so a
tilt is only reported when several long lines agree.
"""
from __future__ import annotations

import math

import cv2
import numpy as np


def detect_angle(img: np.ndarray, max_angle: float = 8.0) -> float | None:
    """Rotation (degrees, same convention as Settings.angle) that makes the
    dominant horizontal/vertical lines straight; None if not sure."""
    a, _ = detect_angle_ex(img, max_angle)
    return a


def detect_angle_ex(img: np.ndarray, max_angle: float = 8.0) -> tuple[float | None, int]:
    """(angle, number of independent line groups that agree: 1 or 2)."""
    h, w = img.shape[:2]
    scale = 1200 / max(h, w) if max(h, w) > 1200 else 1.0
    small = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else img
    gray = cv2.cvtColor((np.clip(small, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(gray, 50, 150)
    sh, sw = gray.shape
    longest = max(sh, sw)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 720, threshold=60, minLineLength=0.15 * longest, maxLineGap=6)
    if lines is None:
        return None, 0
    horiz, left, right, center = [], [], [], []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        a = math.degrees(math.atan2(y2 - y1, x2 - x1))
        a = (a + 90) % 180 - 90           # -90..90, 0 = horizontal
        length = math.hypot(x2 - x1, y2 - y1)
        xm = (x1 + x2) / 2 / sw
        if abs(a) <= max_angle and length >= 0.2 * longest:
            horiz.append((a, length))
        elif abs(abs(a) - 90) <= max_angle and length >= 0.15 * longest:
            dev = a - 90 if a > 0 else a + 90
            (left if xm < 0.4 else right if xm > 0.6 else center).append((dev, length))

    def consensus(items, min_lines=2):
        """Weighted median if enough lines agree within 0.5 degrees."""
        if len(items) < min_lines:
            return None
        d = np.array([i[0] for i in items])
        wgt = np.array([i[1] for i in items]) ** 2      # long lines count much more
        order = np.argsort(d)
        cum = np.cumsum(wgt[order])
        med = d[order][np.searchsorted(cum, cum[-1] / 2)]
        near = np.abs(d - med) < 0.5
        if near.sum() < min_lines or wgt[near].sum() < 0.6 * wgt.sum():
            return None
        return float(np.average(d[near], weights=wgt[near]))

    estimates = []
    h_est = consensus(horiz)
    if h_est is None and horiz:
        # a single, very long horizontal line (sea or plain horizon) is enough
        a, length = max(horiz, key=lambda i: i[1])
        if length >= 0.5 * longest and sum(1 for d, _ in horiz if abs(d - a) > 1.0) == 0:
            h_est = a
    if h_est is not None:
        estimates.append(h_est)
    # Converging verticals (camera tilted up) lean in opposite directions on
    # the left and right: only their average says something about rotation.
    l_est, r_est, c_est = consensus(left, 1), consensus(right, 1), consensus(center, 2)
    if l_est is not None and r_est is not None:
        estimates.append((l_est + r_est) / 2)
    elif c_est is not None:
        estimates.append(c_est)
    if not estimates:
        return None, 0
    if len(estimates) == 2 and abs(estimates[0] - estimates[1]) > 1.0:
        return None, 0                    # horizontals and verticals disagree
    angle = float(np.mean(estimates))
    # Image y points down: a line rising to the right has a negative angle.
    # Settings.angle rotates the canvas the other way, hence the minus.
    angle = -angle
    return (round(angle, 2) if abs(angle) >= 0.05 else 0.0), len(estimates)
