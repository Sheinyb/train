"""Automatic masks for local adjustments.

* **Motiv (subject)**: IS-Net (Qin et al., "Highly Accurate Dichotomous
  Image Segmentation", Apache 2.0) – a neural network that separates the
  main subject from the background.
* **Himmel (sky)**: image analysis (colour, brightness, texture, connection
  to the upper image border), excluding the AI subject mask, refined with an
  edge-aware guided filter so that tree tops and buildings keep clean edges.

Masks are computed once on a reduced image and scaled to any size.
"""
from __future__ import annotations

import logging
import threading

import cv2
import numpy as np

from .models import create_session

log = logging.getLogger(__name__)
MASK_SIZE = 1024
SUBJECT_MODEL = "subject_isnet.onnx"


def guided_filter(guide: np.ndarray, src: np.ndarray, radius: int, eps: float = 1e-3) -> np.ndarray:
    """Edge-preserving smoothing of ``src`` following the edges of ``guide``."""
    g = guide.astype(np.float32)
    p = src.astype(np.float32)
    k = (2 * radius + 1, 2 * radius + 1)
    mean_g = cv2.blur(g, k)
    mean_p = cv2.blur(p, k)
    cov = cv2.blur(g * p, k) - mean_g * mean_p
    var = cv2.blur(g * g, k) - mean_g * mean_g
    a = cov / (var + eps)
    b = mean_p - a * mean_g
    return cv2.blur(a, k) * g + cv2.blur(b, k)


class SubjectSegmenter:
    def __init__(self, model_path, use_gpu: bool = True):
        self.session = create_session(model_path, use_gpu)
        self.input_name = self.session.get_inputs()[0].name
        shape = self.session.get_inputs()[0].shape
        self.size = int(shape[2]) if isinstance(shape[2], int) else MASK_SIZE
        self._lock = threading.Lock()

    def __call__(self, img: np.ndarray) -> np.ndarray:
        """Subject probability (0..1) with the size of ``img``."""
        h, w = img.shape[:2]
        x = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA).astype(np.float32)
        x = x / max(float(x.max()), 1e-6) - 0.5
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
        with self._lock:
            try:
                out = self.session.run(None, {self.input_name: x})[0][0, 0]
            except Exception as e:
                log.warning("Motiverkennung auf GPU fehlgeschlagen (%s) – CPU", e)
                from .models import model_path

                self.session = create_session(model_path(SUBJECT_MODEL), use_gpu=False)
                out = self.session.run(None, {self.input_name: x})[0][0, 0]
        m = np.clip(out, 0, 1).astype(np.float32)
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
        gray = cv2.cvtColor(img.astype(np.float32), cv2.COLOR_RGB2GRAY)
        m = guided_filter(gray, m, max(2, int(max(h, w) / 300)), 1e-3)
        return np.clip(m, 0, 1)


def sky_mask(img: np.ndarray, subject: np.ndarray | None = None) -> np.ndarray:
    """Sky probability (0..1) for an sRGB image (any size)."""
    h, w = img.shape[:2]
    s = 512 / max(h, w)
    small = cv2.resize(img, (max(8, round(w * s)), max(8, round(h * s))), interpolation=cv2.INTER_AREA)
    small = small.astype(np.float32)
    sh, sw = small.shape[:2]
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    r, g, b = small[..., 0], small[..., 1], small[..., 2]
    blue = (hue > 170) & (hue < 260) & (sat > 0.06) & (b >= r) & (val > 0.25)
    overcast = (sat < 0.16) & (val > 0.55)
    sunset = (val > 0.5) & (r > g) & (sat > 0.1) & (hue < 50)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    texture = cv2.blur(np.hypot(gx, gy), (7, 7))
    smooth = texture < 0.12
    cand = (blue | overcast | sunset) & smooth
    if subject is not None:
        sub = cv2.resize(subject.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
        cand &= sub < 0.5
    cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, cents = cv2.connectedComponentsWithStats(cand, connectivity=8)
    keep = np.zeros(n, bool)
    top_band = max(2, int(sh * 0.04))
    touches_top = np.unique(labels[:top_band])
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA] / (sh * sw)
        cy = cents[i][1] / sh
        if (i in touches_top and area > 0.003) or (area > 0.02 and cy < 0.45):
            keep[i] = True
    core = keep[labels]
    if core.sum() < 0.005 * sh * sw:
        return np.zeros((h, w), np.float32)
    # Grow the sure sky core into neighbouring pixels of the same colour
    # (sky between leaves and right at the horizon, where texture is high).
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2Lab)
    ref = lab[core].mean(0)
    spread = lab[core].std(0) + np.array([6.0, 4.0, 4.0])
    dist = np.sqrt((((lab - ref) / spread) ** 2).sum(-1))
    similar = dist < 2.5
    if subject is not None:
        similar &= sub < 0.5
    grown = core.astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    for _ in range(12):
        nxt = cv2.dilate(grown, kernel) & similar.astype(np.uint8)
        nxt |= grown
        if np.array_equal(nxt, grown):
            break
        grown = nxt
    mask = grown.astype(np.float32)
    mask = guided_filter(gray, mask, 2, 1e-4)
    mask = np.clip(cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR), 0, 1)
    if max(h, w) > 600:
        big_gray = cv2.cvtColor(img.astype(np.float32), cv2.COLOR_RGB2GRAY)
        mask = np.clip(guided_filter(big_gray, mask, max(2, int(max(h, w) / 500)), 1e-4), 0, 1)
    return mask.astype(np.float32)


def apply_masked(img: np.ndarray, s, sky: np.ndarray | None, subject: np.ndarray | None,
                 ref_size: int | None = None) -> np.ndarray:
    """Local adjustments for sky and subject (img: sRGB, masks: HxW)."""
    from . import enhance
    from .color import linear_to_srgb, saturation, srgb_to_linear, wb_gains

    out = img
    if sky is not None and (s.sky_exposure or s.sky_saturation or s.sky_temp):
        m = sky[..., None]
        if s.sky_exposure or s.sky_temp:
            lin = srgb_to_linear(out)
            gain = wb_gains(s.sky_temp, 0) * np.float32(2.0 ** s.sky_exposure)
            lin = lin * (1 + m * (gain - 1))
            out = linear_to_srgb(lin)
        if s.sky_saturation:
            out = out + m * (saturation(out, s.sky_saturation) - out)
    if subject is not None and (s.subject_exposure or s.subject_saturation or s.subject_clarity):
        m = subject[..., None]
        if s.subject_exposure:
            lin = srgb_to_linear(out)
            lin = lin * (1 + m * np.float32(2.0 ** s.subject_exposure - 1))
            out = linear_to_srgb(lin)
        if s.subject_clarity:
            out = out + m * (enhance.local_contrast(out, s.subject_clarity, ref_size) - out)
        if s.subject_saturation:
            out = out + m * (saturation(out, s.subject_saturation) - out)
    return np.clip(out, 0, 1).astype(np.float32)


def uses_masks(s) -> bool:
    return bool(s.sky_exposure or s.sky_saturation or s.sky_temp or s.subject_exposure
                or s.subject_saturation or s.subject_clarity)
