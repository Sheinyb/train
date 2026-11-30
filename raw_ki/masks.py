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
        import sys

        # On macOS CoreML splits this network into hundreds of partitions,
        # which is slower than the CPU – one inference per photo is fast there.
        self.session = create_session(model_path, use_gpu and sys.platform != "darwin")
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


def scene_ev(info) -> float | None:
    """Scene brightness (EV at ISO 100) from the exposure data, None if unknown.
    Daylight outdoors is about 10–16, indoors 4–8, night below 4."""
    import math

    try:
        if info is not None and info.fnumber and info.exposure and info.iso:
            return math.log2(info.fnumber ** 2 / info.exposure) - math.log2(info.iso / 100)
    except (TypeError, ValueError, ZeroDivisionError):
        pass
    return None


# Below this scene brightness there is no daylight sky in the photo (indoors,
# night); up to SKY_EV_STRICT only clearly blue regions count (a window).
SKY_EV_MIN = 7.5
SKY_EV_STRICT = 9.5


def sky_mask(img: np.ndarray, subject: np.ndarray | None = None, ev: float | None = None) -> np.ndarray:
    """Sky probability (0..1) for an sRGB image (any size).

    ``ev`` is the scene brightness from the EXIF data (see ``scene_ev``): an
    evenly lit wall indoors looks exactly like an overcast sky, but it is
    hundreds of times darker – so dim scenes get no or only a strict sky.
    """
    h, w = img.shape[:2]
    if ev is not None and ev < SKY_EV_MIN:
        return np.zeros((h, w), np.float32)
    strict = ev is not None and ev < SKY_EV_STRICT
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
    sub = None
    if subject is not None:
        sub = cv2.resize(subject.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
        cand &= sub < 0.5
    cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, cents = cv2.connectedComponentsWithStats(cand, connectivity=8)
    keep = np.zeros(n, bool)
    top_band = max(2, int(sh * 0.04))
    med = float(np.median(gray))
    p60 = float(np.percentile(gray, 60))
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA] / (sh * sw)
        if area < 0.003:
            continue
        comp = labels == i
        cy = cents[i][1] / sh
        top_len = float((labels[:top_band] == i).any(axis=0).mean())   # share of the top edge
        lum = float(gray[comp].mean())
        v = float(np.median(val[comp]))
        blue_share = float(blue[comp].mean())
        # The sky is (almost) always brighter than the rest of the photo and
        # sits at the top. Blue regions are trusted more than grey/red ones
        # (walls, tables, blurred backgrounds look alike).
        if blue_share > 0.6:
            # a dull blue-grey (painted door, wall in the shade) is no sky – a
            # dark blue sky only counts when it fills the top of the photo
            bright_enough = v >= (0.45 if top_len >= 0.3 else 0.5) or top_len > 0.5
            if top_len > 0.05:
                ok = lum > 0.8 * med and bright_enough
            else:   # sky seen between trees/buildings, not touching the top
                ok = area > 0.04 and cy < 0.4 and v >= 0.45 and lum > 1.3 * med
                # large and bright (also fisheye/uncorrected corners where the top edge is black)
                ok = ok or (area > 0.1 and cy < 0.5 and v >= 0.55 and lum > 0.9 * med)
        elif strict:
            ok = False
        else:
            # (capped: in very bright, hazy photos the sky cannot be 1.3x brighter)
            ok = top_len > 0.25 and cy < 0.45 and lum > max(min(1.3 * med, 0.85), p60) and lum > 0.35
            # burnt-out white sky behind branches: small pieces, far brighter than the rest
            ok = ok or (top_len > 0.1 and cy < 0.35 and lum > 2.5 * med and v > 0.9)
        keep[i] = ok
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
    if not strict:
        # Sunset/sunrise: lit clouds (orange, pink, yellow) between the blue
        # parts – bright, warm and above the (dark) landscape.
        core_lum = float(gray[core].mean())
        rows = np.where(core.any(axis=1))[0]
        horizon = int(np.percentile(np.where(core)[0], 95)) if rows.size else 0
        above = np.zeros_like(core)
        above[:max(horizon, int(sh * 0.15)) + 1] = True
        warm_cloud = ((hue < 55) | (hue > 300)) & (sat > 0.15) & (gray > max(0.6 * core_lum, 1.2 * med)) & above
        similar |= warm_cloud
        # clearly lit clouds are sky even where they do not touch the blue part
        lit = (warm_cloud & (sat > 0.25) & (val > 0.5) & (gray > 1.8 * med)).astype(np.uint8)
        lit = cv2.morphologyEx(lit, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        nl, ll, st, _ = cv2.connectedComponentsWithStats(lit, connectivity=8)
        for j in range(1, nl):
            if st[j, cv2.CC_STAT_AREA] > 0.004 * sh * sw:
                core = core | (ll == j)
    if sub is not None:
        similar &= sub < 0.5
    grown = core.astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    for _ in range(12 if strict else 20):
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


def clean_subject(m: np.ndarray, min_conf: float = 0.75) -> np.ndarray | None:
    """Keep only a confident, compact main subject (IS-Net also marks random
    salient things in landscapes). Returns None if there is no clear subject."""
    if m is None:
        return None
    binm = (m > 0.5).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binm, connectivity=8)
    if n <= 1:
        return None
    total = m.shape[0] * m.shape[1]
    keep = np.zeros(n, bool)
    largest = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA] / total
        if area < 0.005:
            continue
        conf = float(m[labels == i].mean())
        x, y, w, h = stats[i, :4]
        fill = stats[i, cv2.CC_STAT_AREA] / max(w * h, 1)     # thin diagonal strips have a low fill
        elongated = max(w, h) / max(min(w, h), 1) > 6          # poles, tree trunks, roads
        if conf >= min_conf and fill > 0.25 and not elongated and (i == largest or area > 0.02):
            keep[i] = True
    if not keep.any() or float(m[keep[labels]].sum()) / total < 0.01:
        return None
    region = cv2.dilate(keep[labels].astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    return np.where(region, m, 0).astype(np.float32)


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
