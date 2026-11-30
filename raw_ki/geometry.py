"""Lens distortion/CA correction, straightening and cropping in one resampling.

Coordinate chain for an output pixel (inverse mapping, as needed by remap):

    output (crop window)  ->  rotated canvas  ->  lens-corrected canvas
                          ->  distorted source position (per colour channel)

All parameters are relative (normalised radius, normalised crop rectangle),
so a small preview, a 100 % crop and the full image are processed alike.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .lens import LensCorrection

STRIP = 256          # rows per remap strip (bounded memory for 26+ MP)
ASPECTS = {"Frei": None, "Original": "orig", "3:2": 3 / 2, "2:3": 2 / 3, "4:3": 4 / 3, "3:4": 3 / 4,
           "16:9": 16 / 9, "9:16": 9 / 16, "1:1": 1.0, "4:5": 4 / 5, "5:4": 5 / 4}


class Geometry:
    def __init__(self, width: int, height: int, lens: LensCorrection | None = None,
                 distortion: float = 1.0, ca: bool = True, angle: float = 0.0,
                 crop: tuple | None = None, autoscale: bool = True):
        self.w, self.h = int(width), int(height)
        self.cx, self.cy = (self.w - 1) / 2.0, (self.h - 1) / 2.0
        self.lens = lens
        if lens is not None:
            lens.setup(self.w, self.h)
        self.distortion = distortion
        self.ca = ca and lens is not None and lens.has_ca
        self.angle = float(angle)
        th = math.radians(self.angle)
        self.cos, self.sin = math.cos(th), math.sin(th)
        self._table = self._radius_table() if lens is not None and (lens.has_geometry or self.ca) else None
        self.autoscale = autoscale
        self.zoom = self._find_zoom() if autoscale else 1.0
        # crop rectangle in rotated-canvas pixels
        x, y, cw, ch = crop if crop else (0.0, 0.0, 1.0, 1.0)
        self.ox, self.oy = x * self.w, y * self.h
        self.out_w = max(1, int(round(cw * self.w)))
        self.out_h = max(1, int(round(ch * self.h)))

    @property
    def is_identity(self) -> bool:
        return (self._table is None and abs(self.angle) < 1e-6 and abs(self.zoom - 1) < 1e-9
                and self.out_w == self.w and self.out_h == self.h and self.ox == 0 and self.oy == 0)

    # -- lens radius lookup -------------------------------------------------
    def _radius_table(self):
        rmax = 1.6 * math.hypot(self.w, self.h) / 2
        r = np.linspace(0.0, rmax, 4096)
        fr, fg, fb = self.lens.geometry(r, self.distortion, self.ca)
        return r, [np.asarray(f, np.float64) * np.ones_like(r) for f in (fr, fg, fb)]

    def _lens_factor(self, rad: np.ndarray, ch: int) -> np.ndarray:
        if self._table is None:
            return np.ones_like(rad)
        r, f = self._table
        return np.interp(rad, r, f[ch]).astype(np.float32)

    # -- coordinate mapping ---------------------------------------------------
    def _to_source(self, px: np.ndarray, py: np.ndarray, zoom: float, ch: int):
        """Rotated-canvas pixel coordinates -> source coordinates (channel ch)."""
        dx, dy = px - self.cx, py - self.cy
        # inverse rotation (canvas was rotated by +angle)
        qx = (self.cos * dx + self.sin * dy) * zoom
        qy = (-self.sin * dx + self.cos * dy) * zoom
        if self._table is not None:
            f = self._lens_factor(np.hypot(qx, qy), ch)
            qx, qy = qx * f, qy * f
        return qx + self.cx, qy + self.cy

    def _find_zoom(self) -> float:
        """Largest zoom (<= natural framing) without empty borders."""
        n = 64
        t = np.linspace(0, 1, n)
        bx = np.concatenate([t * (self.w - 1), np.full(n, self.w - 1.0), t * (self.w - 1), np.zeros(n)])
        by = np.concatenate([np.zeros(n), t * (self.h - 1), np.full(n, self.h - 1.0), t * (self.h - 1)])
        chans = (0, 1, 2) if self.ca else (1,)

        def inside(z):
            for c in chans:
                sx, sy = self._to_source(bx, by, z, c)
                if sx.min() < 0 or sy.min() < 0 or sx.max() > self.w - 1 or sy.max() > self.h - 1:
                    return False
            return True

        a, b = 0.2, 1.0
        if inside(b):
            return 1.0
        for _ in range(40):
            m = 0.5 * (a + b)
            a, b = (m, b) if inside(m) else (a, m)
        return a

    def maps(self, x0: int, y0: int, w: int, h: int):
        """Remap tables for an output window; one (mapx, mapy) per channel
        (a single entry when there is no colour-dependent correction)."""
        xs = np.arange(x0, x0 + w, dtype=np.float32) + np.float32(self.ox)
        ys = np.arange(y0, y0 + h, dtype=np.float32) + np.float32(self.oy)
        px, py = np.meshgrid(xs, ys)
        chans = (0, 1, 2) if self.ca else (1,)
        out = []
        for c in chans:
            sx, sy = self._to_source(px, py, self.zoom, c)
            out.append((sx.astype(np.float32), sy.astype(np.float32)))
        return out

    def source_bbox(self, x0: int, y0: int, w: int, h: int, margin: int = 8):
        """Source rectangle needed for an output window (for 100 % previews)."""
        m = self.maps(x0, y0, w, h)
        xs = np.concatenate([a[0].ravel() for a in m])
        ys = np.concatenate([a[1].ravel() for a in m])
        sx0 = int(max(0, math.floor(xs.min()) - margin))
        sy0 = int(max(0, math.floor(ys.min()) - margin))
        sx1 = int(min(self.w, math.ceil(xs.max()) + margin + 1))
        sy1 = int(min(self.h, math.ceil(ys.max()) + margin + 1))
        return sx0, sy0, max(1, sx1 - sx0), max(1, sy1 - sy0)

    def apply(self, img: np.ndarray, window=None, src_origin=(0, 0)) -> np.ndarray:
        """Resample ``img`` (the whole source, or a part of it starting at
        ``src_origin``) for the output window (default: whole output)."""
        x0, y0, w, h = window or (0, 0, self.out_w, self.out_h)
        if self.is_identity and window is None and src_origin == (0, 0):
            return img
        mono = img.ndim == 2
        out = np.empty((h, w) if mono else (h, w, img.shape[2]), np.float32)
        # With autoscale everything maps inside: replicate avoids dark seams
        # from the interpolation kernel at the very edge.
        border = cv2.BORDER_REPLICATE if self.autoscale else cv2.BORDER_CONSTANT
        for sy in range(0, h, STRIP):
            sh = min(STRIP, h - sy)
            m = self.maps(x0, y0 + sy, w, sh)
            if mono:
                m = [m[len(m) // 2]]  # masks: use the green-channel geometry
            if len(m) == 1:
                mx, my = m[0]
                out[sy:sy + sh] = cv2.remap(img, mx - src_origin[0], my - src_origin[1], cv2.INTER_CUBIC,
                                            borderMode=border)
            else:
                for c, (mx, my) in enumerate(m):
                    out[sy:sy + sh, :, c] = cv2.remap(np.ascontiguousarray(img[..., c]), mx - src_origin[0],
                                                      my - src_origin[1], cv2.INTER_CUBIC, borderMode=border)
        return np.clip(out, 0.0, 1.0)


def vignetting_gain(lens: LensCorrection | None, strength: float, full_w: int, full_h: int,
                    origin=(0, 0), shape=None) -> np.ndarray | None:
    """Per-pixel gain (h x w x 1) for vignetting correction, for a region."""
    if lens is None or not lens.has_vignetting or strength <= 0:
        return None
    lens.setup(full_w, full_h)
    h, w = shape if shape else (full_h, full_w)
    cx, cy = (full_w - 1) / 2.0, (full_h - 1) / 2.0
    xs = np.arange(origin[0], origin[0] + w, dtype=np.float32) - np.float32(cx)
    ys = np.arange(origin[1], origin[1] + h, dtype=np.float32) - np.float32(cy)
    rmax = math.hypot(full_w, full_h) / 2 * 1.01
    rt = np.linspace(0, rmax, 2048)
    gt = np.asarray(lens.vignetting(rt, strength), np.float64) * np.ones_like(rt)
    rad = np.sqrt(xs[None, :] ** 2 + ys[:, None] ** 2)
    return np.interp(rad, rt, gt).astype(np.float32)[..., None]


def aspect_crop(aspect: str, w: int, h: int, current=None) -> tuple:
    """Largest centred crop (normalised) with the given aspect ratio,
    keeping the centre of ``current`` if given."""
    ratio = ASPECTS.get(aspect)
    if ratio == "orig":
        ratio = w / h
    if ratio is None:
        return current or (0.0, 0.0, 1.0, 1.0)
    cx, cy = (0.5, 0.5)
    if current:
        cx, cy = current[0] + current[2] / 2, current[1] + current[3] / 2
    cw = 1.0
    ch = cw * w / h / ratio
    if ch > 1.0:
        ch = 1.0
        cw = ch * h / w * ratio
    if current:  # keep roughly the current size
        s = min(1.0, max(current[2] / cw, current[3] / ch))
        cw, ch = cw * s, ch * s
    x = min(max(cx - cw / 2, 0.0), 1.0 - cw)
    y = min(max(cy - ch / 2, 0.0), 1.0 - ch)
    return (x, y, cw, ch)
