"""AI colour/contrast enhancement and fine tuning.

The AI part is an *image-adaptive 3D LUT* network (Zeng et al., trained on
MIT-Adobe FiveK with the edits of a professional retoucher): a small CNN
looks at a 256x256 thumbnail of the photo and blends three learned colour
look-up tables into one LUT made for exactly this photo. That LUT is then
applied to the full-resolution image, so the result is fast and free of
artefacts, regardless of the image size.
"""
from __future__ import annotations

import cv2
import numpy as np

from .models import create_session

LUT_SIZE = 33


class AIEnhancer:
    def __init__(self, model_path, use_gpu: bool = True):
        # Tiny model: CPU is fast enough and avoids GPU start-up cost.
        self.session = create_session(model_path, use_gpu=False)
        self.input_name = self.session.get_inputs()[0].name

    def predict_lut(self, img: np.ndarray) -> np.ndarray:
        """Return a 3x33x33x33 LUT ([channel, b, g, r]) for this photo."""
        thumb = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
        x = np.ascontiguousarray(thumb.transpose(2, 0, 1)[None], dtype=np.float32)
        return self.session.run(None, {self.input_name: x})[0]


def apply_lut(img: np.ndarray, lut: np.ndarray, chunk: int = 1 << 20) -> np.ndarray:
    """Trilinear interpolation of a [c, b, g, r] 3D LUT, in chunks to save RAM."""
    n = lut.shape[-1]
    table = np.ascontiguousarray(lut.transpose(1, 2, 3, 0).reshape(-1, 3), dtype=np.float32)  # (b,g,r) -> rgb
    flat = img.reshape(-1, 3)
    out = np.empty_like(flat, dtype=np.float32)
    s1, s2 = n, n * n
    for start in range(0, flat.shape[0], chunk):
        px = np.clip(flat[start:start + chunk], 0.0, 1.0) * np.float32(n - 1)
        i0 = np.minimum(px.astype(np.int32), n - 2)
        f = px - i0
        r, g, b = i0[:, 0], i0[:, 1], i0[:, 2]
        fr, fg, fb = f[:, 0:1], f[:, 1:2], f[:, 2:3]
        base = r + g * s1 + b * s2
        c000 = table[base]
        c100 = table[base + 1]
        c010 = table[base + s1]
        c110 = table[base + s1 + 1]
        c001 = table[base + s2]
        c101 = table[base + s2 + 1]
        c011 = table[base + s2 + s1]
        c111 = table[base + s2 + s1 + 1]
        c00 = c000 + (c100 - c000) * fr
        c10 = c010 + (c110 - c010) * fr
        c01 = c001 + (c101 - c001) * fr
        c11 = c011 + (c111 - c011) * fr
        c0 = c00 + (c10 - c00) * fg
        c1 = c01 + (c11 - c01) * fg
        out[start:start + chunk] = c0 + (c1 - c0) * fb
    return np.clip(out.reshape(img.shape), 0.0, 1.0)


# --------------------------------------------------------------------------
# Manual fine tuning (applied after the AI step)
# --------------------------------------------------------------------------

def adjust_exposure(img: np.ndarray, ev: float) -> np.ndarray:
    if abs(ev) < 1e-3:
        return img
    # Work in linear light so that the change looks like a real exposure.
    lin = srgb_to_linear(img) * np.float32(2.0 ** ev)
    # Soft shoulder instead of hard clipping of bright areas.
    lin = np.where(lin > 0.8, 0.8 + 0.2 * np.tanh((lin - 0.8) / 0.2), lin)
    return linear_to_srgb(lin)


def local_contrast(img: np.ndarray, amount: float, ref_size: int | None = None) -> np.ndarray:
    """Clarity: boosts mid-size detail of the lightness (Lab L channel).

    The blur radius is proportional to the photo size (``ref_size`` = longest
    side of the whole photo), so preview, 100 % crop and export look alike.
    Large detail differences are compressed (tanh) to avoid halos.
    """
    if amount <= 1e-3:
        return img
    lab = cv2.cvtColor(img.astype(np.float32), cv2.COLOR_RGB2Lab)
    L = lab[..., 0]
    sigma = 0.012 * (ref_size or max(L.shape))
    # Blur on a reduced copy for speed (large radius anyway).
    f = max(1, int(sigma // 6))
    small = cv2.resize(L, (max(1, L.shape[1] // f), max(1, L.shape[0] // f)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / f, borderType=cv2.BORDER_REFLECT)
    blur = cv2.resize(small, (L.shape[1], L.shape[0]), interpolation=cv2.INTER_LINEAR)
    detail = L - blur
    lab[..., 0] = np.clip(L + np.float32(amount * 2.0 * 8.0) * np.tanh(detail / 8.0), 0, 100)
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2RGB), 0.0, 1.0)


def vibrance(img: np.ndarray, amount: float) -> np.ndarray:
    """Boost weak colours more than strong ones; protects skin tones."""
    if abs(amount) < 1e-3:
        return img
    hsv = cv2.cvtColor(img.astype(np.float32), cv2.COLOR_RGB2HSV)
    h, s = hsv[..., 0], hsv[..., 1]
    # Skin tones live roughly at hue 0..50 degrees -> protect them a bit.
    skin = np.exp(-((h - 25.0) / 20.0) ** 2).astype(np.float32)
    gain = np.float32(amount) * (1.0 - s) * (1.0 - 0.5 * skin)
    hsv[..., 1] = np.clip(s * (1.0 + gain), 0.0, 1.0)
    return np.clip(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB), 0.0, 1.0)


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055).astype(np.float32)
