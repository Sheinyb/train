"""AI denoising with SCUNet (ONNX), processed in overlapping tiles."""
from __future__ import annotations

import logging
import threading
from typing import Callable

import cv2
import numpy as np

from .models import create_session, describe_device

log = logging.getLogger(__name__)

ProgressFn = Callable[[float], None]


class Cancelled(Exception):
    pass


class AIDenoiser:
    """Blind real-noise denoiser (SCUNet, trained on real camera noise).

    The model has a fixed input size; the image is cut into tiles with an
    overlap, and only the centre of every tile is kept so no seams appear.
    """

    def __init__(self, model_path, use_gpu: bool = True, overlap: int = 32):
        self.model_path = model_path
        self.session = create_session(model_path, use_gpu)
        self.input_name = self.session.get_inputs()[0].name
        shape = self.session.get_inputs()[0].shape
        self.tile = int(shape[2]) if isinstance(shape[2], int) else 256
        self.overlap = overlap
        self.device = describe_device(self.session)
        # GPU sessions must not run concurrently (preview + export).
        self._lock = threading.Lock()
        if self.device != "CPU":
            self._verify_gpu()

    def _verify_gpu(self):
        """Use the GPU only if it is faster than the CPU *and* gives the same
        result (protects against slow partitioned graphs or driver bugs)."""
        import time

        rng = np.random.default_rng(0)
        tile = np.clip(0.5 + 0.1 * rng.standard_normal((1, 3, self.tile, self.tile)), 0, 1).astype(np.float32)
        try:
            cpu = create_session(self.model_path, use_gpu=False)
            self.session.run(None, {self.input_name: tile})          # warm-up / compile
            t0 = time.perf_counter()
            gpu_out = self.session.run(None, {self.input_name: tile})[0]
            t_gpu = time.perf_counter() - t0
            t0 = time.perf_counter()
            cpu_out = cpu.run(None, {self.input_name: tile})[0]
            t_cpu = time.perf_counter() - t0
            diff = float(np.abs(gpu_out - cpu_out).max())
        except Exception as e:
            log.warning("GPU-Selbsttest fehlgeschlagen (%s) – CPU wird verwendet", e)
            self.session = create_session(self.model_path, use_gpu=False)
            self.device = "CPU (GPU-Test fehlgeschlagen)"
            return
        log.info("GPU-Selbsttest: GPU %.2f s, CPU %.2f s, Abweichung %.4f", t_gpu, t_cpu, diff)
        if diff > 0.02:
            self.session, self.device = cpu, "CPU (GPU-Ergebnis abweichend)"
        elif t_gpu > t_cpu * 0.9:
            self.session, self.device = cpu, "CPU (schneller als GPU)"

    def _run(self, tile: np.ndarray) -> np.ndarray:
        with self._lock:
            try:
                return self.session.run(None, {self.input_name: tile})[0][0]
            except Exception as e:
                if self.device.startswith("CPU"):
                    raise
                # GPU driver problems / out of GPU memory: continue on the CPU.
                log.warning("GPU-Berechnung fehlgeschlagen (%s) – weiter mit CPU", e)
                self.session = create_session(self.model_path, use_gpu=False)
                self.device = "CPU (GPU-Fehler)"
                return self.session.run(None, {self.input_name: tile})[0][0]

    def __call__(self, img: np.ndarray, progress: ProgressFn | None = None,
                 cancel: threading.Event | None = None) -> np.ndarray:
        img = np.ascontiguousarray(img, dtype=np.float32)
        h, w = img.shape[:2]
        t, o = self.tile, self.overlap
        step = t - 2 * o
        # Pad by the overlap (reflect) and up to whole tiles.
        ny = max(1, -(-h // step))
        nx = max(1, -(-w // step))
        pad_b = ny * step - h + o
        pad_r = nx * step - w + o
        mode = cv2.BORDER_REFLECT_101 if min(h, w) > 1 else cv2.BORDER_REPLICATE
        padded = cv2.copyMakeBorder(img, o, pad_b, o, pad_r, mode)
        x = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32)
        out = np.empty((3, ny * step, nx * step), dtype=np.float32)
        total = ny * nx
        done = 0
        for iy in range(ny):
            for ix in range(nx):
                if cancel is not None and cancel.is_set():
                    raise Cancelled()
                y0, x0 = iy * step, ix * step
                tile = np.ascontiguousarray(x[:, :, y0:y0 + t, x0:x0 + t])
                res = self._run(tile)
                out[:, y0:y0 + step, x0:x0 + step] = res[:, o:o + step, o:o + step]
                done += 1
                if progress:
                    progress(done / total)
        return np.clip(out[:, :h, :w].transpose(1, 2, 0), 0.0, 1.0)


class ClassicDenoiser:
    """Fallback without AI model: non-local means, stronger on colour noise."""

    device = "CPU (klassisch)"

    def __call__(self, img: np.ndarray, progress: ProgressFn | None = None,
                 cancel: threading.Event | None = None) -> np.ndarray:
        u8 = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
        sigma = estimate_noise(img) * 255
        h_luma = float(np.clip(sigma * 1.2, 2, 15))
        res = cv2.fastNlMeansDenoisingColored(u8, None, h_luma, h_luma * 2, 7, 21)
        if progress:
            progress(1.0)
        # Keep the 16-bit gradients: only apply the difference.
        return np.clip(img + (res.astype(np.float32) - u8.astype(np.float32)) / 255.0, 0, 1)


def estimate_noise(img: np.ndarray) -> float:
    """Rough noise sigma (0..1 scale) from the luminance Laplacian (Immerkær)."""
    gray = cv2.cvtColor(img.astype(np.float32), cv2.COLOR_RGB2GRAY)
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    conv = cv2.filter2D(gray, -1, k)
    h, w = gray.shape
    return float(np.sqrt(np.pi / 2) * np.abs(conv[1:-1, 1:-1]).sum() / (6 * (w - 2) * (h - 2)))


def estimate_noise_robust(img: np.ndarray, block: int = 24) -> float:
    """Noise sigma from the *flattest* image blocks (texture like grass or
    leaves would otherwise be mistaken for noise)."""
    gray = cv2.cvtColor(img.astype(np.float32), cv2.COLOR_RGB2GRAY)
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    conv = np.abs(cv2.filter2D(gray, -1, k))[1:-1, 1:-1]
    g = gray[1:-1, 1:-1]
    h, w = conv.shape
    hb, wb = h // block, w // block
    if hb < 2 or wb < 2:
        return estimate_noise(img)
    c = conv[:hb * block, :wb * block].reshape(hb, block, wb, block).mean(axis=(1, 3))
    m = g[:hb * block, :wb * block].reshape(hb, block, wb, block).mean(axis=(1, 3))
    valid = (m > 0.05) & (m < 0.9)            # avoid clipped black/white blocks
    vals = c[valid] if valid.sum() >= 8 else c.ravel()
    return float(np.sqrt(np.pi / 2) / 6 * np.percentile(vals, 10))


def blend(original: np.ndarray, processed: np.ndarray, strength: float) -> np.ndarray:
    if strength >= 0.999:
        return processed
    if strength <= 0.001:
        return original
    return original + (processed - original) * np.float32(strength)


# ----------------------------------------------------------------------
# Finishing of a denoised image: separate luminance/colour strength,
# detail recovery, sharpening and grain (shared by preview and export)
# ----------------------------------------------------------------------
_Y = np.float32([0.299, 0.587, 0.114])


def luma(img: np.ndarray) -> np.ndarray:
    return img @ _Y


def _smoothstep(x, lo, hi):
    t = np.clip((x - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def texture_mask(y: np.ndarray, sigma_noise: float, scale: float = 1.0) -> np.ndarray:
    """0 in flat areas, 1 on edges/texture (gradient well above the noise)."""
    r = max(0.6, 1.2 * scale)
    ys = cv2.GaussianBlur(y, (0, 0), r)
    gx = cv2.Sobel(ys, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(ys, cv2.CV_32F, 0, 1, ksize=3)
    g = cv2.GaussianBlur(np.sqrt(gx * gx + gy * gy), (0, 0), 2.0 * max(scale, 0.5))
    n = max(sigma_noise, 0.002)
    return _smoothstep(g, 2.0 * n, 6.0 * n)


def detail_weight(sigma: float) -> float:
    """How much of the "Details" setting is used at a given noise level.

    Compared with Lightroom's AI Denoise on seven α6700 photos (ISO 100–6400,
    textured crops, high-pass PSNR): with little noise (σ ≤ 0.003) bringing
    texture back moves the result closer to Lightroom, with strong noise
    (σ ≈ 0.01–0.016, ISO 3200+) it only brings noise back. So the effect
    fades out between those levels."""
    return float(np.clip(1.0 - (sigma - 0.003) / 0.010, 0.15, 1.0))


def combine(original: np.ndarray, denoised: np.ndarray, luma_strength: float = 1.0,
            color_strength: float = 1.0, detail: float = 0.0, weight: np.ndarray | None = None,
            scale: float = 1.0) -> np.ndarray:
    """Blend original and denoised image separately for brightness and colour.

    * ``luma_strength``: how much luminance noise is removed (0..1)
    * ``color_strength``: how much colour noise is removed (0..1)
    * ``detail``: brings fine texture back where the image has structure
      (edges, hair, foliage) – flat areas such as sky stay clean
    * ``weight``: optional per-pixel factor map (H x W) for the luminance
      strength, e.g. stronger in the sky than on the subject (may exceed 1
      only up to the point where the strength reaches 1)
    """
    if luma_strength <= 0.001 and color_strength <= 0.001:
        return original
    yo, yd = luma(original), luma(denoised)
    co, cd = original - yo[..., None], denoised - yd[..., None]
    wl = np.float32(luma_strength)
    if weight is not None:
        wl = np.clip(weight.astype(np.float32) * wl, 0.0, 1.0)
    y = yo + (yd - yo) * wl
    if detail > 0.001:
        sig = estimate_noise_robust(original)
        t = texture_mask(yd, sig, scale)
        y = y + (yo - y) * (np.float32(min(detail, 1.0) * 0.7 * detail_weight(sig)) * t)
    c = co + (cd - co) * np.float32(color_strength)
    return np.clip(y[..., None] + c, 0.0, 1.0).astype(np.float32)


def mask_weight(sky: np.ndarray | None, subject: np.ndarray | None, amount: float,
                strength: float) -> np.ndarray | None:
    """Per-pixel luminance strength factor for mask-based denoising.

    Sky and background are pushed towards full strength, the subject is
    denoised more gently (keeps skin, hair and fabric texture)."""
    if amount <= 0.001 or (sky is None and subject is None):
        return None
    shape = (sky if sky is not None else subject).shape
    subj = subject if subject is not None else np.zeros(shape, np.float32)
    bg = 1.0 - subj
    s = max(strength, 1e-3)
    boost = 1.0 + amount * (1.0 / s - 1.0) * 0.6            # background: towards 100 %
    if sky is not None:
        boost = boost + amount * (1.0 / s - 1.0) * 0.4 * sky  # sky: all the way
    soft = 1.0 - 0.5 * amount                                 # subject: up to half as strong
    return (bg * boost + subj * soft).astype(np.float32)


def sharpen(img: np.ndarray, amount: float, scale: float = 1.0) -> np.ndarray:
    """Edge-aware unsharp mask on the luminance (does not sharpen noise in
    flat areas). ``scale`` = output pixels per full-resolution pixel."""
    if amount <= 0.001:
        return img
    y = luma(img)
    r = 1.0 * scale
    if r < 0.35:              # below preview resolution: barely visible
        r = 0.35
    blur = cv2.GaussianBlur(y, (0, 0), r)
    sig = estimate_noise_robust(img)
    t = texture_mask(y, sig, scale)
    d = (y - blur) * np.float32(amount * 1.6) * t
    return np.clip(img + d[..., None], 0.0, 1.0).astype(np.float32)


def add_grain(img: np.ndarray, amount: float, scale: float = 1.0, seed: int = 7) -> np.ndarray:
    """Fine film-like luminance grain, strongest in the mid-tones.

    The grain is defined at full resolution; a downscaled preview shows it
    as finely as it would appear when the export is viewed at that size."""
    if amount <= 0.001:
        return img
    h, w = img.shape[:2]
    rng = np.random.default_rng(seed)
    n = rng.standard_normal((h, w), dtype=np.float32)
    size = 0.8 * max(scale, 1e-3)
    if size >= 0.5:
        n = cv2.GaussianBlur(n, (0, 0), size)
        n /= max(float(n.std()), 1e-6)
    amp = 0.03 * amount * min(1.0, max(scale, 0.0) ** 0.5 if scale < 1 else 1.0)
    y = luma(img)
    shape = 0.35 + 2.6 * y * (1.0 - y)                         # mid-tones
    return np.clip(img + (n * shape * np.float32(amp))[..., None], 0.0, 1.0).astype(np.float32)


def preview_approx(img: np.ndarray) -> np.ndarray:
    """Fast stand-in for the AI denoiser on the small whole-image preview
    (well under a second); the 100 % view and the export use the real model."""
    u8 = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
    sigma = estimate_noise_robust(img) * 255
    h = float(np.clip(sigma * 1.1, 1.5, 14))
    res = cv2.fastNlMeansDenoisingColored(u8, None, h, h * 2, 5, 11)
    return np.clip(img + (res.astype(np.float32) - u8.astype(np.float32)) / 255.0, 0, 1)
