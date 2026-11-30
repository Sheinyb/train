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
