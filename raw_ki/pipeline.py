"""Complete processing chain: RAW -> AI denoise -> AI colour/contrast -> JPEG."""
from __future__ import annotations

import threading
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from . import enhance
from .denoise import AIDenoiser, ClassicDenoiser, blend
from .models import DENOISE_MODEL, ENHANCE_MODEL, model_path
from .raw_io import load_image, read_exif, save_jpeg

StatusFn = Callable[[str, float], None]  # (message, fraction 0..1)


@dataclass
class Settings:
    denoise: bool = True
    denoise_strength: float = 1.0      # 0..1, mix with the original
    enhance: bool = True
    enhance_strength: float = 0.8      # 0..1, mix of the AI look
    exposure: float = 0.0              # EV, -2..+2
    local_contrast: float = 0.2       # 0..1
    vibrance: float = 0.15             # -1..1
    jpeg_quality: int = 95
    max_size: int = 0                  # longest side in px, 0 = original
    suffix: str = "_ki"
    use_gpu: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Settings":
        s = cls()
        for f in fields(cls):
            if f.name in d:
                try:
                    setattr(s, f.name, type(getattr(s, f.name))(d[f.name]))
                except (TypeError, ValueError):
                    pass
        return s


class Processor:
    """Holds the AI models (loaded lazily, reused for every photo)."""

    def __init__(self, use_gpu: bool = True):
        self._lock = threading.Lock()
        self._use_gpu = use_gpu
        self._denoiser = None
        self._enhancer = None
        self._enhancer_loaded = False

    def set_use_gpu(self, use_gpu: bool):
        with self._lock:
            if use_gpu != self._use_gpu:
                self._use_gpu = use_gpu
                self._denoiser = None

    @property
    def denoiser(self):
        with self._lock:
            if self._denoiser is None:
                p = model_path(DENOISE_MODEL)
                self._denoiser = AIDenoiser(p, self._use_gpu) if p else ClassicDenoiser()
            return self._denoiser

    @property
    def enhancer(self) -> enhance.AIEnhancer | None:
        with self._lock:
            if not self._enhancer_loaded:
                p = model_path(ENHANCE_MODEL)
                self._enhancer = enhance.AIEnhancer(p) if p else None
                self._enhancer_loaded = True
            return self._enhancer

    def model_status(self) -> str:
        d = "KI (SCUNet)" if model_path(DENOISE_MODEL) else "klassisch – KI-Modell fehlt"
        e = "KI (Adaptive 3D-LUT)" if model_path(ENHANCE_MODEL) else "nur manuell – KI-Modell fehlt"
        return f"Entrauschen: {d} · Farbe/Kontrast: {e}"

    # -- building blocks (used by the GUI preview as well) -----------------

    def denoise(self, img, progress=None, cancel=None):
        return self.denoiser(img, progress=progress, cancel=cancel)

    def predict_lut(self, img_for_analysis: np.ndarray):
        e = self.enhancer
        return e.predict_lut(img_for_analysis) if e else None

    @staticmethod
    def finish(img: np.ndarray, s: Settings, lut: np.ndarray | None, ref_size: int | None = None) -> np.ndarray:
        """All fast steps after denoising. ``ref_size``: longest side of the
        whole photo when ``img`` is only a crop of it."""
        out = enhance.adjust_exposure(img, s.exposure)
        if s.enhance and lut is not None and s.enhance_strength > 0:
            out = blend(out, enhance.apply_lut(out, lut), s.enhance_strength)
        out = enhance.local_contrast(out, s.local_contrast, ref_size)
        out = enhance.vibrance(out, s.vibrance)
        return out

    # -- full image ---------------------------------------------------------

    def process_image(self, img: np.ndarray, s: Settings, status: StatusFn | None = None,
                      cancel: threading.Event | None = None) -> np.ndarray:
        status = status or (lambda m, f: None)
        # Downscale first: less work for the AI and smaller files.
        img = resize_max(img, s.max_size)
        if s.denoise and s.denoise_strength > 0:
            status("KI-Entrauschen …", 0.0)
            den = self.denoise(img, progress=lambda f: status("KI-Entrauschen …", f), cancel=cancel)
            img = blend(img, den, s.denoise_strength)
        status("KI-Farbe und Kontrast …", 0.0)
        lut = None
        if s.enhance:
            lut = self.predict_lut(enhance.adjust_exposure(img, s.exposure))
        out = self.finish(img, s, lut)
        status("Fertig", 1.0)
        return out

    def process_file(self, src: str | Path, out_dir: str | Path, s: Settings,
                     status: StatusFn | None = None, cancel: threading.Event | None = None) -> Path:
        src = Path(src)
        status = status or (lambda m, f: None)
        status("RAW wird entwickelt …", 0.0)
        img = load_image(src)
        out = self.process_image(img, s, status, cancel)
        dest = unique_path(Path(out_dir) / f"{src.stem}{s.suffix}.jpg")
        save_jpeg(out, dest, s.jpeg_quality, read_exif(src))
        return dest


def resize_max(img: np.ndarray, max_size: int) -> np.ndarray:
    if not max_size or max(img.shape[:2]) <= max_size:
        return img
    scale = max_size / max(img.shape[:2])
    return cv2.resize(img, (round(img.shape[1] * scale), round(img.shape[0] * scale)),
                      interpolation=cv2.INTER_AREA)


def unique_path(p: Path) -> Path:
    if not p.exists():
        return p
    i = 2
    while True:
        cand = p.with_name(f"{p.stem}_{i}{p.suffix}")
        if not cand.exists():
            return cand
        i += 1
