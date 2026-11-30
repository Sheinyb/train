"""Complete processing chain.

    RAW (optional pre-denoise on the sensor data) -> (resize)
        -> AI denoise (luminance/colour/detail, optionally mask-weighted) -> sharpen
        -> vignetting, white balance, exposure
        -> rotate 90° -> lens geometry + straighten + crop
        -> AI colour/contrast (3D LUT) -> clarity, vibrance, saturation -> curve -> grain -> file

Denoising runs right after decoding so that its (expensive) result does not
depend on any slider except the denoise sliders – the GUI caches it.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from . import enhance, export_formats, masks
from .color import apply_curve, linear_to_srgb, saturation, srgb_to_linear, wb_gains
from .denoise import AIDenoiser, ClassicDenoiser, add_grain, blend, combine, mask_weight, sharpen
from .geometry import Geometry, vignetting_gain
from .lens import LensCorrection, find_correction
from .metadata import PhotoInfo, read_info
from .models import DENOISE_MODEL, ENHANCE_MODEL, model_path
from .raw_io import build_exif, load_image
from .settings import ExportOptions, Settings

log = logging.getLogger(__name__)
StatusFn = Callable[[str, float], None]  # (message, fraction 0..1)


class Processor:
    """Holds the AI models (loaded lazily, shared by preview and export)."""

    def __init__(self, use_gpu: bool = True):
        self._lock = threading.RLock()
        self._use_gpu = use_gpu
        self._denoiser = None
        self._enhancer = None
        self._enhancer_loaded = False
        self._segmenter = None
        self._segmenter_loaded = False
        self._faces = None
        self._faces_loaded = False
        self._info_cache: dict[tuple, PhotoInfo] = {}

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
                try:
                    self._denoiser = AIDenoiser(p, self._use_gpu) if p else ClassicDenoiser()
                except Exception as e:
                    log.error("KI-Entrauschen nicht verfügbar (%s) – klassisches Verfahren", e)
                    self._denoiser = ClassicDenoiser()
            return self._denoiser

    @property
    def enhancer(self) -> enhance.AIEnhancer | None:
        with self._lock:
            if not self._enhancer_loaded:
                p = model_path(ENHANCE_MODEL)
                try:
                    self._enhancer = enhance.AIEnhancer(p) if p else None
                except Exception as e:
                    log.error("KI-Farbmodell nicht verfügbar: %s", e)
                    self._enhancer = None
                self._enhancer_loaded = True
            return self._enhancer

    @property
    def segmenter(self):
        with self._lock:
            if not self._segmenter_loaded:
                p = model_path(masks.SUBJECT_MODEL)
                try:
                    self._segmenter = masks.SubjectSegmenter(p, self._use_gpu) if p else None
                except Exception as e:
                    log.error("KI-Motiverkennung nicht verfügbar: %s", e)
                    self._segmenter = None
                self._segmenter_loaded = True
            return self._segmenter

    @property
    def face_detector(self):
        with self._lock:
            if not self._faces_loaded:
                from .autoopt import FACE_MODEL, FaceDetector

                p = model_path(FACE_MODEL)
                try:
                    self._faces = FaceDetector(p) if p else None
                except Exception as e:
                    log.error("Gesichtserkennung nicht verfügbar: %s", e)
                    self._faces = None
                self._faces_loaded = True
            return self._faces

    def analyze(self, small: np.ndarray, path=None, masks_small=None):
        """Scene analysis + recommendations for an as-shot preview image."""
        from . import autoopt

        sky, subject = masks_small if masks_small is not None else self.compute_masks(small, ev=self.scene_ev(path))
        faces = []
        fd = self.face_detector
        if fd is not None:
            try:
                faces = fd(small)
            except Exception as e:
                log.warning("Gesichtserkennung fehlgeschlagen: %s", e)
        info = self.info(path) if path is not None else None
        lens = self.lens_for(path) if path is not None else None
        corrected = None
        if lens is not None:  # straight lines only after the distortion correction
            try:
                corrected = make_geometry(small.shape[1], small.shape[0], Settings(), lens).apply(small)
            except Exception as e:
                log.debug("Linienanalyse ohne Objektivkorrektur: %s", e)
        cam = None
        if path is not None:
            from .raw_io import is_raw, load_thumbnail

            if is_raw(path):
                cam = load_thumbnail(path, 800, info.orientation if info else 1)
        def render(s: Settings) -> np.ndarray:
            """The look before the tone curve (for fitting the auto curve)."""
            s = s.copy()
            s.curve = None
            img = resize_max(small, 800)
            f = img.shape[0] / small.shape[0]
            sk = cv2.resize(sky, (img.shape[1], img.shape[0])) if sky is not None and f < 1 else sky
            sb = cv2.resize(subject, (img.shape[1], img.shape[0])) if subject is not None and f < 1 else subject
            ln = lens if s.lens_enabled else None
            out = tone_stage(img, s, ln, (img.shape[1], img.shape[0]))
            lut = self.predict_lut(out) if s.enhance else None
            use = masks.uses_masks(s)
            return look_stage(out, s, lut, None, sk if use else None, sb if use else None)

        lens_corrected = None
        if cam is not None and lens is not None and autoopt.camera_profile(info)["camera_ref"] == "lens_corrected":
            try:   # like the camera JPEG: vignetting and distortion corrected
                g = make_geometry(small.shape[1], small.shape[0], Settings(), lens)
                lens_corrected = g.apply(tone_stage(small, Settings(), lens, (small.shape[1], small.shape[0])))
            except Exception as e:
                log.debug("Objektivkorrigierter Belichtungsbezug nicht möglich: %s", e)
        return autoopt.analyze(small, info, sky, subject, faces, has_lens=lens is not None, corrected=corrected,
                               camera_preview=cam, render=render, lens_corrected=lens_corrected)

    def auto_settings(self, path, base: Settings | None = None, amount: float = 1.0) -> tuple[Settings, object]:
        """One-click optimisation of a file: (new settings, analysis);
        ``amount`` (0..1) scales the corrections."""
        small = resize_max(load_image(path, half_size=True), 1600)
        a = self.analyze(small, path)
        return a.apply(base or Settings(), amount), a

    def denoise_settings(self, path, base: Settings | None = None) -> tuple[Settings, str]:
        """``base`` with KI denoising switched on at the strength the measured noise calls for."""
        from . import autoopt

        small = resize_max(load_image(path, half_size=True), 1600)
        need, strength, why = autoopt.denoise_strength_for(small, self.info(path))
        s = (base or Settings()).copy()
        s.denoise, s.denoise_strength = True, round(strength, 2)
        return s, why

    def scene_ev(self, path) -> float | None:
        """Scene brightness from the EXIF data (helps the sky detection)."""
        if path is None:
            return None
        try:
            return masks.scene_ev(self.info(path))
        except Exception:
            return None

    def compute_masks(self, img: np.ndarray, max_size: int = 1600, ev: float | None = None):
        """(sky, subject) masks with the size of ``img`` (subject may be None);
        ``ev``: scene brightness (``scene_ev``), rejects indoor "skies"."""
        small = resize_max(img, max_size)
        subject = None
        seg = self.segmenter
        if seg is not None:
            try:
                subject = seg(small)
            except Exception as e:
                log.warning("Motiverkennung fehlgeschlagen: %s", e)
        subject = masks.clean_subject(subject) if subject is not None else None
        sky = masks.sky_mask(small, subject, ev)
        if small.shape[:2] != img.shape[:2]:
            size = (img.shape[1], img.shape[0])
            sky = cv2.resize(sky, size, interpolation=cv2.INTER_LINEAR)
            subject = cv2.resize(subject, size, interpolation=cv2.INTER_LINEAR) if subject is not None else None
        return sky, subject

    def model_status(self) -> str:
        d = "KI (SCUNet)" if model_path(DENOISE_MODEL) else "klassisch – KI-Modell fehlt"
        e = "KI (Adaptive 3D-LUT)" if model_path(ENHANCE_MODEL) else "nur manuell – KI-Modell fehlt"
        return f"Entrauschen: {d}  ·  Farbe/Kontrast: {e}"

    def info(self, path: str | Path) -> PhotoInfo:
        p = Path(path)
        try:
            key = (str(p), p.stat().st_mtime_ns)
        except OSError:
            key = (str(p), 0)
        with self._lock:
            if key not in self._info_cache:
                if len(self._info_cache) > 2000:
                    self._info_cache.clear()
                self._info_cache[key] = read_info(p)
            return self._info_cache[key]

    def lens_for(self, path: str | Path) -> LensCorrection | None:
        return find_correction(self.info(path))

    def denoise(self, img, progress=None, cancel=None):
        return self.denoiser(img, progress=progress, cancel=cancel)

    def predict_lut(self, img: np.ndarray):
        e = self.enhancer
        if e is None:
            return None
        try:
            return e.predict_lut(img)
        except Exception as ex:
            log.warning("KI-Farbanalyse fehlgeschlagen: %s", ex)
            return None

    # ------------------------------------------------------------------
    def is_classic(self) -> bool:
        return isinstance(self.denoiser, ClassicDenoiser)

    def raw_denoise_for(self, s: Settings) -> float:
        """Strength of the RAW pre-denoise: the slider, or automatically a
        light pass when only the classic (non-AI) denoiser is available."""
        if s.raw_denoise > 0.001:
            return s.raw_denoise
        if s.denoise and s.denoise_strength > 0 and self.is_classic():
            return 0.3 * s.denoise_strength
        return 0.0

    def process_image(self, img: np.ndarray, s: Settings, lens: LensCorrection | None = None,
                      status: StatusFn | None = None, cancel: threading.Event | None = None,
                      max_size: int = 0, ev: float | None = None) -> np.ndarray:
        status = status or (lambda m, f: None)
        full_long = max(img.shape[:2])
        img = resize_for_output(img, s, max_size)
        scale = max(img.shape[:2]) / max(full_long, 1)   # output pixels per sensor pixel
        sky = subject = None
        masked_dn = s.denoise and s.denoise_masked > 0.001
        if masks.uses_masks(s) or masked_dn:
            status("KI-Masken (Himmel/Motiv) …", 0.0)
            sky, subject = self.compute_masks(img, ev=ev)
        if s.denoise and (s.denoise_strength > 0 or s.denoise_color > 0):
            status("KI-Entrauschen …", 0.0)
            den = self.denoise(img, progress=lambda f: status("KI-Entrauschen …", f), cancel=cancel)
            img = denoise_finish(img, den, s, sky, subject, scale)
            del den
        img = sharpen(img, s.sharpen, scale)
        status("Objektiv, Farbe und Kontrast …", 0.0)
        lens = lens if s.lens_enabled else None
        img = tone_stage(img, s, lens, (img.shape[1], img.shape[0]))
        if not masks.uses_masks(s):
            sky = subject = None
        img = rotate90(img, s.rotate90)
        geo = make_geometry(img.shape[1], img.shape[0], s, lens)
        out = geo.apply(img)
        del img
        if sky is not None:
            sky = geo.apply(rotate90(sky, s.rotate90))
        if subject is not None:
            subject = geo.apply(rotate90(subject, s.rotate90))
        lut = self.predict_lut(out) if s.enhance else None
        out = look_stage(out, s, lut, None, sky, subject)
        out = add_grain(out, s.grain, scale)
        status("Fertig", 1.0)
        return out

    def export_file(self, src: str | Path, s: Settings, opts: ExportOptions, index: int = 1,
                    status: StatusFn | None = None, cancel: threading.Event | None = None,
                    rating: int = 0) -> list[Path]:
        src = Path(src)
        status = status or (lambda m, f: None)
        status("RAW wird entwickelt …", 0.0)
        info = self.info(src)
        img = load_image(src, raw_denoise=self.raw_denoise_for(s))
        lens = find_correction(info) if s.lens_enabled else None
        out = self.process_image(img, s, lens, status, cancel, opts.max_size, ev=masks.scene_ev(info))
        del img
        if cancel is not None and cancel.is_set():
            from .denoise import Cancelled

            raise Cancelled()
        if opts.watermark_text.strip():
            out = export_formats.watermark(out, opts.watermark_text, opts.watermark_pos, opts.watermark_size,
                                           opts.watermark_opacity)
        out_dir = Path(opts.out_dir) if opts.out_dir.strip() else src.parent / (opts.subfolder or "KI_Export")
        stem = output_name(opts.name_template, src, info, index, rating)
        exif = build_exif(info)
        written = []
        for key in opts.formats:
            fmt = export_formats.FORMATS[key]
            status(f"Speichern als {fmt.label} …", 1.0)
            name = f"{stem}.{fmt.ext}"
            if sum(export_formats.FORMATS[k].ext == fmt.ext for k in opts.formats) > 1:
                name = f"{stem}_{key.lower()}.{fmt.ext}"  # e.g. PNG 8 + PNG 16
            written.append(export_formats.write(key, out, unique_path(out_dir / name), opts.quality, exif))
        if opts.web_copy:
            web = resize_max(out, opts.web_size)
            written.append(export_formats.write("JPG", web, unique_path(out_dir / "Web" / f"{stem}.jpg"), 85, exif))
        if opts.xmp_sidecar:
            from .xmp import write_xmp

            try:
                write_xmp(src, s, rating)
            except OSError as e:   # e.g. write-protected card: the export itself succeeded
                log.warning("XMP für %s nicht geschrieben: %s", src.name, e)
        return written


# ----------------------------------------------------------------------
# Stages (pure functions, shared by preview and export)
# ----------------------------------------------------------------------
def tone_stage(img: np.ndarray, s: Settings, lens: LensCorrection | None, full_size, origin=(0, 0)) -> np.ndarray:
    """Vignetting, white balance and exposure in linear light."""
    gain = wb_gains(s.wb_temp, s.wb_tint) * np.float32(2.0 ** s.exposure)
    vg = vignetting_gain(lens, s.lens_vignetting, full_size[0], full_size[1], origin,
                         img.shape[:2]) if lens is not None else None
    if vg is None and np.allclose(gain, 1.0, atol=1e-4):
        return img
    lin = srgb_to_linear(img)
    lin *= gain
    if vg is not None:
        lin *= vg
    # soft shoulder instead of hard clipping of bright areas
    hi = lin > 0.8
    if hi.any():
        lin[hi] = 0.8 + 0.2 * np.tanh((lin[hi] - 0.8) / 0.2)
    return linear_to_srgb(lin)


def denoise_finish(img: np.ndarray, den: np.ndarray, s: Settings, sky=None, subject=None,
                   scale: float = 1.0) -> np.ndarray:
    """Original + denoised image -> result of the denoise sliders."""
    w = None
    if s.denoise_masked > 0.001 and (sky is not None or subject is not None):
        w = mask_weight(sky, subject, s.denoise_masked, s.denoise_strength)
    return combine(img, den, s.denoise_strength, s.denoise_color, s.denoise_detail, w, scale)


def rotate90(img: np.ndarray, k: int) -> np.ndarray:
    k %= 4
    return img if k == 0 else np.ascontiguousarray(np.rot90(img, -k))


def make_geometry(w: int, h: int, s: Settings, lens: LensCorrection | None) -> Geometry:
    return Geometry(w, h, lens if s.lens_enabled else None, distortion=s.lens_distortion,
                    ca=s.lens_ca, angle=s.angle, crop=s.crop, autoscale=s.lens_autoscale)


def look_stage(img: np.ndarray, s: Settings, lut, ref_size: int | None = None,
               sky: np.ndarray | None = None, subject: np.ndarray | None = None) -> np.ndarray:
    out = img
    if s.enhance and lut is not None and s.enhance_strength > 0:
        out = blend(out, enhance.apply_lut(out, lut), s.enhance_strength)
    out = enhance.local_contrast(out, s.local_contrast, ref_size)
    out = enhance.vibrance(out, s.vibrance)
    out = saturation(out, s.saturation)
    if sky is not None or subject is not None:
        out = masks.apply_masked(out, s, sky, subject, ref_size)
    if s.curve:
        out = apply_curve(out, s.curve)
    return out


def resize_max(img: np.ndarray, max_size: int) -> np.ndarray:
    if not max_size or max(img.shape[:2]) <= max_size:
        return img
    scale = max_size / max(img.shape[:2])
    return cv2.resize(img, (max(1, round(img.shape[1] * scale)), max(1, round(img.shape[0] * scale))),
                      interpolation=cv2.INTER_AREA)


def resize_for_output(img: np.ndarray, s: Settings, max_size: int) -> np.ndarray:
    """Downscale *before* processing so that the final (cropped) photo has
    ``max_size`` on its long side – much faster than processing everything."""
    if not max_size:
        return img
    h, w = img.shape[:2]
    if s.rotate90 % 2:
        w, h = h, w
    cw, ch = (s.crop[2], s.crop[3]) if s.crop else (1.0, 1.0)
    long_side = max(cw * w, ch * h)
    if long_side <= max_size:
        return img
    f = max_size / long_side
    return cv2.resize(img, (max(1, round(img.shape[1] * f)), max(1, round(img.shape[0] * f))),
                      interpolation=cv2.INTER_AREA)


_BAD_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def output_name(template: str, src: Path, info: PhotoInfo | None, index: int, rating: int = 0) -> str:
    d = info.date if info and info.date else None
    if d is None:
        try:
            from datetime import datetime

            d = datetime.fromtimestamp(src.stat().st_mtime)
        except OSError:
            d = None
    values = {
        "name": src.stem,
        "date": d.strftime("%Y-%m-%d") if d else "",
        "time": d.strftime("%H%M%S") if d else "",
        "camera": (info.model if info else "") or "",
        "lens": (info.lens if info else "") or "",
        "iso": str(info.iso) if info and info.iso else "",
        "n": f"{index:03d}",
        "rating": str(max(rating, 0)),
    }
    try:
        name = (template or "{name}").format_map(_Default(values))
    except (ValueError, IndexError):
        name = f"{src.stem}_ki"
    name = _BAD_CHARS.sub("_", name).strip(" .")
    return name[:180] or src.stem


class _Default(dict):
    def __missing__(self, key):
        return "{" + key + "}"


def unique_path(p: Path) -> Path:
    if not p.exists():
        return p
    for i in range(2, 10000):
        cand = p.with_name(f"{p.stem}_{i}{p.suffix}")
        if not cand.exists():
            return cand
    return p.with_name(f"{p.stem}_{int(time.time())}{p.suffix}")
