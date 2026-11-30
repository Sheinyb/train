"""Preview engine: background loading, AI caches and fast re-rendering.

* Whole-image preview: half-size RAW scaled to ``PREVIEW_SIZE``. Denoising
  is shown with a fast approximation (well under a second) – at this size
  the difference to the AI is hardly visible, and the AI would take tens of
  seconds on a CPU.
* 100 % detail view: a window of the full-resolution photo; only the source
  region needed for that window is denoised with the AI (cached with a
  margin). The export denoises the whole photo with the AI.
* Every render runs the same stage functions as the export.
"""
from __future__ import annotations

import logging
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QObject, Signal

from .. import masks as masklib
from ..autostraighten import detect_angle
from ..color import srgb_to_linear
from ..denoise import Cancelled, add_grain, preview_approx, sharpen
from ..lens import LensCorrection
from ..pipeline import Processor, denoise_finish, look_stage, make_geometry, resize_max, rotate90, tone_stage
from ..raw_io import ImageLoadError, load_image
from ..settings import Settings
from .widgets import histogram, to_qimage

log = logging.getLogger(__name__)
PREVIEW_SIZE = 1600
DETAIL_SIZE = 640
DENOISE_MARGIN = 96


class PreviewEngine(QObject):
    status = Signal(str)
    loaded = Signal(object)                 # path
    rendered = Signal(object)               # dict with images and info
    failed = Signal(str)
    analyzed = Signal(object, object)       # path, autoopt.Analysis

    def __init__(self, processor: Processor):
        super().__init__()
        self.proc = processor
        self._io = ThreadPoolExecutor(1, thread_name_prefix="preview-io")
        self._ai = ThreadPoolExecutor(1, thread_name_prefix="preview-ai")
        self._render = ThreadPoolExecutor(1, thread_name_prefix="preview-render")
        # masks + scene analysis must not wait behind the (slow) preview denoise
        self._analysis = ThreadPoolExecutor(1, thread_name_prefix="preview-analysis")
        self._lock = threading.Lock()
        self.gen = 0
        self.path: Path | None = None
        self.lens: LensCorrection | None = None
        self.small = None
        self.small_den = None
        self.full = None
        self._full_loading = False
        self._full_rot = (None, None)           # (k, array)
        self._region = None                     # (k, (x, y, w, h), src, den)
        self._region_job = None
        self._cancel = threading.Event()
        self._render_seq = 0
        self._last_pre = None
        self.settings = Settings()
        self.mode = "whole"                     # whole | detail
        self.detail_center = (0.5, 0.5)
        self.crop_edit = False
        self.mask_overlay = ""                  # "" | "sky" | "subject"
        self.small_masks = None                 # (sky, subject) for self.small
        self.full_long = 0                      # long side of the full-resolution photo
        self._masks_running = False

    # -- photo selection ---------------------------------------------------
    def open(self, path: Path | None, settings: Settings):
        self._cancel.set()
        self._cancel = threading.Event()
        self.gen += 1
        self.path = path
        self.small = self.small_den = self.full = None
        self.small_masks = None
        self._masks_running = False
        self._full_rot = (None, None)
        self._region = None
        self._full_loading = False
        self._last_pre = None
        self.settings = settings.copy()
        self.detail_center = (0.5, 0.5)
        if path is None:
            return
        gen, cancel = self.gen, self._cancel
        self.status.emit(f"Lade {path.name} …")

        raw_dn = self.settings.raw_denoise

        def job():
            try:
                lens = self.proc.lens_for(path)
                half = load_image(path, half_size=True, raw_denoise=raw_dn)
                from ..raw_io import is_raw

                self.full_long = max(half.shape[:2]) * (2 if is_raw(path) else 1)
                small = resize_max(half, PREVIEW_SIZE)
                del half
            except ImageLoadError as e:
                if gen == self.gen:
                    self.failed.emit(str(e))
                return
            except Exception as e:
                log.exception("Vorschau von %s fehlgeschlagen", path)
                if gen == self.gen:
                    self.failed.emit(f"{path.name}: {e}")
                return
            if gen != self.gen:
                return
            with self._lock:
                self.small, self.lens = small, lens
            self.loaded.emit(path)
            self.request()
            self._start_small_denoise(gen, cancel)
            self._ensure_masks()
            if self.mode == "detail":
                self._ensure_full(gen, cancel)
        self._io.submit(job)

    def set_settings(self, s: Settings):
        old = self.settings
        self.settings = s.copy()
        if abs(old.raw_denoise - s.raw_denoise) > 1e-4 and self.path is not None:
            self._reload_sources()
        if s.denoise and not old.denoise and self.small is not None and self.small_den is None:
            self._start_small_denoise(self.gen, self._cancel)
        self._ensure_masks()
        self.request()

    def _reload_sources(self):
        """RAW pre-denoise changed: develop the RAW again (only the newest
        slider value is loaded, older queued requests are skipped)."""
        gen, path, cancel = self.gen, self.path, self._cancel
        value = self.settings.raw_denoise

        def job():
            if gen != self.gen or abs(self.settings.raw_denoise - value) > 1e-4:
                return
            try:
                self.status.emit("RAW wird mit Vorentrauschen neu entwickelt …")
                small = resize_max(load_image(path, half_size=True, raw_denoise=value), PREVIEW_SIZE)
            except Exception as e:
                self.status.emit(f"Neu entwickeln fehlgeschlagen: {e}")
                return
            if gen != self.gen or abs(self.settings.raw_denoise - value) > 1e-4:
                return
            with self._lock:
                self.small, self.small_den = small, None
                self.full, self._full_rot, self._region = None, (None, None), None
            self.status.emit("Vorschau neu entwickelt")
            self.request()
            self._start_small_denoise(gen, cancel)
            if self.mode == "detail":
                self._ensure_full(gen, cancel)
        self._io.submit(job)

    def set_mask_overlay(self, kind: str):
        self.mask_overlay = kind
        self._ensure_masks()
        self.request()

    def _masks_needed(self) -> bool:
        s = self.settings
        return bool(self.mask_overlay) or masklib.uses_masks(s) or (s.denoise and s.denoise_masked > 0.001)

    def _ensure_masks(self):
        if self.small is None or self.small_masks is not None or self._masks_running or not self._masks_needed():
            return
        self._masks_running = True
        gen, small, path = self.gen, self.small, self.path

        def job():
            try:
                self.status.emit("KI-Masken werden berechnet (Himmel / Motiv) …")
                t0 = time.time()
                m = self.proc.compute_masks(small, ev=self.proc.scene_ev(path))
                if gen == self.gen:
                    self.small_masks = m
                    found = []
                    if m[0] is not None and m[0].mean() > 0.01:
                        found.append(f"Himmel {m[0].mean() * 100:.0f} %")
                    if m[1] is not None and m[1].mean() > 0.01:
                        found.append(f"Motiv {m[1].mean() * 100:.0f} %")
                    self.status.emit(f"Masken fertig in {time.time() - t0:.1f} s: " + (", ".join(found) or
                                     "weder Himmel noch klares Motiv erkannt"))
                    self.request()
            except Exception as e:
                log.exception("Masken")
                self.status.emit(f"Masken fehlgeschlagen: {e}")
            finally:
                self._masks_running = False
        self._analysis.submit(job)

    def analyze(self):
        """Scene analysis of the current photo in the background."""
        if self.small is None or self.path is None:
            return False
        gen, small, path = self.gen, self.small, self.path

        def job():
            try:
                self.status.emit("Bild wird analysiert (Szene, Gesichter, Himmel, Motiv) …")
                t0 = time.time()
                if self.small_masks is None:
                    self.small_masks = self.proc.compute_masks(small, ev=self.proc.scene_ev(path))
                a = self.proc.analyze(small, path, self.small_masks)
                if gen == self.gen:
                    self.status.emit(f"Analyse fertig in {time.time() - t0:.1f} s: {a.summary()}")
                    self.analyzed.emit(path, a)
            except Exception as e:
                log.exception("Analyse")
                self.status.emit(f"Analyse fehlgeschlagen: {e}")
        self._analysis.submit(job)
        return True

    def auto_angle(self, s: Settings) -> float | None:
        """Straightening angle for the current photo (lens corrected)."""
        if self.small is None:
            return None
        lens = self.lens if s.lens_enabled else None
        img = rotate90(self.small, s.rotate90)
        geo = make_geometry(img.shape[1], img.shape[0], replace(s, angle=0.0, crop=None), lens)
        return detect_angle(geo.apply(img))

    def set_mode(self, mode: str):
        self.mode = mode
        if mode == "detail" and self.small is not None:
            self._ensure_full(self.gen, self._cancel)
        self.request()

    def set_detail_center(self, x: float, y: float):
        self.detail_center = (min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0))
        self.request()

    # -- background AI ------------------------------------------------------
    def _start_small_denoise(self, gen, cancel):
        if not self.settings.denoise or self.small is None:
            return
        small = self.small

        def job():
            if cancel.is_set() or gen != self.gen:
                return
            try:
                t0 = time.time()
                den = preview_approx(small)
                if gen == self.gen and small is self.small:
                    self.small_den = den
                    self.status.emit(f"Entrauschen in der Gesamtansicht angenähert ({time.time() - t0:.1f} s) – "
                                     "die KI rechnet in der 100 %-Ansicht (Z) und beim Export")
                    self.request()
            except Cancelled:
                pass
            except Exception as e:
                log.exception("Entrauschen der Vorschau")
                self.status.emit(f"Entrauschen fehlgeschlagen: {e}")
        self._ai.submit(job)

    def _ensure_full(self, gen, cancel):
        if self.full is not None or self._full_loading or self.path is None:
            return
        self._full_loading = True
        path = self.path

        def job():
            try:
                self.status.emit("100 %-Ansicht: RAW wird in voller Auflösung entwickelt …")
                full = load_image(path, raw_denoise=self.settings.raw_denoise)
            except Exception as e:
                if gen == self.gen:
                    self.status.emit(f"Volle Auflösung nicht verfügbar: {e}")
                return
            finally:
                self._full_loading = False
            if gen == self.gen and not cancel.is_set():
                self.full = full
                self.request()
        self._io.submit(job)

    def _full_rotated(self, k):
        if self._full_rot[0] != k:
            self._full_rot = (k, rotate90(self.full, k))
        return self._full_rot[1]

    def _start_region_denoise(self, k, box, src, gen, cancel):
        key = (k, box)
        if self._region_job == key:
            return
        self._region_job = key

        def job():
            try:
                if cancel.is_set() or gen != self.gen:
                    return
                dev = self.proc.denoiser.device
                den = self.proc.denoise(src, cancel=cancel, progress=lambda f: self.status.emit(
                    f"KI-Entrauschen des Ausschnitts ({dev}) … {f * 100:.0f} %"))
                if gen == self.gen:
                    self._region = (k, box, src, den)
                    self.status.emit("Ausschnitt entrauscht (100 %)")
                    self.request()
            except Cancelled:
                pass
            except Exception as e:
                log.exception("Entrauschen des Ausschnitts")
                self.status.emit(f"Entrauschen fehlgeschlagen: {e}")
            finally:
                if self._region_job == key:
                    self._region_job = None
        self._ai.submit(job)

    # -- rendering --------------------------------------------------------
    def request(self):
        """Coalescing render request (only the newest one is executed)."""
        self._render_seq += 1
        seq = self._render_seq
        self._render.submit(self._do_render, seq)

    def _do_render(self, seq):
        if seq != self._render_seq or self.small is None:
            return
        gen = self.gen
        s = self.settings
        try:
            res = self._render_detail(s, gen) if self.mode == "detail" else self._render_whole(s)
            if res is not None and gen == self.gen and seq == self._render_seq:
                self.rendered.emit(res)
        except Exception:
            log.error("Render-Fehler:\n%s", traceback.format_exc())
            self.status.emit("Vorschau-Fehler (Details im Protokoll)")

    def _lut_for(self, s: Settings, pre_small: np.ndarray):
        return self.proc.predict_lut(pre_small) if s.enhance else None

    def _full_scale_whole(self) -> float:
        """Whole-preview pixels per sensor pixel (for sharpening and grain)."""
        if self.small is None:
            return 0.25
        full_long = max(self.full.shape[:2]) if self.full is not None else self.full_long
        return min(1.0, max(self.small.shape[:2]) / max(full_long or 1, 1))

    def _whole_pre(self, s: Settings, crop_edit: bool):
        small, den, lens = self.small, self.small_den, self.lens
        lens = lens if s.lens_enabled else None
        scale = self._full_scale_whole()
        img = small
        if s.denoise and den is not None and den.shape == small.shape:
            sky, subject = self.small_masks if self.small_masks is not None else (None, None)
            img = denoise_finish(small, den, s, sky, subject, scale)
        img = sharpen(img, s.sharpen, scale)
        img = tone_stage(img, s, lens, (img.shape[1], img.shape[0]))
        img = rotate90(img, s.rotate90)
        sg = replace(s, crop=None) if crop_edit else s
        geo = make_geometry(img.shape[1], img.shape[0], sg, lens)
        return geo.apply(img), geo, rotate90(small, s.rotate90)

    def _warp_masks(self, s: Settings, geo, window=None, src_origin=(0, 0), region=None):
        """Small-image masks -> geometry of the rendered image."""
        if self.small_masks is None or not self._masks_needed():
            return None, None
        out = []
        for m in self.small_masks:
            if m is None:
                out.append(None)
                continue
            m = rotate90(m, s.rotate90)
            if region is not None:  # (scale, bx, by, bw, bh): full-res region of the small mask
                sc, bx, by, bw, bh = region
                mat = np.float32([[1 / sc, 0, bx / sc], [0, 1 / sc, by / sc]])
                m = cv2.warpAffine(m, mat, (bw, bh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                   borderMode=cv2.BORDER_REPLICATE)
            out.append(np.clip(geo.apply(np.ascontiguousarray(m), window, src_origin), 0, 1))
        return out[0], out[1]

    def _region_masks(self, s: Settings, k: int, box):
        """Small-image masks cut out for a full-resolution source region
        (before lens geometry), for the mask-based denoising."""
        if self.small_masks is None:
            return None, None
        bx, by, bw, bh = box
        W = self._full_rotated(k).shape[1]
        sc = W / max(1, rotate90(self.small, k).shape[1])
        out = []
        for m in self.small_masks:
            if m is None:
                out.append(None)
                continue
            m = rotate90(m, k)
            mat = np.float32([[1 / sc, 0, bx / sc], [0, 1 / sc, by / sc]])
            out.append(np.clip(cv2.warpAffine(np.ascontiguousarray(m), mat, (bw, bh),
                                              flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                              borderMode=cv2.BORDER_REPLICATE), 0, 1))
        return out[0], out[1]

    def _overlay(self, img, sky, subject):
        m = sky if self.mask_overlay == "sky" else subject if self.mask_overlay == "subject" else None
        if m is None:
            return img
        color = np.array([0.2, 0.95, 0.3] if self.mask_overlay == "subject" else [1.0, 0.15, 0.35], np.float32)
        a = m[..., None] * 0.55
        return img * (1 - a) + color * a

    def _render_whole(self, s: Settings):
        pre, geo, raw_rot = self._whole_pre(s, self.crop_edit)
        lut = self._lut_for(s, pre)
        sky, subject = self._warp_masks(s, geo)
        after = add_grain(look_stage(pre, s, lut, None, sky, subject), s.grain, self._full_scale_whole())
        after = self._overlay(after, sky, subject)
        before = geo.apply(raw_rot)
        self._last_pre = pre
        hist, clip = histogram(after)
        # size of the 100 % window relative to the whole preview
        full_long = max(self.full.shape[:2]) if self.full is not None else max(self.small.shape[:2]) * 2
        rel = DETAIL_SIZE / full_long * max(after.shape[:2])
        marker = (*self.detail_center, rel / after.shape[1], rel / after.shape[0])
        return {"mode": "whole", "after": to_qimage(after), "before": to_qimage(before), "hist": hist,
                "clip": clip, "marker": marker, "size": (after.shape[1], after.shape[0]),
                "crop_edit": self.crop_edit, "denoised": s.denoise and self.small_den is not None,
                "approx": s.denoise}

    def _render_detail(self, s: Settings, gen):
        if self.full is None:
            self._ensure_full(gen, self._cancel)
            return {"mode": "detail", "waiting": True}
        lens = self.lens if s.lens_enabled else None
        k = s.rotate90 % 4
        full = self._full_rotated(k)
        H, W = full.shape[:2]
        geo = make_geometry(W, H, s, lens)
        ww, wh = min(DETAIL_SIZE, geo.out_w), min(DETAIL_SIZE, geo.out_h)
        x0 = int(min(max(self.detail_center[0] * geo.out_w - ww / 2, 0), geo.out_w - ww))
        y0 = int(min(max(self.detail_center[1] * geo.out_h - wh / 2, 0), geo.out_h - wh))
        window = (x0, y0, ww, wh)
        bx, by, bw, bh = geo.source_bbox(*window)
        # reuse a cached denoised region if it covers what we need
        region = self._region
        den = None
        if region is not None and region[0] == k:
            rx, ry, rw, rh = region[1]
            if rx <= bx and ry <= by and rx + rw >= bx + bw and ry + rh >= by + bh:
                ox, oy = bx - rx, by - ry
                den = region[3][oy:oy + bh, ox:ox + bw]
        src = full[by:by + bh, bx:bx + bw]
        if s.denoise and den is None:
            m = DENOISE_MARGIN
            ex0, ey0 = max(0, bx - m), max(0, by - m)
            ex1, ey1 = min(W, bx + bw + m), min(H, by + bh + m)
            self._start_region_denoise(k, (ex0, ey0, ex1 - ex0, ey1 - ey0),
                                       np.ascontiguousarray(full[ey0:ey1, ex0:ex1]), gen, self._cancel)
        img = src
        if s.denoise and den is not None:
            rsky, rsub = self._region_masks(s, k, (bx, by, bw, bh)) if s.denoise_masked > 0.001 else (None, None)
            img = denoise_finish(src, den, s, rsky, rsub, 1.0)
        img = sharpen(img, s.sharpen, 1.0)
        img = tone_stage(img, s, lens, (W, H), origin=(bx, by))
        pre = geo.apply(img, window, src_origin=(bx, by))
        before = geo.apply(src, window, src_origin=(bx, by))
        # LUT from the whole photo (as in the export)
        pre_small, _, _ = self._whole_pre(s, False)
        lut = self._lut_for(s, pre_small)
        scale = W / max(1, rotate90(self.small, k).shape[1])
        sky, subject = self._warp_masks(s, geo, window, (bx, by), (scale, bx, by, bw, bh))
        after = look_stage(pre, s, lut, max(geo.out_w, geo.out_h), sky, subject)
        after = add_grain(after, s.grain, 1.0, seed=7 + x0 * 7919 + y0)
        after = self._overlay(after, sky, subject)
        self._last_pre = pre
        hist, clip = histogram(after)
        return {"mode": "detail", "after": to_qimage(after), "before": to_qimage(before), "hist": hist,
                "clip": clip, "marker": None, "size": (ww, wh), "crop_edit": False,
                "win_rel": (ww / geo.out_w, wh / geo.out_h),
                "denoised": not s.denoise or den is not None}

    def sample_neutral(self, x: float, y: float):
        """Linear RGB around a point of the last rendered image (pipette)."""
        pre = self._last_pre
        if pre is None:
            return None
        h, w = pre.shape[:2]
        cx, cy = int(x * (w - 1)), int(y * (h - 1))
        r = max(2, int(min(w, h) * 0.004))
        patch = pre[max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1]
        if patch.size == 0:
            return None
        return srgb_to_linear(patch).reshape(-1, 3).mean(0)

    def shutdown(self):
        self._cancel.set()
        for ex in (self._io, self._ai, self._render, self._analysis):
            ex.shutdown(wait=False, cancel_futures=True)
