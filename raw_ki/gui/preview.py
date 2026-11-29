"""Preview engine: background loading, AI caches and fast re-rendering.

* Whole-image preview: half-size RAW scaled to ``PREVIEW_SIZE``; its AI
  denoise is computed once per photo and blended by the strength slider.
* 100 % detail view: a window of the full-resolution photo; only the source
  region needed for that window is denoised (cached with a margin).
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

import numpy as np
from PySide6.QtCore import QObject, Signal

from ..color import srgb_to_linear
from ..denoise import Cancelled, blend
from ..lens import LensCorrection
from ..pipeline import Processor, look_stage, make_geometry, resize_max, rotate90, tone_stage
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

    def __init__(self, processor: Processor):
        super().__init__()
        self.proc = processor
        self._io = ThreadPoolExecutor(1, thread_name_prefix="preview-io")
        self._ai = ThreadPoolExecutor(1, thread_name_prefix="preview-ai")
        self._render = ThreadPoolExecutor(1, thread_name_prefix="preview-render")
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
        self._pending = False

    # -- photo selection ---------------------------------------------------
    def open(self, path: Path | None, settings: Settings):
        self._cancel.set()
        self._cancel = threading.Event()
        self.gen += 1
        self.path = path
        self.small = self.small_den = self.full = None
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

        def job():
            try:
                lens = self.proc.lens_for(path)
                small = resize_max(load_image(path, half_size=True), PREVIEW_SIZE)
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
            if self.mode == "detail":
                self._ensure_full(gen, cancel)
        self._io.submit(job)

    def set_settings(self, s: Settings):
        old = self.settings
        self.settings = s.copy()
        if s.denoise and not old.denoise and self.small is not None and self.small_den is None:
            self._start_small_denoise(self.gen, self._cancel)
        self.request()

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
                dev = self.proc.denoiser.device
                den = self.proc.denoise(small, cancel=cancel, progress=lambda f: self.status.emit(
                    f"KI-Entrauschen der Vorschau ({dev}) … {f * 100:.0f} %"))
                if gen == self.gen:
                    self.small_den = den
                    self.status.emit(f"Vorschau entrauscht in {time.time() - t0:.1f} s ({dev})")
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
                full = load_image(path)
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

    def _whole_pre(self, s: Settings, crop_edit: bool):
        small, den, lens = self.small, self.small_den, self.lens
        lens = lens if s.lens_enabled else None
        img = blend(small, den, s.denoise_strength) if (s.denoise and den is not None) else small
        img = tone_stage(img, s, lens, (img.shape[1], img.shape[0]))
        img = rotate90(img, s.rotate90)
        sg = replace(s, crop=None) if crop_edit else s
        geo = make_geometry(img.shape[1], img.shape[0], sg, lens)
        return geo.apply(img), geo, rotate90(small, s.rotate90)

    def _render_whole(self, s: Settings):
        pre, geo, raw_rot = self._whole_pre(s, self.crop_edit)
        lut = self._lut_for(s, pre)
        after = look_stage(pre, s, lut)
        before = geo.apply(raw_rot)
        self._last_pre = pre
        hist, clip = histogram(after)
        # size of the 100 % window relative to the whole preview
        full_long = max(self.full.shape[:2]) if self.full is not None else max(self.small.shape[:2]) * 2
        rel = DETAIL_SIZE / full_long * max(after.shape[:2])
        marker = (*self.detail_center, rel / after.shape[1], rel / after.shape[0])
        return {"mode": "whole", "after": to_qimage(after), "before": to_qimage(before), "hist": hist,
                "clip": clip, "marker": marker, "size": (after.shape[1], after.shape[0]),
                "crop_edit": self.crop_edit, "denoised": s.denoise and self.small_den is not None}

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
        img = blend(src, den, s.denoise_strength) if (s.denoise and den is not None) else src
        img = tone_stage(img, s, lens, (W, H), origin=(bx, by))
        pre = geo.apply(img, window, src_origin=(bx, by))
        before = geo.apply(src, window, src_origin=(bx, by))
        # LUT from the whole photo (as in the export)
        pre_small, _, _ = self._whole_pre(s, False)
        lut = self._lut_for(s, pre_small)
        after = look_stage(pre, s, lut, ref_size=max(geo.out_w, geo.out_h))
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
        for ex in (self._io, self._ai, self._render):
            ex.shutdown(wait=False, cancel_futures=True)
