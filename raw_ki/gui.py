"""Windows desktop app (PySide6)."""
from __future__ import annotations

import os
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, QSettings, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QColor, QDesktopServices, QIcon, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QFileDialog, QFormLayout,
    QGroupBox, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow,
    QMessageBox, QProgressBar, QPushButton, QSlider, QSpinBox, QSplitter, QStyle,
    QVBoxLayout, QWidget,
)

from . import __version__
from .denoise import Cancelled, blend
from .enhance import adjust_exposure
from .pipeline import Processor, Settings, resize_max
from .raw_io import RAW_EXTENSIONS, SUPPORTED_EXTENSIONS, is_supported, load_image, to_uint8

PREVIEW_SIZE = 1280     # longest side of the whole-image preview
CROP_SIZE = 576         # 100 % view (3x3 AI tiles)
SIZE_PRESETS = [("Original (volle Auflösung)", 0), ("6000 px", 6000), ("4000 px", 4000),
                ("3000 px", 3000), ("2048 px (Web)", 2048)]


class Bus(QObject):
    """Signals to move results from worker threads to the GUI thread."""
    preview_loaded = Signal(int, object)          # gen, small image
    preview_denoised = Signal(int, str, object)   # gen, kind ("whole"/"crop"), image
    crop_loaded = Signal(int, object, int)        # gen, crop, full long side
    rendered = Signal(int, object, object)        # gen, before, after
    preview_status = Signal(str)
    export_progress = Signal(int, int, str, float)
    export_file_done = Signal(int, str, bool, str)
    export_finished = Signal(bool)
    error = Signal(str)


# --------------------------------------------------------------------------
class ImageView(QWidget):
    """Shows an image scaled to fit; reports clicks as relative positions."""
    clicked = Signal(float, float)

    def __init__(self):
        super().__init__()
        self._img: QImage | None = None
        self._marker: tuple[float, float] | None = None
        self._text = "Fotos per Drag & Drop hinzufügen oder links auswählen"
        self.setMinimumSize(400, 300)
        self.setCursor(Qt.CrossCursor)

    def set_image(self, arr: np.ndarray | None, marker=None):
        if arr is None:
            self._img = None
        else:
            u8 = np.ascontiguousarray(to_uint8(arr))
            h, w = u8.shape[:2]
            self._img = QImage(u8.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        self._marker = marker
        self.update()

    def set_text(self, text: str):
        self._text = text
        self.update()

    def _target(self) -> QRectF | None:
        if self._img is None:
            return None
        w, h = self._img.width(), self._img.height()
        s = min(self.width() / w, self.height() / h)
        return QRectF((self.width() - w * s) / 2, (self.height() - h * s) / 2, w * s, h * s)

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(32, 32, 32))
        t = self._target()
        if t is None:
            p.setPen(QColor(170, 170, 170))
            p.drawText(self.rect(), Qt.AlignCenter | Qt.TextWordWrap, self._text)
            return
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.drawImage(t, self._img)
        if self._marker:
            mx, my, mw, mh = self._marker
            p.setPen(QPen(QColor(255, 200, 0), 2))
            p.drawRect(QRectF(t.x() + (mx - mw / 2) * t.width(), t.y() + (my - mh / 2) * t.height(),
                              mw * t.width(), mh * t.height()))

    def mousePressEvent(self, e):
        t = self._target()
        if t is None:
            return
        pos: QPointF = e.position()
        if t.contains(pos):
            self.clicked.emit((pos.x() - t.x()) / t.width(), (pos.y() - t.y()) / t.height())


def labeled_slider(lo, hi, value, fmt):
    s = QSlider(Qt.Horizontal)
    s.setRange(lo, hi)
    s.setValue(value)
    lbl = QLabel()
    lbl.setMinimumWidth(52)
    lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
    s.valueChanged.connect(lambda v: lbl.setText(fmt(v)))
    lbl.setText(fmt(value))
    box = QWidget()
    lay = QHBoxLayout(box)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.addWidget(s, 1)
    lay.addWidget(lbl)
    return s, box


# --------------------------------------------------------------------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"RAW KI – Entrauschen & Verbessern  {__version__}")
        self.resize(1500, 900)
        self.setAcceptDrops(True)
        self.qs = QSettings("RawKI", "RawKI")

        self.bus = Bus()
        self.processor = Processor()
        self.loader = ThreadPoolExecutor(1, thread_name_prefix="load")
        self.ai = ThreadPoolExecutor(1, thread_name_prefix="ai")
        self.renderer = ThreadPoolExecutor(1, thread_name_prefix="render")
        self.exporter = ThreadPoolExecutor(1, thread_name_prefix="export")
        self.export_cancel = threading.Event()
        self.preview_cancel = threading.Event()
        self.exporting = False

        # preview state
        self.gen = 0
        self.cur_path: Path | None = None
        self.small = None
        self.small_den = None
        self.crop = None
        self.crop_den = None
        self.full_long = 0
        self.crop_center = (0.5, 0.5)
        self.render_gen = 0

        self._build_ui()
        self._load_settings()
        self._connect()
        self.render_timer = QTimer(self, singleShot=True, interval=120)
        self.render_timer.timeout.connect(self._render)
        self.statusBar().showMessage(self.processor.model_status())

    # ---------------------------------------------------------------- UI
    def _build_ui(self):
        style = self.style()
        # left: file list
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.addWidget(QLabel("<b>Fotos</b>"))
        self.files = QListWidget()
        self.files.setSelectionMode(QAbstractItemView.ExtendedSelection)
        ll.addWidget(self.files, 1)
        row = QHBoxLayout()
        self.btn_add = QPushButton("Fotos …")
        self.btn_add_dir = QPushButton("Ordner …")
        row.addWidget(self.btn_add)
        row.addWidget(self.btn_add_dir)
        ll.addLayout(row)
        row = QHBoxLayout()
        self.btn_remove = QPushButton("Entfernen")
        self.btn_clear = QPushButton("Leeren")
        row.addWidget(self.btn_remove)
        row.addWidget(self.btn_clear)
        ll.addLayout(row)

        # centre: preview
        centre = QWidget()
        cl = QVBoxLayout(centre)
        bar = QHBoxLayout()
        self.view_mode = QComboBox()
        self.view_mode.addItems(["Ganzes Bild", "100 % Ausschnitt"])
        self.view_mode.setToolTip("Im ganzen Bild klicken, um den Ausschnitt für die 100 %-Ansicht zu wählen.")
        self.btn_before = QPushButton("Vorher (gedrückt halten)")
        self.compare = QCheckBox("Vorher/Nachher nebeneinander")
        bar.addWidget(QLabel("Ansicht:"))
        bar.addWidget(self.view_mode)
        bar.addSpacing(12)
        bar.addWidget(self.btn_before)
        bar.addWidget(self.compare)
        bar.addStretch(1)
        cl.addLayout(bar)
        views = QHBoxLayout()
        self.view_before = ImageView()
        self.view_before.setVisible(False)
        self.view = ImageView()
        views.addWidget(self.view_before, 1)
        views.addWidget(self.view, 1)
        cl.addLayout(views, 1)
        self.preview_info = QLabel(" ")
        cl.addWidget(self.preview_info)

        # right: settings
        right = QWidget()
        right.setMinimumWidth(330)
        rl = QVBoxLayout(right)

        g = QGroupBox("KI-Entrauschen")
        f = QFormLayout(g)
        self.cb_denoise = QCheckBox("aktiv")
        self.s_denoise, w = labeled_slider(0, 100, 100, lambda v: f"{v} %")
        f.addRow(self.cb_denoise)
        f.addRow("Stärke", w)
        rl.addWidget(g)

        g = QGroupBox("KI-Farben && Kontrast")
        f = QFormLayout(g)
        self.cb_enhance = QCheckBox("aktiv")
        self.s_enhance, w = labeled_slider(0, 100, 80, lambda v: f"{v} %")
        f.addRow(self.cb_enhance)
        f.addRow("Stärke", w)
        rl.addWidget(g)

        g = QGroupBox("Feinabstimmung")
        f = QFormLayout(g)
        self.s_exposure, w = labeled_slider(-200, 200, 0, lambda v: f"{v / 100:+.2f} EV")
        f.addRow("Belichtung", w)
        self.s_local, w = labeled_slider(0, 100, 20, lambda v: f"{v} %")
        f.addRow("Lokaler Kontrast", w)
        self.s_vibrance, w = labeled_slider(-100, 100, 15, lambda v: f"{v:+d}")
        f.addRow("Dynamik", w)
        self.btn_reset = QPushButton("Standardwerte")
        f.addRow(self.btn_reset)
        rl.addWidget(g)

        g = QGroupBox("JPG-Export")
        f = QFormLayout(g)
        out_row = QHBoxLayout()
        self.out_dir = QLineEdit()
        self.out_dir.setPlaceholderText("leer = Unterordner „KI_JPG“ neben den RAWs")
        self.btn_out = QPushButton("…")
        self.btn_out.setFixedWidth(32)
        out_row.addWidget(self.out_dir, 1)
        out_row.addWidget(self.btn_out)
        f.addRow("Zielordner", out_row)
        self.size = QComboBox()
        for name, _ in SIZE_PRESETS:
            self.size.addItem(name)
        self.size.setToolTip("Kleinere Größen sind viel schneller, weil vor dem Entrauschen verkleinert wird.")
        f.addRow("Größe", self.size)
        self.quality = QSpinBox()
        self.quality.setRange(50, 100)
        self.quality.setValue(95)
        f.addRow("JPG-Qualität", self.quality)
        self.suffix = QLineEdit("_ki")
        f.addRow("Dateiname-Zusatz", self.suffix)
        self.cb_gpu = QCheckBox("Grafikkarte verwenden (DirectML)")
        f.addRow(self.cb_gpu)
        rl.addWidget(g)

        self.btn_export_sel = QPushButton("Ausgewählte exportieren")
        self.btn_export_all = QPushButton("Alle exportieren")
        self.btn_export_all.setIcon(style.standardIcon(QStyle.SP_DialogSaveButton))
        self.btn_cancel = QPushButton("Abbrechen")
        self.btn_cancel.setEnabled(False)
        self.btn_open_out = QPushButton("Zielordner öffnen")
        rl.addWidget(self.btn_export_sel)
        rl.addWidget(self.btn_export_all)
        rl.addWidget(self.btn_cancel)
        rl.addWidget(self.btn_open_out)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress_lbl = QLabel(" ")
        self.progress_lbl.setWordWrap(True)
        rl.addWidget(self.progress)
        rl.addWidget(self.progress_lbl)
        rl.addStretch(1)

        split = QSplitter()
        split.addWidget(left)
        split.addWidget(centre)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        split.setSizes([240, 900, 340])
        self.setCentralWidget(split)

        act = QAction("Fotos hinzufügen", self, shortcut="Ctrl+O", triggered=self._add_files)
        self.addAction(act)

    def _connect(self):
        self.btn_add.clicked.connect(self._add_files)
        self.btn_add_dir.clicked.connect(self._add_dir)
        self.btn_remove.clicked.connect(self._remove_selected)
        self.btn_clear.clicked.connect(self.files.clear)
        self.btn_out.clicked.connect(self._choose_out)
        self.btn_open_out.clicked.connect(self._open_out)
        self.btn_export_sel.clicked.connect(lambda: self._export(selected_only=True))
        self.btn_export_all.clicked.connect(lambda: self._export(selected_only=False))
        self.btn_cancel.clicked.connect(self.export_cancel.set)
        self.btn_reset.clicked.connect(self._reset)
        self.files.currentItemChanged.connect(lambda cur, _: self._select(cur))
        self.view_mode.currentIndexChanged.connect(lambda _: self._reload_preview())
        self.view.clicked.connect(self._view_clicked)
        self.btn_before.pressed.connect(lambda: self._show_before(True))
        self.btn_before.released.connect(lambda: self._show_before(False))
        self.compare.toggled.connect(self._toggle_compare)
        self.cb_gpu.toggled.connect(self.processor.set_use_gpu)

        for s in (self.s_enhance, self.s_exposure, self.s_local, self.s_vibrance, self.s_denoise):
            s.valueChanged.connect(self._schedule_render)
        for c in (self.cb_enhance, self.cb_denoise):
            c.toggled.connect(self._schedule_render)
        self.cb_denoise.toggled.connect(self._denoise_toggled)

        b = self.bus
        b.preview_loaded.connect(self._on_preview_loaded)
        b.crop_loaded.connect(self._on_crop_loaded)
        b.preview_denoised.connect(self._on_denoised)
        b.rendered.connect(self._on_rendered)
        b.preview_status.connect(self.preview_info.setText)
        b.export_progress.connect(self._on_export_progress)
        b.export_file_done.connect(self._on_export_file_done)
        b.export_finished.connect(self._on_export_finished)
        b.error.connect(lambda m: QMessageBox.warning(self, "Fehler", m))

    # ---------------------------------------------------------- settings
    def settings(self) -> Settings:
        return Settings(
            denoise=self.cb_denoise.isChecked(), denoise_strength=self.s_denoise.value() / 100,
            enhance=self.cb_enhance.isChecked(), enhance_strength=self.s_enhance.value() / 100,
            exposure=self.s_exposure.value() / 100, local_contrast=self.s_local.value() / 100,
            vibrance=self.s_vibrance.value() / 100, jpeg_quality=self.quality.value(),
            max_size=SIZE_PRESETS[self.size.currentIndex()][1],
            suffix=self.suffix.text(), use_gpu=self.cb_gpu.isChecked(),
        )

    def _apply_settings(self, s: Settings):
        self.cb_denoise.setChecked(s.denoise)
        self.s_denoise.setValue(round(s.denoise_strength * 100))
        self.cb_enhance.setChecked(s.enhance)
        self.s_enhance.setValue(round(s.enhance_strength * 100))
        self.s_exposure.setValue(round(s.exposure * 100))
        self.s_local.setValue(round(s.local_contrast * 100))
        self.s_vibrance.setValue(round(s.vibrance * 100))
        self.quality.setValue(s.jpeg_quality)
        sizes = [v for _, v in SIZE_PRESETS]
        self.size.setCurrentIndex(sizes.index(s.max_size) if s.max_size in sizes else 0)
        self.suffix.setText(s.suffix)
        self.cb_gpu.setChecked(s.use_gpu)

    def _load_settings(self):
        d = {k: self.qs.value(k) for k in Settings().to_dict() if self.qs.contains(k)}
        for k, v in list(d.items()):
            if isinstance(getattr(Settings(), k), bool):
                d[k] = v in (True, "true", "1", 1)
        s = Settings.from_dict(d)
        self._apply_settings(s)
        self.processor.set_use_gpu(s.use_gpu)
        self.out_dir.setText(self.qs.value("out_dir", "") or "")
        geo = self.qs.value("geometry")
        if geo is not None:
            self.restoreGeometry(geo)

    def _save_settings(self):
        for k, v in self.settings().to_dict().items():
            self.qs.setValue(k, v)
        self.qs.setValue("out_dir", self.out_dir.text())
        self.qs.setValue("geometry", self.saveGeometry())

    def _reset(self):
        d = Settings()
        cur = self.settings()
        d.jpeg_quality, d.max_size, d.suffix, d.use_gpu = cur.jpeg_quality, cur.max_size, cur.suffix, cur.use_gpu
        self._apply_settings(d)

    # ---------------------------------------------------------- file list
    def add_paths(self, paths):
        existing = {self.files.item(i).data(Qt.UserRole) for i in range(self.files.count())}
        first_new = None
        for p in paths:
            p = Path(p)
            cands = sorted(x for x in p.iterdir() if x.is_file() and is_supported(x)) if p.is_dir() else [p]
            for c in cands:
                if not is_supported(c) or str(c) in existing:
                    continue
                item = QListWidgetItem(c.name)
                item.setData(Qt.UserRole, str(c))
                item.setToolTip(str(c))
                self.files.addItem(item)
                existing.add(str(c))
                first_new = first_new or item
        if first_new and self.files.currentItem() is None:
            self.files.setCurrentItem(first_new)

    def _add_files(self):
        raw = " ".join(f"*{e} *{e.upper()}" for e in sorted(RAW_EXTENSIONS))
        img = " ".join(f"*{e}" for e in sorted(SUPPORTED_EXTENSIONS - RAW_EXTENSIONS))
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Fotos auswählen", self.qs.value("last_dir", ""),
            f"Sony RAW (*.arw *.ARW);;Alle RAW-Formate ({raw});;Bilder ({img});;Alle Dateien (*)")
        if paths:
            self.qs.setValue("last_dir", str(Path(paths[0]).parent))
            self.add_paths(paths)

    def _add_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Ordner mit RAW-Fotos", self.qs.value("last_dir", ""))
        if d:
            self.qs.setValue("last_dir", d)
            self.add_paths([d])

    def _remove_selected(self):
        for item in self.files.selectedItems():
            self.files.takeItem(self.files.row(item))

    def _choose_out(self):
        d = QFileDialog.getExistingDirectory(self, "Zielordner für JPGs", self.out_dir.text())
        if d:
            self.out_dir.setText(d)

    def _out_dir_for(self, src: Path) -> Path:
        t = self.out_dir.text().strip()
        return Path(t) if t else src.parent / "KI_JPG"

    def _open_out(self):
        item = self.files.currentItem()
        d = self.out_dir.text().strip() or (str(self._out_dir_for(Path(item.data(Qt.UserRole)))) if item else "")
        if d and Path(d).is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(d))

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.add_paths([u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()])

    # ---------------------------------------------------------- preview
    def _select(self, item):
        self.cur_path = Path(item.data(Qt.UserRole)) if item else None
        self.crop_center = (0.5, 0.5)
        self._reload_preview()

    def _crop_mode(self) -> bool:
        return self.view_mode.currentIndex() == 1

    def _reload_preview(self):
        self.gen += 1
        self.preview_cancel.set()
        self.preview_cancel = threading.Event()
        self.small = self.small_den = self.crop = self.crop_den = None
        self.view.set_image(None)
        self.view_before.set_image(None)
        if self.cur_path is None:
            return
        self.view.set_text("Foto wird geladen …")
        gen, path, cancel = self.gen, self.cur_path, self.preview_cancel

        def job():
            try:
                small = resize_max(load_image(path, half_size=True), PREVIEW_SIZE)
                self.bus.preview_loaded.emit(gen, small)
            except Exception as e:
                self.bus.preview_status.emit(f"Kann {path.name} nicht öffnen: {e}")
        self.loader.submit(job)
        if self._crop_mode():
            self._load_crop(gen, path, cancel)

    def _load_crop(self, gen, path, cancel):
        cx, cy = self.crop_center

        def job():
            try:
                self.bus.preview_status.emit("100 %-Ausschnitt: RAW wird in voller Auflösung entwickelt …")
                full = load_image(path)
                h, w = full.shape[:2]
                c = min(CROP_SIZE, h, w)
                x0 = int(np.clip(cx * w - c / 2, 0, w - c))
                y0 = int(np.clip(cy * h - c / 2, 0, h - c))
                crop = full[y0:y0 + c, x0:x0 + c].copy()
                del full
                if not cancel.is_set():
                    self.bus.crop_loaded.emit(gen, crop, max(h, w))
            except Exception as e:
                self.bus.preview_status.emit(f"Fehler: {e}")
        self.loader.submit(job)

    def _view_clicked(self, x, y):
        if self.small is None:
            return
        self.crop_center = (x, y)
        if self._crop_mode():
            return
        self.view_mode.setCurrentIndex(1)  # triggers reload

    def _on_preview_loaded(self, gen, small):
        if gen != self.gen:
            return
        self.small = small
        self._start_preview_denoise("whole", small, gen)
        self._render()

    def _on_crop_loaded(self, gen, crop, full_long):
        if gen != self.gen:
            return
        self.crop, self.full_long = crop, full_long
        self._start_preview_denoise("crop", crop, gen)
        self._render()

    def _denoise_toggled(self, on):
        if on and self.small is not None:
            if self.small_den is None:
                self._start_preview_denoise("whole", self.small, self.gen)
            if self.crop is not None and self.crop_den is None:
                self._start_preview_denoise("crop", self.crop, self.gen)

    def _start_preview_denoise(self, kind, img, gen):
        if not self.cb_denoise.isChecked() or (kind == "whole" and self._crop_mode()):
            return
        cancel = self.preview_cancel

        def job():
            if cancel.is_set():
                return
            try:
                t0 = time.time()
                label = "Ausschnitt" if kind == "crop" else "Vorschau"
                dev = self.processor.denoiser.device
                den = self.processor.denoise(
                    img, cancel=cancel,
                    progress=lambda f: self.bus.preview_status.emit(f"KI-Entrauschen ({label}, {dev}) … {f * 100:.0f} %"))
                self.bus.preview_status.emit(f"KI-Entrauschen ({label}) fertig in {time.time() - t0:.1f} s – {dev}")
                self.bus.preview_denoised.emit(gen, kind, den)
            except Cancelled:
                pass
            except Exception as e:
                self.bus.preview_status.emit(f"Entrauschen fehlgeschlagen: {e}")
        self.ai.submit(job)

    def _on_denoised(self, gen, kind, den):
        if gen != self.gen:
            return
        if kind == "whole":
            self.small_den = den
        else:
            self.crop_den = den
        self._render()

    def _schedule_render(self, *_):
        self.render_timer.start()

    def _render(self):
        if self.small is None:
            return
        crop_mode = self._crop_mode()
        if crop_mode and self.crop is None:
            self.view.set_text("100 %-Ausschnitt wird vorbereitet …")
            return
        s = self.settings()
        base, den = (self.crop, self.crop_den) if crop_mode else (self.small, self.small_den)
        small, small_den, full_long = self.small, self.small_den, self.full_long
        self.render_gen += 1
        rgen, gen = self.render_gen, self.gen

        def job():
            if rgen != self.render_gen:
                return  # a newer render is pending
            try:
                img = base
                if s.denoise and den is not None:
                    img = blend(base, den, s.denoise_strength)
                lut = None
                if s.enhance:
                    analysis = small_den if (s.denoise and small_den is not None) else small
                    lut = self.processor.predict_lut(adjust_exposure(analysis, s.exposure))
                out = Processor.finish(img, s, lut, full_long if crop_mode else None)
                self.bus.rendered.emit(gen, base, out)
            except Exception:
                self.bus.preview_status.emit("Vorschau-Fehler: " + traceback.format_exc(limit=1))
        self.renderer.submit(job)

    def _on_rendered(self, gen, before, after):
        if gen != self.gen:
            return
        self._before, self._after = before, after
        marker = None
        if not self._crop_mode() and self.small is not None:
            h, w = self.small.shape[:2]
            # Approximate size of the 100 % crop in the whole preview
            # (the full photo has roughly 2 x 2 the half-size resolution).
            long_full = self.full_long or max(h, w) * 4
            rel = CROP_SIZE / long_full * max(h, w)
            marker = (*self.crop_center, rel / w, rel / h)
        self._marker = marker
        self.view.set_image(after, marker)
        self.view_before.set_image(before)
        if not self._crop_mode() and not self.cb_denoise.isChecked():
            self.preview_info.setText("Tipp: Ins Bild klicken für die 100 %-Ansicht (Rauschen beurteilen).")

    def _show_before(self, on):
        if getattr(self, "_after", None) is None:
            return
        self.view.set_image(self._before if on else self._after, None if on else self._marker)

    def _toggle_compare(self, on):
        self.view_before.setVisible(on)

    # ---------------------------------------------------------- export
    def _export(self, selected_only: bool):
        if self.exporting:
            return
        items = self.files.selectedItems() if selected_only else [self.files.item(i) for i in range(self.files.count())]
        if not items:
            QMessageBox.information(self, "Export", "Keine Fotos ausgewählt.")
            return
        rows = [self.files.row(i) for i in items]
        paths = [Path(i.data(Qt.UserRole)) for i in items]
        s = self.settings()
        self._save_settings()
        self.exporting = True
        self.export_cancel = threading.Event()
        cancel = self.export_cancel
        self.btn_cancel.setEnabled(True)
        self.btn_export_all.setEnabled(False)
        self.btn_export_sel.setEnabled(False)
        outs = [self._out_dir_for(p) for p in paths]

        def job():
            ok_all = True
            for n, (row, src, out) in enumerate(zip(rows, paths, outs)):
                if cancel.is_set():
                    ok_all = False
                    break
                try:
                    t0 = time.time()
                    dest = self.processor.process_file(
                        src, out, s, cancel=cancel,
                        status=lambda m, f, n=n, src=src: self.bus.export_progress.emit(n, len(paths), f"{src.name}: {m}", f))
                    self.bus.export_file_done.emit(row, str(dest), True, f"{time.time() - t0:.0f} s")
                except Cancelled:
                    ok_all = False
                    break
                except Exception as e:
                    ok_all = False
                    self.bus.export_file_done.emit(row, str(src), False, str(e))
            self.bus.export_finished.emit(ok_all and not cancel.is_set())
        self.exporter.submit(job)

    def _on_export_progress(self, n, total, msg, frac):
        self.progress.setValue(int((n + frac) / total * 1000))
        self.progress_lbl.setText(f"Foto {n + 1} von {total} – {msg} {frac * 100:.0f} %")

    def _on_export_file_done(self, row, path, ok, info):
        item = self.files.item(row)
        if item is None:
            return
        if ok:
            item.setText(f"✔ {Path(item.data(Qt.UserRole)).name}")
            item.setToolTip(f"Exportiert: {path} ({info})")
        else:
            item.setText(f"✖ {Path(item.data(Qt.UserRole)).name}")
            item.setToolTip(f"Fehler: {info}")
            self.progress_lbl.setText(f"Fehler bei {Path(path).name}: {info}")

    def _on_export_finished(self, ok):
        self.exporting = False
        self.btn_cancel.setEnabled(False)
        self.btn_export_all.setEnabled(True)
        self.btn_export_sel.setEnabled(True)
        if ok:
            self.progress.setValue(1000)
            self.progress_lbl.setText("Export abgeschlossen.")
        elif self.export_cancel.is_set():
            self.progress_lbl.setText("Export abgebrochen.")

    def closeEvent(self, e):
        self._save_settings()
        self.export_cancel.set()
        self.preview_cancel.set()
        for ex in (self.loader, self.ai, self.renderer, self.exporter):
            ex.shutdown(wait=False, cancel_futures=True)
        super().closeEvent(e)


def main() -> int:
    if sys.platform == "win32":
        try:  # own taskbar icon/group instead of python.exe
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("RawKI.App")
        except Exception:
            pass
    app = QApplication(sys.argv)
    app.setApplicationName("RAW KI")
    app.setStyle("Fusion")
    icon = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent)) / "assets" / "icon.png"
    if icon.exists():
        app.setWindowIcon(QIcon(str(icon)))
    w = MainWindow()
    w.show()
    args = [a for a in sys.argv[1:] if os.path.exists(a)]
    if args:
        w.add_paths(args)
    return app.exec()
