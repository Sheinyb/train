"""Main window: gallery + editor."""
from __future__ import annotations

import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PySide6.QtCore import QFileSystemWatcher, QItemSelectionModel, QSettings, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QDesktopServices, QKeySequence
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QFrame,
                               QHBoxLayout, QInputDialog, QLabel, QLineEdit, QListView, QListWidget,
                               QListWidgetItem, QMainWindow, QMenu,
                               QMessageBox, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSlider, QSplitter,
                               QStackedWidget, QToolButton, QVBoxLayout, QWidget)

from .. import __version__, importer, winintegration
from ..appdirs import log_file
from ..color import wb_from_neutral
from ..denoise import Cancelled
from ..geometry import ASPECTS, aspect_crop
from ..history import History
from ..pipeline import Processor
from ..raw_io import RAW_EXTENSIONS, SUPPORTED_EXTENSIONS, is_supported
from ..settings import ExportOptions, PresetStore, Settings, SidecarStore, preset_settings
from .dialogs import AppSettingsDialog, ExportDialog, HelpDialog, ImportDialog, PasteDialog
from .jobs import JobRunner
from .library import GalleryDelegate, GalleryFilter, GalleryModel, ItemRole, Library, PhotoItem
from .preview import PreviewEngine
from .widgets import CurveEditor, Histogram, ImageView, Notice, Section, ValueSlider

log = logging.getLogger(__name__)
MAX_UNDO = 100


def app_settings() -> QSettings:
    """Program settings; an INI file in the data folder when RAW_KI_DATA is
    set (portable use, tests), otherwise the normal per-user location."""
    if os.environ.get("RAW_KI_DATA"):
        from ..appdirs import data_dir

        return QSettings(str(data_dir() / "settings.ini"), QSettings.IniFormat)
    return QSettings("RawKI", "RawKI")


class MainWindow(QMainWindow):
    cardsFound = Signal(object, object, int)     # root, new files, total
    externalPaths = Signal(list)

    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"RAW KI {__version__}")
        self.resize(1600, 980)
        self.setAcceptDrops(True)
        self.qs = app_settings()
        self.app_cfg = self._load_app_cfg()
        self.export_opts = ExportOptions.from_dict(self._qs_dict("export"))

        self.processor = Processor(use_gpu=self.app_cfg["use_gpu"])
        self.presets = PresetStore()
        self.sidecars = SidecarStore()
        self.library = Library(self.sidecars, self._default_settings)
        self.model = GalleryModel(self.library)
        self.proxy = GalleryFilter()
        self.proxy.setSourceModel(self.model)
        self.proxy.sort(0)
        self.engine = PreviewEngine(self.processor)
        self.jobs = JobRunner()
        self._bg = ThreadPoolExecutor(1, thread_name_prefix="cards")

        self.current: PhotoItem | None = None
        self.hist = History()              # edit history of the current photo
        self._bg_label = ""                # history label for a change made by a background job
        self.clipboard: Settings | None = None
        self._loading_ui = False
        self._last_result = None
        self._showing_before = False
        self.sources: list[str] = []
        self._dismissed_cards: dict[str, int] = {}
        self._card_scan_running = False
        self._pending_new: dict[str, int] = {}

        self._build_actions()
        self._build_ui()
        self._build_menus()
        self._connect()
        self._apply_filter_settings()

        self.save_timer = QTimer(self, singleShot=True, interval=500, timeout=self._save_current)
        self.watcher = QFileSystemWatcher(self)
        self.watcher.directoryChanged.connect(lambda _: self.rescan_timer.start())
        self.rescan_timer = QTimer(self, singleShot=True, interval=1500, timeout=self._rescan_folders)
        self.card_timer = QTimer(self, interval=4000, timeout=self._poll_cards)
        if self.app_cfg["detect_cards"]:
            self.card_timer.start()
        geo = self.qs.value("geometry")
        if geo is not None:
            self.restoreGeometry(geo)
        self._show_page("gallery")
        self.statusBar().showMessage(self.processor.model_status(), 8000)
        QTimer.singleShot(0, self._restore_session)

    # ================================================================ config
    def _qs_dict(self, group: str) -> dict:
        self.qs.beginGroup(group)
        d = {k: self.qs.value(k) for k in self.qs.childKeys()}
        self.qs.endGroup()
        return d

    def _save_qs_dict(self, group: str, d: dict):
        self.qs.beginGroup(group)
        for k, v in d.items():
            self.qs.setValue(k, v)
        self.qs.endGroup()

    def _load_app_cfg(self) -> dict:
        d = {"use_gpu": True, "default_preset": "Ausgewogen (Standard)", "restore_session": True,
             "watch_folders": True, "detect_cards": True, "appearance": "auto", "auto_new": False}
        for k, v in self._qs_dict("app").items():
            if k in d:
                d[k] = (str(v).lower() in ("true", "1")) if isinstance(d[k], bool) else str(v)
        return d

    def _default_settings(self) -> Settings:
        values = self.presets.get(self.app_cfg.get("default_preset", "")) or {}
        return preset_settings(values)

    # ================================================================ UI
    def _act(self, text, slot=None, shortcut=None, checkable=False, tip=None):
        a = QAction(text, self)
        if shortcut:
            a.setShortcut(QKeySequence(shortcut))
            a.setShortcutContext(Qt.WindowShortcut)
        if checkable:
            a.setCheckable(True)
        if tip:
            a.setToolTip(tip)
            a.setStatusTip(tip)
        if slot:
            (a.toggled if checkable else a.triggered).connect(slot)
        self.addAction(a)
        return a

    def _build_actions(self):
        A = self._act
        self.a_open = A("Fotos öffnen …", self.open_files, "Ctrl+O")
        self.a_open_dir = A("Ordner öffnen …", self.open_folder, "Ctrl+Shift+O")
        self.a_import = A("Speicherkarte importieren …", self.import_card, "Ctrl+I")
        self.a_export = A("Exportieren …", self.export_dialog, "Ctrl+E")
        self.a_quit = A("Beenden", self.close, "Ctrl+Q")
        self.a_undo = A("Rückgängig", self.do_undo, "Ctrl+Z")
        self.a_redo = A("Wiederholen", self.do_redo, "Ctrl+Y")
        self.a_copy = A("Einstellungen kopieren", self.copy_settings, "Ctrl+Shift+C")
        self.a_paste = A("Einstellungen einfügen …", self.paste_settings, "Ctrl+Shift+V")
        self.a_reset = A("Auf Standard zurücksetzen", self.reset_settings)
        self.a_prefs = A("Programmeinstellungen …", self.app_settings)
        self.a_gallery = A("Galerie", lambda: self._show_page("gallery"), "G", checkable=False)
        self.a_edit = A("Bearbeiten", lambda: self._show_page("edit"), "E")
        self.a_detail = A("100 %-Ansicht", self._toggle_detail, "Z")
        self.a_crop = A("Zuschneiden", None, "C")
        self.a_crop.triggered.connect(lambda: self.btn_crop.toggle())
        self.a_pipette = A("Pipette (Weißabgleich)", None, "W")
        self.a_pipette.triggered.connect(lambda: self.btn_pipette.toggle())
        self.a_full = A("Vollbild", self._toggle_fullscreen, "F11")
        self.a_prev = A("Vorheriges Foto", lambda: self._step(-1), "Left")
        self.a_next = A("Nächstes Foto", lambda: self._step(1), "Right")
        self.a_remove = A("Aus der Liste entfernen", self.remove_selected, "Delete")
        self.a_reject = A("Ablehnen", lambda: self.rate(-1, toggle=True), "X")
        for i in range(6):
            A(f"{i} Sterne", lambda _=False, i=i: self.rate(i), str(i))
        self.a_help = A("Tastenkürzel", lambda: HelpDialog(self).exec(), "F1")
        self.a_log = A("Protokolldatei öffnen", lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(log_file()))))
        self.a_about = A("Über RAW KI", self._about)
        self.a_prefs.setMenuRole(QAction.PreferencesRole)
        self.a_about.setMenuRole(QAction.AboutRole)
        self.a_quit.setMenuRole(QAction.QuitRole)
        self.a_hdr = A("HDR aus Belichtungsreihe …", self.make_hdr, "Ctrl+Shift+H")
        self.a_pano = A("Panorama erstellen …", self.make_panorama, "Ctrl+Shift+P")
        self.a_series = A("Serien erkennen", self.find_series, "Ctrl+Shift+S")
        self.a_series_reject = A("In Serien: alle außer dem schärfsten ablehnen", self.reject_series)
        self.a_autoangle = A("Automatisch begradigen", self.auto_straighten, "Ctrl+Shift+A")
        self.a_auto = A("Automatisch optimieren", self.auto_optimize, "A")
        self.a_denoise = A("KI-Entrauschen", self.denoise_request, "D",
                           tip="Foto bzw. alle markierten Fotos entrauschen (Stärke nach gemessenem Rauschen)")
        self.a_left = A("Verlauf && Schnappschüsse", self._toggle_left, "F7", checkable=True)
        self.a_split = A("Vorher/Nachher geteilt", None, "Y")
        self.a_split.triggered.connect(lambda: self.btn_split.toggle())
        self.a_snapshot = A("Schnappschuss erstellen …", self.create_snapshot, "Ctrl+N")
        self.a_xmp_save = A("Einstellungen als XMP speichern (Lightroom) …", self.xmp_save, "Ctrl+Shift+X",
                            tip="Schreibt <Foto>.xmp neben die markierten Fotos – Lightroom liest sie mit "
                                "„Metadaten aus Datei lesen“")
        self.a_xmp_load = A("XMP aus Lightroom importieren …", self.xmp_load, "Ctrl+Shift+L",
                            tip="Übernimmt Belichtung, Kontrast/Tonwerte, Gradationskurve, Klarheit, Dynamik, "
                                "Sättigung, Freistellung, Objektivkorrektur und Bewertung aus <Foto>.xmp")

    def _build_menus(self):
        mb = self.menuBar()
        m = mb.addMenu("&Datei")
        for a in (self.a_open, self.a_open_dir):
            m.addAction(a)
        self.recent_menu = m.addMenu("Zuletzt geöffnet")
        self.recent_menu.aboutToShow.connect(self._fill_recent)
        m.addAction(self.a_import)
        m.addSeparator()
        m.addAction(self.a_export)
        m.addSeparator()
        m.addAction(self.a_xmp_save)
        m.addAction(self.a_xmp_load)
        m.addSeparator()
        m.addAction(self.a_quit)
        m = mb.addMenu("&Bearbeiten")
        for a in (self.a_undo, self.a_redo, self.a_snapshot, None, self.a_copy, self.a_paste, self.a_reset, None):
            m.addSeparator() if a is None else m.addAction(a)
        self.preset_menu = m.addMenu("Preset anwenden")
        self.preset_menu.aboutToShow.connect(self._fill_preset_menu)
        m.addSeparator()
        m.addAction(self.a_reject)
        m.addAction(self.a_remove)
        m.addSeparator()
        m.addAction(self.a_prefs)
        m = mb.addMenu("&Ansicht")
        for a in (self.a_gallery, self.a_edit, None, self.a_left, self.a_detail, self.a_split, self.a_crop,
                  self.a_pipette, None, self.a_full):
            m.addSeparator() if a is None else m.addAction(a)
        m = mb.addMenu("&Werkzeuge")
        for a in (self.a_auto, self.a_denoise, None, self.a_hdr, self.a_pano, None, self.a_series, self.a_series_reject, None,
                  self.a_autoangle):
            m.addSeparator() if a is None else m.addAction(a)
        m = mb.addMenu("&Hilfe")
        for a in (self.a_help, self.a_log, self.a_about):
            m.addAction(a)

    def _build_ui(self):
        # ---- toolbar
        tb = self.addToolBar("Werkzeuge")
        tb.setMovable(False)
        self.setUnifiedTitleAndToolBarOnMac(True)
        tb.setIconSize(QSize(18, 18))
        brand = QLabel("RAW KI")
        brand.setObjectName("brand")
        tb.addWidget(brand)
        for a, t in ((self.a_open, "＋ Fotos"), (self.a_open_dir, "Ordner"), (self.a_import, "Speicherkarte")):
            b = QToolButton()
            b.setDefaultAction(a)
            b.setText(t)
            tb.addWidget(b)
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        tb.addWidget(spacer)
        # module picker on the right, like Lightroom's "Bibliothek | Entwickeln"
        self.tab_gallery = QToolButton(text="Galerie", checkable=True)
        self.tab_edit = QToolButton(text="Bearbeiten", checkable=True)
        sep = QLabel("|")
        sep.setObjectName("modsep")
        for w in (self.tab_gallery, sep, self.tab_edit):
            if isinstance(w, QToolButton):
                w.setObjectName("module")
            tb.addWidget(w)
        self.tab_gallery.clicked.connect(lambda: self._show_page("gallery"))
        self.tab_edit.clicked.connect(lambda: self._show_page("edit"))
        gap = QWidget()
        gap.setFixedWidth(14)
        tb.addWidget(gap)
        self.btn_export = QPushButton("Exportieren …")
        self.btn_export.setObjectName("accent")
        self.btn_export.clicked.connect(self.export_dialog)
        tb.addWidget(self.btn_export)

        # ---- central
        central = QWidget()
        cl = QVBoxLayout(central)
        cl.setContentsMargins(0, 0, 0, 0)
        self.notice = Notice()
        cl.addWidget(self.notice)
        self.pages = QStackedWidget()
        cl.addWidget(self.pages, 1)
        self.setCentralWidget(central)
        self.pages.addWidget(self._build_gallery_page())
        self.pages.addWidget(self._build_edit_page())

        # ---- status bar
        sb = self.statusBar()
        self.job_label = QLabel()
        self.job_label.setObjectName("dim")
        self.job_bar = QProgressBar()
        self.job_bar.setRange(0, 1000)
        self.job_bar.setFixedWidth(220)
        self.job_cancel = QPushButton("Abbrechen")
        self.job_cancel.setObjectName("flat")
        for w in (self.job_label, self.job_bar, self.job_cancel):
            sb.addPermanentWidget(w)
            w.hide()
        self.device_label = QLabel()
        self.device_label.setObjectName("dim")
        sb.addPermanentWidget(self.device_label)

    def _build_gallery_page(self):
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        bar = QHBoxLayout()
        bar.setContentsMargins(10, 6, 10, 6)
        self.search = QLineEdit()
        self.search.setMinimumWidth(220)
        self.search.setPlaceholderText("🔍  Dateiname suchen …")
        self.search.setClearButtonEnabled(True)
        self.search.setMaximumWidth(260)
        self.f_rating = QComboBox()
        for i, t in enumerate(["Alle Bewertungen", "ab ★", "ab ★★", "ab ★★★", "ab ★★★★", "★★★★★"]):
            self.f_rating.addItem(t, i)
        self.f_rejected = QCheckBox("Abgelehnte zeigen")
        self.f_rejected.setChecked(True)
        self.f_best = QCheckBox("Nur Bestes je Serie")
        self.f_best.setToolTip("Erst „Werkzeuge → Serien erkennen“ ausführen")
        self.f_sort = QComboBox()
        self.f_sort.addItem("Sortierung: Ordner/Name", "name")
        self.f_sort.addItem("Sortierung: Aufnahmedatum", "date")
        self.f_sort.addItem("Sortierung: Bewertung", "rating")
        self.thumb_size = QSlider(Qt.Horizontal)
        self.thumb_size.setRange(120, 360)
        self.thumb_size.setValue(int(self.qs.value("thumb_size", 200)))
        self.thumb_size.setFixedWidth(140)
        self.count_label = QLabel()
        self.count_label.setObjectName("dim")
        self.btn_series = QPushButton("◎ Serien erkennen")
        self.btn_series.setToolTip("Ähnliche Fotos (Serienbilder) gruppieren und das schärfste markieren")
        for w in (self.search, self.f_rating, self.f_rejected, self.f_best, self.f_sort, self.btn_series):
            bar.addWidget(w)
        bar.addStretch(1)
        bar.addWidget(self.count_label)
        bar.addSpacing(12)
        bar.addWidget(QLabel("Größe"))
        bar.addWidget(self.thumb_size)
        lay.addLayout(bar)

        self.gallery = QListView()
        self.gallery.setViewMode(QListView.IconMode)
        self.gallery.setResizeMode(QListView.Adjust)
        self.gallery.setMovement(QListView.Static)
        self.gallery.setUniformItemSizes(True)
        self.gallery.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.gallery.setMouseTracking(True)
        self.gallery.setModel(self.proxy)
        self.gallery_delegate = GalleryDelegate(self.library)
        self.gallery_delegate.size = self.thumb_size.value()
        self.gallery.setItemDelegate(self.gallery_delegate)
        self.gallery.setContextMenuPolicy(Qt.CustomContextMenu)
        self.gallery_stack = QStackedWidget()
        empty = QLabel("Noch keine Fotos.\n\nZiehe RAW-Dateien oder Ordner hierher,\n"
                       "öffne einen Ordner (Strg+Umschalt+O) oder importiere eine Speicherkarte (Strg+I).")
        empty.setAlignment(Qt.AlignCenter)
        empty.setObjectName("dim")
        self.gallery_stack.addWidget(empty)
        self.gallery_stack.addWidget(self.gallery)
        lay.addWidget(self.gallery_stack, 1)
        return page

    def _build_edit_page(self):
        split = QSplitter()
        # -- left: preview + filmstrip
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(0)
        viewbar = QWidget()
        viewbar.setObjectName("viewbar")
        bar = QHBoxLayout(viewbar)
        bar.setContentsMargins(8, 4, 8, 4)
        self.btn_detail = QPushButton("🔍 100 %")
        self.btn_detail.setCheckable(True)
        self.btn_detail.setToolTip("100 %-Ansicht (Z) – im ganzen Bild klicken wählt die Stelle")
        self.btn_before = QPushButton("Vorher")
        self.btn_before.setToolTip("Gedrückt halten (oder Taste B) zeigt das Original")
        self.btn_compare = QPushButton("◫ Nebeneinander")
        self.btn_compare.setCheckable(True)
        self.btn_compare.setToolTip("Vorher und Nachher nebeneinander")
        self.btn_split = QPushButton("◧ Geteilt")
        self.btn_split.setCheckable(True)
        self.btn_split.setToolTip("Vorher/Nachher in einem Bild, Trennlinie verschiebbar (Y)")
        self.btn_crop = QPushButton("⛶ Zuschneiden")
        self.btn_crop.setCheckable(True)
        self.btn_pipette = QPushButton("⊙ Pipette")
        self.btn_pipette.setCheckable(True)
        self.btn_pipette.setToolTip("Klicke auf etwas Neutralgraues/Weißes, um den Weißabgleich zu setzen (W)")
        for b in (self.btn_detail, self.btn_before, self.btn_compare, self.btn_split, self.btn_crop, self.btn_pipette):
            bar.addWidget(b)
        bar.addStretch(1)
        self.photo_title = QLabel()
        self.photo_title.setObjectName("dim")
        bar.addWidget(self.photo_title)
        views = QHBoxLayout()
        views.setSpacing(2)
        self.view_before = ImageView()
        self.view_before.label = "Vorher"
        self.view_before.hide()
        self.view = ImageView()
        self.view.set_text("Wähle ein Foto in der Galerie aus.")
        views.addWidget(self.view_before, 1)
        views.addWidget(self.view, 1)
        ll.addLayout(views, 1)
        self.preview_status = QLabel(" ")
        self.preview_status.setObjectName("dim")
        bar.insertWidget(bar.count() - 1, self.preview_status)
        ll.addWidget(viewbar)
        self.strip = QListView()
        self.strip.setViewMode(QListView.IconMode)
        self.strip.setFlow(QListView.LeftToRight)
        self.strip.setWrapping(False)
        self.strip.setMovement(QListView.Static)
        self.strip.setUniformItemSizes(True)
        self.strip.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.strip.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.strip.setFixedHeight(112)
        self.strip.setObjectName("strip")
        self.strip.setModel(self.proxy)
        self.strip.setItemDelegate(GalleryDelegate(self.library, compact=True))
        self.strip.setContextMenuPolicy(Qt.CustomContextMenu)
        ll.addWidget(self.strip)
        self.left_panel = self._build_left_panel()
        split.addWidget(self.left_panel)
        split.addWidget(left)
        split.addWidget(self._build_panel())
        split.setStretchFactor(1, 1)
        split.setCollapsible(1, False)
        split.setSizes([230, 1100, 400])
        show_left = str(self.qs.value("left_panel", "true")).lower() == "true"
        self.left_panel.setVisible(show_left)
        self.a_left.setChecked(show_left)
        return split

    def _build_left_panel(self):
        """Lightroom-like left panel: snapshots and history."""
        panel = QFrame()
        panel.setObjectName("panel")
        panel.setMinimumWidth(190)
        panel.setMaximumWidth(320)
        pl = QVBoxLayout(panel)
        pl.setContentsMargins(0, 0, 0, 6)
        pl.setSpacing(0)
        sec = Section("Schnappschüsse")
        self.snap_list = QListWidget()
        self.snap_list.setToolTip("Klick: Stand wiederherstellen · Doppelklick: umbenennen")
        self.snap_list.setMinimumHeight(70)
        self.snap_list.setMaximumHeight(160)
        sec.add(self.snap_list)
        row = QHBoxLayout()
        self.btn_snap_add = QPushButton("＋ Neu")
        self.btn_snap_add.setToolTip("Aktuellen Stand als Schnappschuss speichern (Strg+N)")
        self.btn_snap_del = QPushButton("− Löschen")
        row.addWidget(self.btn_snap_add)
        row.addWidget(self.btn_snap_del)
        sec.add_layout(row)
        pl.addWidget(sec)
        sec = Section("Verlauf")
        self.hist_list = QListWidget()
        self.hist_list.setToolTip("Klick auf einen Schritt stellt diesen Stand wieder her.\n"
                                  "Eine neue Änderung danach verwirft die späteren Schritte.")
        sec.add(self.hist_list)
        self.btn_hist_clear = QPushButton("Verlauf leeren")
        self.btn_hist_clear.setObjectName("flat")
        sec.add(self.btn_hist_clear)
        sec.body_layout.setStretch(0, 1)
        sec.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)
        pl.addWidget(sec, 1)
        return panel

    def _build_panel(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(380)
        scroll.setMaximumWidth(480)
        panel = QFrame()
        panel.setObjectName("panel")
        pl = QVBoxLayout(panel)
        pl.setContentsMargins(0, 0, 0, 10)
        pl.setSpacing(0)

        top = QWidget()
        tl = QVBoxLayout(top)
        tl.setContentsMargins(10, 10, 10, 8)
        tl.setSpacing(4)
        self.histogram = Histogram()
        tl.addWidget(self.histogram)
        self.info_label = QLabel("–")
        self.info_label.setObjectName("meta")
        self.info_label.setWordWrap(True)
        self.info_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        tl.addWidget(self.info_label)
        pl.addWidget(top)

        pct = lambda v: f"{v * 100:.0f} %"  # noqa: E731
        sec = Section("Automatik")
        self.btn_auto = QPushButton("✨  Automatisch optimieren")
        self.btn_auto.setObjectName("accent")
        self.btn_auto.setToolTip("Erkennt die Art des Fotos (Landschaft, Porträt, Nacht, Gegenlicht …) und wendet "
                                 "die empfohlenen Korrekturen mit einem Klick an (Taste A)")
        sec.add(self.btn_auto)
        self.s_auto_amount = sec.add(ValueSlider("Stärke", 0, 1, 1.0, 0.01, pct,
                                                 "Wie stark die Auto-Optimierung eingreift (0–100 %); "
                                                 "gilt auch für die Stapelverarbeitung"))
        self.s_auto_amount.setValue(min(max(float(self.qs.value("auto_amount", 1.0)), 0.0), 1.0))
        self.auto_label = QLabel("Analysiert Szene, Belichtung, Rauschen, Farbstich, Himmel, Motiv und Gesichter.")
        self.auto_label.setObjectName("dim")
        self.auto_label.setWordWrap(True)
        sec.add(self.auto_label)
        self.auto_list = QListWidget()
        self.auto_list.setWordWrap(True)
        self.auto_list.setMinimumHeight(150)
        self.auto_list.setMaximumHeight(240)
        self.auto_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.auto_list.setToolTip("Häkchen entfernen, um eine einzelne Empfehlung zurückzunehmen")
        self.auto_list.hide()
        sec.add(self.auto_list)
        pl.addWidget(sec)

        sec = Section("Grundeinstellungen")
        t = QLabel("WEISSABGLEICH")
        t.setObjectName("sub")
        sec.add(t)
        self.s_temp = sec.add(ValueSlider("Temperatur", -100, 100, 0, 1, lambda v: f"{v:+.0f}",
                                          "Negativ = kühler (blauer), positiv = wärmer"))
        self.s_tint = sec.add(ValueSlider("Tönung", -100, 100, 0, 1, lambda v: f"{v:+.0f}",
                                          "Negativ = grüner, positiv = magenta"))
        row = QHBoxLayout()
        self.btn_pipette2 = QPushButton("⊙ Pipette")
        self.btn_pipette2.clicked.connect(lambda: self.btn_pipette.toggle())
        self.btn_wb_reset = QPushButton("Wie Aufnahme")
        row.addWidget(self.btn_pipette2)
        row.addWidget(self.btn_wb_reset)
        sec.add_layout(row)
        t = QLabel("TON & PRÄSENZ")
        t.setObjectName("sub")
        sec.add(t)
        self.s_exposure = sec.add(ValueSlider("Belichtung", -3, 3, 0, 0.05, lambda v: f"{v:+.2f} EV"))
        self.cb_enhance = sec.add(QCheckBox("KI-Farben && Kontrast"))
        self.s_enhance = sec.add(ValueSlider("KI-Stärke", 0, 1, 0.6, 0.01, pct,
                                             "Stärke des automatisch berechneten Looks"))
        self.s_local = sec.add(ValueSlider("Klarheit", 0, 1, 0.2, 0.01, pct, "Lokaler Kontrast"))
        self.s_vibrance = sec.add(ValueSlider("Dynamik", -1, 1, 0.15, 0.01, lambda v: f"{v * 100:+.0f}",
                                              "Verstärkt blasse Farben, schont Hauttöne"))
        self.s_saturation = sec.add(ValueSlider("Sättigung", -1, 1, 0, 0.01, lambda v: f"{v * 100:+.0f}",
                                                "-100 = Schwarzweiß"))
        pl.addWidget(sec)

        sec = Section("Gradationskurve", expanded=False)
        self.curve = sec.add(CurveEditor())
        row = QHBoxLayout()
        hint = QLabel("Klicken: Punkt · Ziehen: ändern · Rechtsklick: löschen")
        hint.setObjectName("dim")
        hint.setWordWrap(True)
        self.btn_curve_reset = QPushButton("Linear")
        row.addWidget(hint, 1)
        row.addWidget(self.btn_curve_reset)
        sec.add_layout(row)
        pl.addWidget(sec)

        sec = Section("Details · KI-Entrauschen")
        self.btn_denoise = sec.add(QPushButton("✦  KI-Entrauschen"))
        self.btn_denoise.setObjectName("accent")
        self.btn_denoise.setToolTip("Misst das Rauschen und schaltet das KI-Entrauschen mit passender Stärke ein (D).\n"
                                    "Sind mehrere Fotos markiert, gilt es für alle markierten.")
        self.cb_denoise = sec.add(QCheckBox("aktiv"))
        t = QLabel("RAUSCHREDUZIERUNG")
        t.setObjectName("sub")
        sec.add(t)
        self.s_denoise = sec.add(ValueSlider("Luminanz", 0, 1, 1.0, 0.01, pct,
                                             "Entfernt Helligkeitsrauschen (Körnigkeit)"))
        self.s_dn_color = sec.add(ValueSlider("Farbe", 0, 1, 1.0, 0.01, pct,
                                              "Entfernt Farbrauschen (bunte Flecken) – getrennt vom Helligkeitsrauschen"))
        self.s_dn_detail = sec.add(ValueSlider("Details", 0, 1, 0.2, 0.01, pct,
                                               "Holt feine Strukturen (Haare, Laub, Stoff) zurück; flache Flächen "
                                               "wie Himmel bleiben glatt"))
        self.s_dn_masked = sec.add(ValueSlider("Himmel/Motiv", 0, 1, 0.0, 0.01, pct,
                                               "Maskenbasiert: Himmel und Hintergrund stärker entrauschen, "
                                               "das Motiv (Person, Hauptobjekt) schonender"))
        self.s_raw_dn = sec.add(ValueSlider("RAW-Vorentrauschen", 0, 1, 0.0, 0.01, pct,
                                            "Glättet die Sensordaten vor dem Demosaicing. Mit dem KI-Modell meist "
                                            "nicht nötig (gemessen leicht schlechter); hilft ohne KI-Modell und bei "
                                            "ausgeschaltetem KI-Entrauschen."))
        hint = QLabel("Die Gesamtansicht zeigt eine schnelle Näherung – die KI rechnet in der 100 %-Ansicht "
                      "und beim Export.")
        hint.setObjectName("dim")
        hint.setWordWrap(True)
        sec.add(hint)
        t = QLabel("SCHÄRFEN & KORN")
        t.setObjectName("sub")
        sec.add(t)
        self.s_sharpen = sec.add(ValueSlider("Schärfen", 0, 1, 0.0, 0.01, pct,
                                             "Kantenbetontes Nachschärfen – schärft kein Rauschen in glatten Flächen"))
        self.s_grain = sec.add(ValueSlider("Korn", 0, 1, 0.0, 0.01, pct,
                                           "Feines Filmkorn, wirkt nach starkem Entrauschen natürlicher"))
        pl.addWidget(sec)

        sec = Section("Masken · Himmel && Motiv", expanded=False)
        row = QHBoxLayout()
        row.addWidget(QLabel("Maske zeigen"))
        self.mask_view = QComboBox()
        self.mask_view.addItem("aus", "")
        self.mask_view.addItem("Himmel (rot markiert)", "sky")
        self.mask_view.addItem("Motiv (grün markiert)", "subject")
        row.addWidget(self.mask_view, 1)
        sec.add_layout(row)
        t = QLabel("Himmel")
        t.setObjectName("dim")
        sec.add(t)
        self.s_sky_exp = sec.add(ValueSlider("Belichtung", -2, 2, 0, 0.05, lambda v: f"{v:+.2f} EV",
                                             "Himmel abdunkeln (−) oder aufhellen (+)"))
        self.s_sky_sat = sec.add(ValueSlider("Sättigung", -1, 1, 0, 0.01, lambda v: f"{v * 100:+.0f}"))
        self.s_sky_temp = sec.add(ValueSlider("Temperatur", -100, 100, 0, 1, lambda v: f"{v:+.0f}"))
        t = QLabel("Motiv (Hauptobjekt / Person)")
        t.setObjectName("dim")
        sec.add(t)
        self.s_sub_exp = sec.add(ValueSlider("Belichtung", -2, 2, 0, 0.05, lambda v: f"{v:+.2f} EV",
                                             "Motiv aufhellen, z. B. bei Gegenlicht"))
        self.s_sub_clar = sec.add(ValueSlider("Klarheit", 0, 1, 0, 0.01, lambda v: f"{v * 100:.0f} %"))
        self.s_sub_sat = sec.add(ValueSlider("Sättigung", -1, 1, 0, 0.01, lambda v: f"{v * 100:+.0f}"))
        pl.addWidget(sec)

        sec = Section("Objektivkorrekturen")
        self.lens_label = QLabel("–")
        self.lens_label.setWordWrap(True)
        self.lens_label.setObjectName("dim")
        sec.add(self.lens_label)
        self.cb_lens = sec.add(QCheckBox("Automatische Korrektur"))
        self.s_dist = sec.add(ValueSlider("Verzeichnung", 0, 1.5, 1.0, 0.01, pct))
        self.s_vig = sec.add(ValueSlider("Vignettierung", 0, 1.5, 1.0, 0.01, pct))
        self.cb_ca = sec.add(QCheckBox("Farbsäume (CA) entfernen"))
        self.cb_autoscale = sec.add(QCheckBox("Ränder automatisch beschneiden"))
        pl.addWidget(sec)

        sec = Section("Freistellen && Drehen")
        row = QHBoxLayout()
        self.btn_rot_l = QPushButton("⟲ 90°")
        self.btn_rot_r = QPushButton("⟳ 90°")
        row.addWidget(self.btn_rot_l)
        row.addWidget(self.btn_rot_r)
        sec.add_layout(row)
        self.s_angle = sec.add(ValueSlider("Begradigen", -45, 45, 0, 0.1, lambda v: f"{v:+.1f}°"))
        self.btn_auto_angle = sec.add(QPushButton("⟂ Automatisch begradigen (Horizont/Kanten)"))
        row = QHBoxLayout()
        self.aspect = QComboBox()
        self.aspect.addItems(list(ASPECTS))
        self.btn_crop2 = QPushButton("⛶ Zuschneiden")
        self.btn_crop2.clicked.connect(lambda: self.btn_crop.toggle())
        self.btn_crop_reset = QPushButton("Zurücksetzen")
        row.addWidget(self.aspect, 1)
        row.addWidget(self.btn_crop2)
        row.addWidget(self.btn_crop_reset)
        sec.add_layout(row)
        pl.addWidget(sec)

        sec = Section("Presets", expanded=False)
        row = QHBoxLayout()
        self.preset_combo = QComboBox()
        self.preset_combo.setToolTip("Preset auf dieses Foto anwenden")
        self.btn_preset_save = QPushButton("💾")
        self.btn_preset_save.setToolTip("Aktuelle Einstellungen als Preset speichern")
        self.btn_preset_del = QPushButton("🗑")
        self.btn_preset_del.setToolTip("Eigenes Preset löschen")
        for b in (self.btn_preset_save, self.btn_preset_del):
            b.setFixedWidth(40)
        row.addWidget(self.preset_combo, 1)
        row.addWidget(self.btn_preset_save)
        row.addWidget(self.btn_preset_del)
        sec.add_layout(row)
        pl.addWidget(sec)
        self._fill_preset_combo()

        row = QHBoxLayout()
        self.btn_reset_all = QPushButton("Standard")
        self.btn_copy = QPushButton("Kopieren")
        self.btn_paste = QPushButton("Einfügen")
        self.btn_apply_sel = QPushButton("Auf Auswahl …")
        self.btn_apply_sel.setToolTip("Einstellungen dieses Fotos auf alle in der Filmleiste markierten Fotos übertragen")
        for b in (self.btn_reset_all, self.btn_copy, self.btn_paste, self.btn_apply_sel):
            row.addWidget(b)
        row.setContentsMargins(10, 8, 10, 0)
        pl.addLayout(row)
        pl.addStretch(1)
        scroll.setWidget(panel)
        return scroll

    def _connect(self):
        # gallery
        self.gallery.doubleClicked.connect(lambda idx: self._open_index(idx, edit=True))
        self.gallery.activated.connect(lambda idx: self._open_index(idx, edit=True))
        self.gallery.customContextMenuRequested.connect(lambda pos: self._context_menu(self.gallery, pos))
        self.strip.customContextMenuRequested.connect(lambda pos: self._context_menu(self.strip, pos))
        self.strip.clicked.connect(lambda idx: self._open_index(idx))
        self.gallery.selectionModel().currentChanged.connect(self._gallery_current)
        self.search.textChanged.connect(lambda t: self._set_filter(text=t))
        self.f_rating.currentIndexChanged.connect(lambda _: self._set_filter(min_rating=self.f_rating.currentData()))
        self.f_rejected.toggled.connect(lambda v: self._set_filter(show_rejected=v))
        self.f_best.toggled.connect(lambda v: self._set_filter(best_of_series=v))
        self.btn_series.clicked.connect(self.find_series)
        self.f_sort.currentIndexChanged.connect(lambda _: self._set_filter(sort_key=self.f_sort.currentData()))
        self.thumb_size.valueChanged.connect(self._thumb_size)
        self.library.itemsAdded.connect(lambda _: self._update_count())
        self.proxy.layoutChanged.connect(self._update_count)
        self.proxy.modelReset.connect(self._update_count)

        # preview
        self.engine.rendered.connect(self._on_rendered)
        self.engine.status.connect(self.preview_status.setText)
        self.engine.failed.connect(self._on_preview_failed)
        self.engine.loaded.connect(self._on_preview_loaded)
        self.view.clicked.connect(self._view_clicked)
        self.view.picked.connect(self._picked)
        self.view.cropChanged.connect(self._crop_changed)
        self.btn_detail.toggled.connect(self._detail_toggled)
        self.btn_before.pressed.connect(lambda: self._show_before(True))
        self.btn_before.released.connect(lambda: self._show_before(False))
        self.btn_compare.toggled.connect(self._compare_toggled)
        self.btn_split.toggled.connect(self._split_toggled)
        self.s_auto_amount.valueChanged.connect(self._auto_amount_changed)
        self.s_auto_amount.committed.connect(self._auto_amount_committed)
        self.hist_list.itemClicked.connect(self._hist_clicked)
        self.btn_hist_clear.clicked.connect(self._hist_clear)
        self.snap_list.itemClicked.connect(self._snap_clicked)
        self.snap_list.itemDoubleClicked.connect(self._snap_rename)
        self.btn_snap_add.clicked.connect(self.create_snapshot)
        self.btn_snap_del.clicked.connect(self._snap_delete)
        self.btn_crop.toggled.connect(self._crop_mode)
        self.btn_pipette.toggled.connect(self._pipette_mode)

        # edit controls
        for s in (self.s_denoise, self.s_dn_color, self.s_dn_detail, self.s_dn_masked, self.s_raw_dn,
                  self.s_sharpen, self.s_grain, self.s_temp, self.s_tint, self.s_exposure, self.s_enhance, self.s_local,
                  self.s_vibrance, self.s_saturation, self.s_dist, self.s_vig, self.s_angle, self.s_sky_exp,
                  self.s_sky_sat, self.s_sky_temp, self.s_sub_exp, self.s_sub_clar, self.s_sub_sat):
            s.valueChanged.connect(self._on_edit)
            s.committed.connect(self._commit)
        for c in (self.cb_denoise, self.cb_enhance, self.cb_lens, self.cb_ca, self.cb_autoscale):
            c.toggled.connect(self._on_edit)
            c.toggled.connect(self._commit)
        self.btn_wb_reset.clicked.connect(lambda: self._set_fields(wb_temp=0.0, wb_tint=0.0))
        self.curve.changed.connect(self._curve_changed)
        self.curve.committed.connect(self._commit)
        self.btn_curve_reset.clicked.connect(self.curve.reset)
        self.mask_view.currentIndexChanged.connect(lambda _: self.engine.set_mask_overlay(self.mask_view.currentData()))
        self.btn_auto_angle.clicked.connect(self.auto_straighten)
        self.btn_auto.clicked.connect(self.auto_optimize)
        self.btn_denoise.clicked.connect(self.denoise_request)
        self.auto_list.itemChanged.connect(self._auto_item_changed)
        self.engine.analyzed.connect(self._on_analyzed)
        self.btn_rot_l.clicked.connect(lambda: self._rotate(-1))
        self.btn_rot_r.clicked.connect(lambda: self._rotate(1))
        self.btn_crop_reset.clicked.connect(lambda: self._set_fields(crop=None, angle=0.0, crop_aspect="Frei"))
        self.aspect.currentTextChanged.connect(self._aspect_changed)
        self.preset_combo.activated.connect(lambda _: self.apply_preset(self.preset_combo.currentText()))
        self.btn_preset_save.clicked.connect(self.save_preset)
        self.btn_preset_del.clicked.connect(self.delete_preset)
        self.btn_reset_all.clicked.connect(self.reset_settings)
        self.btn_copy.clicked.connect(self.copy_settings)
        self.btn_paste.clicked.connect(self.paste_settings)
        self.btn_apply_sel.clicked.connect(self.apply_to_selection)

        # jobs
        self.jobs.started.connect(self._job_started)
        self.jobs.progress.connect(self._job_progress)
        self.jobs.finished.connect(self._job_finished)
        self.jobs.idle.connect(self._jobs_idle)
        self.job_cancel.clicked.connect(self.jobs.cancel_all)
        self.cardsFound.connect(self._on_cards)
        self.notice.accepted.connect(self.import_card)
        self.externalPaths.connect(self._external_paths)

    # ================================================================ pages
    def _show_page(self, name: str):
        edit = name == "edit"
        if edit and self.current is None:
            idx = self.gallery.currentIndex()
            if not idx.isValid() and self.proxy.rowCount() > 0:
                idx = self.proxy.index(0, 0)
            if idx.isValid():
                self._open_index(idx)
        self.pages.setCurrentIndex(1 if edit else 0)
        self.tab_gallery.setChecked(not edit)
        self.tab_edit.setChecked(edit)
        for a in (self.a_prev, self.a_next, self.a_detail, self.a_crop, self.a_pipette, self.a_undo, self.a_redo):
            a.setEnabled(edit)
        if edit:
            self.view.setFocus()
            self._sync_strip()
        else:
            if self.btn_crop.isChecked():
                self.btn_crop.setChecked(False)
            if self.current is not None:
                src = self._proxy_index_of(self.current)
                if src is not None:
                    self.gallery.setCurrentIndex(src)
                    self.gallery.scrollTo(src)
            self.gallery.setFocus()

    def _toggle_fullscreen(self):
        self.showNormal() if self.isFullScreen() else self.showFullScreen()

    def _proxy_index_of(self, item):
        try:
            row = self.library.items.index(item)
        except ValueError:
            return None
        idx = self.proxy.mapFromSource(self.model.index(row))
        return idx if idx.isValid() else None

    def _sync_strip(self):
        if self.current is None:
            return
        idx = self._proxy_index_of(self.current)
        if idx is not None:
            self.strip.selectionModel().setCurrentIndex(idx, QItemSelectionModel.NoUpdate)
            if not self.strip.selectionModel().isSelected(idx):
                self.strip.selectionModel().select(idx, QItemSelectionModel.ClearAndSelect)
            self.strip.scrollTo(idx, QAbstractItemView.PositionAtCenter)

    def _gallery_current(self, cur, _prev):
        item = cur.data(ItemRole) if cur.isValid() else None
        if item is not None and self.pages.currentIndex() == 0:
            self._update_info(item)

    def _set_filter(self, **kw):
        self.proxy.set_filter(**kw)
        self.qs.setValue("filter", {"min_rating": self.proxy.min_rating, "show_rejected": self.proxy.show_rejected,
                                    "sort_key": self.proxy.sort_key})
        self._update_count()

    def _apply_filter_settings(self):
        f = self.qs.value("filter") or {}
        if isinstance(f, dict):
            mr = int(f.get("min_rating", 0) or 0)
            self.f_rating.setCurrentIndex(max(0, min(5, mr)))
            self.f_rejected.setChecked(str(f.get("show_rejected", True)).lower() in ("true", "1"))
            i = self.f_sort.findData(f.get("sort_key", "name"))
            self.f_sort.setCurrentIndex(max(0, i))

    def _thumb_size(self, v):
        self.gallery_delegate.size = v
        self.qs.setValue("thumb_size", v)
        self.gallery.doItemsLayout()

    def _update_count(self):
        n, total = self.proxy.rowCount(), len(self.library.items)
        self.count_label.setText(f"{n} von {total} Fotos" if n != total else f"{total} Fotos")
        self.gallery_stack.setCurrentIndex(1 if total else 0)

    # ================================================================ files
    def open_files(self):
        exts = " ".join(f"*{e}" for e in sorted(SUPPORTED_EXTENSIONS))
        raw = " ".join(f"*{e}" for e in sorted(RAW_EXTENSIONS))
        paths, _ = QFileDialog.getOpenFileNames(self, "Fotos öffnen", self.qs.value("last_dir", ""),
                                                f"Sony RAW (*.arw);;Canon RAW (*.cr3 *.cr2);;Alle RAW-Formate ({raw});;"
                                                f"Alle unterstützten ({exts});;Alle Dateien (*)")
        if paths:
            self.qs.setValue("last_dir", str(Path(paths[0]).parent))
            self.add_paths(paths)

    def open_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Ordner öffnen", self.qs.value("last_dir", ""))
        if d:
            self.qs.setValue("last_dir", d)
            self.add_paths([d])

    def add_paths(self, paths, select_first=True):
        paths = [str(p) for p in paths if p]
        new = self.library.add_paths(paths)
        for p in paths:
            if p not in self.sources:
                self.sources.append(p)
            if Path(p).is_dir():
                self._remember_recent(p)
                if self.app_cfg["watch_folders"] and p not in self.watcher.directories():
                    self.watcher.addPath(p)
        if new and select_first and self.current is None:
            idx = self._proxy_index_of(new[0])
            if idx is not None:
                self.gallery.setCurrentIndex(idx)
        if new and self.app_cfg.get("auto_new"):
            fresh = [i for i in new if not i.state.edited]
            if fresh:
                self._auto_items(fresh)
        if not new and paths:
            supported = any(Path(p).is_dir() or is_supported(p) for p in paths)
            if not supported:
                self.statusBar().showMessage("Keine unterstützten Fotos gefunden.", 5000)
        return new

    def _external_paths(self, paths):
        if not paths:  # settings of the current photo changed in the background
            if self.current is not None:
                self._ui_from_settings(self.current.state.settings)
                self.engine.set_settings(self.current.state.settings)
                if self.hist.push(self.current.state.settings, self._bg_label or None):
                    self._history_changed()
                self._bg_label = ""
            return
        new = self.add_paths(paths, select_first=False)
        self.showNormal()
        self.raise_()
        self.activateWindow()
        if len(new) == 1 or (new and len(paths) == 1 and Path(paths[0]).is_file()):
            idx = self._proxy_index_of(new[0])
            if idx is not None:
                self._open_index(idx, edit=True)

    def _remember_recent(self, folder):
        rec = [r for r in (self.qs.value("recent") or []) if r != folder]
        if isinstance(rec, str):
            rec = [rec]
        self.qs.setValue("recent", ([folder] + rec)[:12])

    def _fill_recent(self):
        self.recent_menu.clear()
        rec = self.qs.value("recent") or []
        if isinstance(rec, str):
            rec = [rec]
        for r in rec:
            a = self.recent_menu.addAction(r)
            a.setEnabled(Path(r).is_dir())
            a.triggered.connect(lambda _=False, r=r: self.add_paths([r]))
        if not rec:
            self.recent_menu.addAction("(leer)").setEnabled(False)
        else:
            self.recent_menu.addSeparator()
            self.recent_menu.addAction("Liste leeren", lambda: self.qs.setValue("recent", []))

    def _restore_session(self):
        if not self.app_cfg["restore_session"]:
            return
        src = self.qs.value("session_sources") or []
        if isinstance(src, str):
            src = [src]
        src = [s for s in src if Path(s).exists()]
        if src:
            self.add_paths(src)
            self.statusBar().showMessage(f"Letzte Sitzung wiederhergestellt ({len(self.library.items)} Fotos)", 5000)

    def _rescan_folders(self):
        """Folder watch: add new photos once their size is stable."""
        for d in list(self.watcher.directories()):
            try:
                files = [f for f in Path(d).iterdir() if f.is_file() and is_supported(f)]
            except OSError:
                continue
            for f in files:
                if self.library.find(f) is not None:
                    continue
                try:
                    size = f.stat().st_size
                except OSError:
                    continue
                if self._pending_new.get(str(f)) == size and size > 0:
                    self._pending_new.pop(str(f), None)
                    if self.library.add_paths([f]):
                        self.statusBar().showMessage(f"Neues Foto: {f.name}", 4000)
                else:
                    self._pending_new[str(f)] = size
                    self.rescan_timer.start()

    def remove_selected(self):
        items = self._selected_items()
        if not items:
            return
        if self.current in items:
            self._set_current(None)
        self.library.remove(items)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.add_paths([u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()])

    # ================================================================ selection
    def _selected_items(self) -> list[PhotoItem]:
        view = self.gallery if self.pages.currentIndex() == 0 else self.strip
        items = [i.data(ItemRole) for i in view.selectionModel().selectedIndexes()]
        items = [i for i in items if i is not None]
        if not items and self.current is not None:
            items = [self.current]
        return items

    def _open_index(self, idx, edit=False):
        item = idx.data(ItemRole) if idx.isValid() else None
        if item is None:
            return
        self._set_current(item)
        if edit:
            self._show_page("edit")

    def _step(self, d):
        if self.proxy.rowCount() == 0:
            return
        idx = self._proxy_index_of(self.current) if self.current else None
        row = (idx.row() + d) if idx is not None else 0
        row = max(0, min(self.proxy.rowCount() - 1, row))
        new = self.proxy.index(row, 0)
        self._open_index(new)
        self.strip.selectionModel().select(new, QItemSelectionModel.ClearAndSelect)

    def _set_current(self, item: PhotoItem | None):
        if item is self.current:
            return
        self._flush_save()
        if self.btn_crop.isChecked():
            self.btn_crop.setChecked(False)
        if self.btn_pipette.isChecked():
            self.btn_pipette.setChecked(False)
        self.current = item
        self.hist = History()
        self._last_result = None
        self._auto = None
        self.auto_list.clear()
        self.auto_list.hide()
        self.auto_label.setText("Analysiert Szene, Belichtung, Rauschen, Farbstich, Himmel, Motiv und Gesichter.")
        if item is None:
            self._fill_history()
            self._fill_snapshots()
            self.engine.open(None, Settings())
            self.view.set_text("Wähle ein Foto in der Galerie aus.")
            self.view_before.set_image(None)
            self.photo_title.setText("")
            return
        self._load_history(item)
        self._ui_from_settings(item.state.settings)
        self.view.set_text(f"Lade {item.name} …")
        self.view_before.set_image(None)
        self.photo_title.setText(f"{item.name}  ·  {self._rating_text(item)}")
        self.engine.mode = "detail" if self.btn_detail.isChecked() else "whole"
        self.engine.crop_edit = False
        self.engine.open(item.path, item.state.settings)
        self._update_info(item)
        self._sync_strip()

    @staticmethod
    def _rating_text(item):
        r = item.state.rating
        return "✖ abgelehnt" if r < 0 else ("★" * r if r else "nicht bewertet")

    def _update_info(self, item: PhotoItem):
        info = item.info or self.processor.info(item.path)
        item.info = info
        lines = [f"<b>{item.name}</b>"]
        if info.camera:
            lines.append(info.camera)
        if info.lens:
            lines.append(info.lens)
        if info.exposure_text():
            lines.append(info.exposure_text())
        if info.date:
            lines.append(info.date.strftime("%d.%m.%Y  %H:%M:%S"))
        self.info_label.setText("<br>".join(lines))
        lens = self.processor.lens_for(item.path)
        if lens is None:
            self.lens_label.setText("Kein Objektivprofil gefunden" + (f" für „{info.lens}“." if info.lens else "."))
        else:
            self.lens_label.setText(f"<b>{lens.name}</b><br>{lens.source}: {lens.describe()}")

    # ================================================================ preview
    def _on_preview_loaded(self, path):
        if self.current and self.current.path == path:
            self.preview_status.setText("Vorschau bereit" + (" – KI-Entrauschen läuft …"
                                                             if self.current.state.settings.denoise else ""))

    def _on_preview_failed(self, msg):
        self.view.set_text(f"⚠ {msg}")
        if self.current:
            self.current.error = msg
            self.library.itemChanged.emit(self.current)

    def _on_rendered(self, res):
        if res.get("waiting"):
            self.view.set_text("100 %-Ansicht wird vorbereitet …")
            return
        self._last_result = res
        self.histogram.set_data(res["hist"], res["clip"])
        self.curve.set_histogram(res["hist"])
        self._refresh_views()

    def _refresh_views(self):
        res = self._last_result
        if res is None:
            return
        crop_edit = res.get("crop_edit", False)
        if self.view.mode == "crop" and not crop_edit:
            return  # wait for the uncropped render
        after = res["before"] if self._showing_before else res["after"]
        self.view.label = "Vorher" if self._showing_before else ""
        self.view.set_image(after, None)   # no box marking the 100 % window – it only distracted
        split = self.btn_split.isChecked() and not self._showing_before
        self.view.set_split(res["before"] if split else None)
        if self.btn_compare.isChecked():
            self.view_before.set_image(res["before"])

    def _show_before(self, on):
        self._showing_before = on
        self._refresh_views()

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_B and not e.isAutoRepeat() and self.pages.currentIndex() == 1:
            self._show_before(True)
            return
        super().keyPressEvent(e)

    def keyReleaseEvent(self, e):
        if e.key() == Qt.Key_B and not e.isAutoRepeat() and self._showing_before:
            self._show_before(False)
            return
        super().keyReleaseEvent(e)

    def _toggle_detail(self):
        self.btn_detail.toggle()

    def _detail_toggled(self, on):
        if on and self.btn_crop.isChecked():
            self.btn_crop.setChecked(False)
        self.engine.set_mode("detail" if on else "whole")
        if on:
            self.view.set_text("100 %-Ansicht wird vorbereitet …")

    def _view_clicked(self, x, y):
        if self.engine.mode == "whole":
            self.engine.detail_center = (x, y)
            self.btn_detail.setChecked(True)
        else:
            rel = (self._last_result or {}).get("win_rel")
            if rel:  # recentre on the clicked point
                cx, cy = self.engine.detail_center
                self.engine.set_detail_center(cx + (x - 0.5) * rel[0], cy + (y - 0.5) * rel[1])

    def _crop_mode(self, on):
        if self.current is None:
            if on:
                self.btn_crop.setChecked(False)
            return
        self.btn_crop2.setChecked(on)
        if on:
            if self.btn_detail.isChecked():
                self.btn_detail.setChecked(False)
            if self.btn_pipette.isChecked():
                self.btn_pipette.setChecked(False)
            s = self.current.state.settings
            self.view.crop = s.crop or (0.0, 0.0, 1.0, 1.0)
            self.view.set_aspect(s.crop_aspect)
            self.view.set_mode("crop")
            self.engine.crop_edit = True
            self.preview_status.setText("Rahmen aufziehen, verschieben oder an den Ecken ändern. "
                                        "Erneut „Zuschneiden“ (C) zum Übernehmen.")
        else:
            self.view.set_mode("normal")
            self.engine.crop_edit = False
            self.preview_status.setText(" ")
        self.engine.request()

    def _crop_changed(self, rect):
        if rect and rect[2] > 0.995 and rect[3] > 0.995:
            rect = None
        self._set_fields(crop=tuple(rect) if rect else None)

    def _aspect_changed(self, name):
        if self._loading_ui or self.current is None:
            return
        s = self.current.state.settings
        size = self.engine.small.shape[:2] if self.engine.small is not None else (2, 3)
        h, w = size if s.rotate90 % 2 == 0 else size[::-1]
        crop = s.crop
        if name != "Frei":
            crop = aspect_crop(name, w, h, s.crop)
        self.view.set_aspect(name)
        self.view.crop = crop or (0, 0, 1, 1)
        self._set_fields(crop_aspect=name, crop=crop)

    def _pipette_mode(self, on):
        if on and self.btn_crop.isChecked():
            self.btn_crop.setChecked(False)
        self.btn_pipette2.setChecked(on)
        self.view.set_mode("pipette" if on else "normal")
        if on:
            self.preview_status.setText("Pipette: auf eine neutral graue oder weiße Stelle klicken.")

    def _picked(self, x, y):
        rgb = self.engine.sample_neutral(x, y)
        self.btn_pipette.setChecked(False)
        if rgb is None or self.current is None:
            return
        s = self.current.state.settings
        t, ti = wb_from_neutral(rgb, s.wb_temp, s.wb_tint)
        self._set_fields(wb_temp=round(t), wb_tint=round(ti))
        self.preview_status.setText(f"Weißabgleich gesetzt: Temperatur {t:+.0f}, Tönung {ti:+.0f}")

    def _rotate(self, d):
        if self.current is None:
            return
        s = self.current.state.settings
        self._set_fields(rotate90=(s.rotate90 + d) % 4, crop=None)

    # ================================================================ settings <-> UI
    def _ui_from_settings(self, s: Settings):
        self._loading_ui = True
        try:
            self.cb_denoise.setChecked(s.denoise)
            self.s_denoise.setValue(s.denoise_strength)
            self.s_dn_color.setValue(s.denoise_color)
            self.s_dn_detail.setValue(s.denoise_detail)
            self.s_dn_masked.setValue(s.denoise_masked)
            self.s_raw_dn.setValue(s.raw_denoise)
            self.s_sharpen.setValue(s.sharpen)
            self.s_grain.setValue(s.grain)
            self.s_temp.setValue(s.wb_temp)
            self.s_tint.setValue(s.wb_tint)
            self.s_exposure.setValue(s.exposure)
            self.cb_enhance.setChecked(s.enhance)
            self.s_enhance.setValue(s.enhance_strength)
            self.s_local.setValue(s.local_contrast)
            self.s_vibrance.setValue(s.vibrance)
            self.s_saturation.setValue(s.saturation)
            self.cb_lens.setChecked(s.lens_enabled)
            self.s_dist.setValue(s.lens_distortion)
            self.s_vig.setValue(s.lens_vignetting)
            self.cb_ca.setChecked(s.lens_ca)
            self.cb_autoscale.setChecked(s.lens_autoscale)
            self.s_angle.setValue(s.angle)
            self.curve.set_points(s.curve)
            self.s_sky_exp.setValue(s.sky_exposure)
            self.s_sky_sat.setValue(s.sky_saturation)
            self.s_sky_temp.setValue(s.sky_temp)
            self.s_sub_exp.setValue(s.subject_exposure)
            self.s_sub_clar.setValue(s.subject_clarity)
            self.s_sub_sat.setValue(s.subject_saturation)
            self.aspect.setCurrentText(s.crop_aspect if s.crop_aspect in ASPECTS else "Frei")
            for w in self._denoise_sliders():
                w.setEnabled(s.denoise)
            self.s_enhance.setEnabled(s.enhance)
            for w in (self.s_dist, self.s_vig, self.cb_ca, self.cb_autoscale):
                w.setEnabled(s.lens_enabled)
        finally:
            self._loading_ui = False

    def _settings_from_ui(self) -> Settings:
        s = self.current.state.settings.copy() if self.current else Settings()
        s.denoise = self.cb_denoise.isChecked()
        s.denoise_strength = self.s_denoise.value()
        s.denoise_color = self.s_dn_color.value()
        s.denoise_detail = self.s_dn_detail.value()
        s.denoise_masked = self.s_dn_masked.value()
        s.raw_denoise = self.s_raw_dn.value()
        s.sharpen = self.s_sharpen.value()
        s.grain = self.s_grain.value()
        s.wb_temp, s.wb_tint = self.s_temp.value(), self.s_tint.value()
        s.exposure = self.s_exposure.value()
        s.enhance = self.cb_enhance.isChecked()
        s.enhance_strength = self.s_enhance.value()
        s.local_contrast = self.s_local.value()
        s.vibrance = self.s_vibrance.value()
        s.saturation = self.s_saturation.value()
        s.lens_enabled = self.cb_lens.isChecked()
        s.lens_distortion = self.s_dist.value()
        s.lens_vignetting = self.s_vig.value()
        s.lens_ca = self.cb_ca.isChecked()
        s.lens_autoscale = self.cb_autoscale.isChecked()
        s.angle = self.s_angle.value()
        s.sky_exposure = self.s_sky_exp.value()
        s.sky_saturation = self.s_sky_sat.value()
        s.sky_temp = self.s_sky_temp.value()
        s.subject_exposure = self.s_sub_exp.value()
        s.subject_clarity = self.s_sub_clar.value()
        s.subject_saturation = self.s_sub_sat.value()
        return s

    def _curve_changed(self, pts):
        if self._loading_ui or self.current is None:
            return
        from ..settings import valid_curve

        s = self.current.state.settings.copy()
        s.curve = valid_curve(pts)
        self._apply(s, commit=False)

    # ---------------------------------------------------------- auto optimise
    def auto_optimize(self):
        if self.pages.currentIndex() == 0 and len(self._selected_items()) > 1:
            self.auto_optimize_selection()
            return
        if self.current is None:
            items = self._selected_items()
            if not items:
                return
            idx = self._proxy_index_of(items[0])
            if idx is not None:
                self._open_index(idx, edit=True)
        if self.engine.small is None:
            self.statusBar().showMessage("Foto wird noch geladen – bitte gleich noch einmal.", 4000)
            return
        self.btn_auto.setEnabled(False)
        self.btn_auto.setText("✨  Analysiere …")
        self.engine.analyze()

    def _on_analyzed(self, path, analysis):
        self.btn_auto.setEnabled(True)
        self.btn_auto.setText("✨  Automatisch optimieren")
        if self.current is None or self.current.path != path:
            return
        self._auto = (self.current.state.settings.copy(), analysis)
        self._loading_ui = True
        self.auto_list.clear()
        for r in analysis.recommendations:
            it = QListWidgetItem(f"{r.title}: {r.reason}")
            it.setToolTip(", ".join(f"{k} = {v}" for k, v in r.changes.items()))
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if r.enabled else Qt.Unchecked)
            self.auto_list.addItem(it)
        self._loading_ui = False
        self.auto_list.show()
        self.auto_label.setText(f"<b>Erkannt:</b> {analysis.summary()}")
        self._apply_auto()
        self.statusBar().showMessage(f"Automatisch optimiert ({analysis.main_scene}) – Rückgängig mit Strg+Z", 6000)

    def _auto_item_changed(self, item):
        if self._loading_ui or not self._auto:
            return
        row = self.auto_list.row(item)
        self._auto[1].recommendations[row].enabled = item.checkState() == Qt.Checked
        self._apply_auto()

    def _apply_auto(self):
        base, analysis = self._auto
        s = analysis.apply(base, self.s_auto_amount.value())
        self._apply(s, commit=True, label=f"Auto-Optimierung {self.s_auto_amount.value() * 100:.0f} %")
        self._ui_from_settings(s)

    def auto_optimize_selection(self):
        items = self._selected_items()
        if items:
            self._auto_items(items)

    def _auto_items(self, items):
        self._flush_save()
        proc, lib = self.processor, self.library
        amount = self.s_auto_amount.value()

        def run(progress, cancel):
            done = 0
            for n, it in enumerate(items):
                if cancel.is_set():
                    break
                progress(f"Auto-Optimierung {n + 1}/{len(items)}: {it.name}", n / len(items))
                try:
                    s, a = proc.auto_settings(it.path, it.state.settings, amount)
                    it.state.settings = s
                    it.state.edited = True
                    lib.save_state(it)
                    done += 1
                except Exception as e:
                    log.warning("Auto-Optimierung von %s: %s", it.path, e)
                    it.error = f"Auto-Optimierung fehlgeschlagen: {e}"
            if self.current in items:
                self._bg_label = f"Auto-Optimierung {amount * 100:.0f} %"
                self.externalPaths.emit([])   # refresh the editor via the GUI thread
            return f"{done} Foto(s) automatisch optimiert"
        self.jobs.submit("Auto-Optimierung", run)

    # ---------------------------------------------------------- denoising
    def _denoise_targets(self) -> list[PhotoItem]:
        sel = self._selected_items()
        if self.pages.currentIndex() == 0 or len(sel) > 1:
            return sel
        return [self.current] if self.current is not None else sel

    def denoise_request(self):
        items = self._denoise_targets()
        if items:
            self._denoise_items(items)

    def denoise_selection(self):
        items = self._selected_items()
        if items:
            self._denoise_items(items)

    def _denoise_items(self, items):
        """Switch KI denoising on – strength from the measured noise of each photo."""
        self._flush_save()
        proc, lib = self.processor, self.library
        self.btn_denoise.setEnabled(False)

        def run(progress, cancel):
            done = 0
            for n, it in enumerate(items):
                if cancel.is_set():
                    break
                progress(f"Rauschen messen {n + 1}/{len(items)}: {it.name}", n / len(items))
                try:
                    s, why = proc.denoise_settings(it.path, it.state.settings)
                    it.state.settings = s
                    it.state.edited = True
                    lib.save_state(it)
                    done += 1
                except Exception as e:
                    log.warning("Entrauschen von %s: %s", it.path, e)
                    it.error = f"Entrauschen fehlgeschlagen: {e}"
            if self.current in items:
                self._bg_label = "KI-Entrauschen eingeschaltet"
                self.externalPaths.emit([])   # refresh the editor via the GUI thread
            if len(items) == 1 and done:
                return f"KI-Entrauschen eingeschaltet ({s.denoise_strength * 100:.0f} %, {why})"
            return f"KI-Entrauschen für {done} Foto(s) eingeschaltet – wird beim Export angewendet"
        self.jobs.submit("KI-Entrauschen", run)

    def auto_straighten(self):
        if self.current is None:
            return
        a = self.engine.auto_angle(self.current.state.settings)
        if a is None:
            self.statusBar().showMessage("Keine eindeutigen Horizont- oder Kantenlinien gefunden.", 5000)
            return
        self._set_fields(angle=float(a))
        self.statusBar().showMessage(f"Automatisch begradigt: {a:+.2f}°", 5000)

    def _on_edit(self, *_):
        if self._loading_ui or self.current is None:
            return
        s = self._settings_from_ui()
        for w in self._denoise_sliders():
            w.setEnabled(s.denoise)
        self.s_enhance.setEnabled(s.enhance)
        for w in (self.s_dist, self.s_vig, self.cb_ca, self.cb_autoscale):
            w.setEnabled(s.lens_enabled)
        self._apply(s, commit=False)

    def _set_fields(self, **kw):
        if self.current is None:
            return
        s = self.current.state.settings.copy()
        for k, v in kw.items():
            setattr(s, k, v)
        self._apply(s, commit=True)
        self._ui_from_settings(s)

    def _apply(self, s: Settings, commit: bool, label: str | None = None):
        item = self.current
        item.state.settings = s
        item.state.edited = True
        self.engine.set_settings(s)
        self.save_timer.start()
        if commit:
            self._commit(label=label)

    def _commit(self, *_, label: str | None = None):
        if self._loading_ui or self.current is None:
            return
        if self.hist.push(self.current.state.settings, label):
            self._history_changed()

    def do_undo(self):
        if self.current is None:
            return
        s = self.hist.undo()
        if s is not None:
            self._restore(s)

    def do_redo(self):
        if self.current is None:
            return
        s = self.hist.redo()
        if s is not None:
            self._restore(s)

    def _restore(self, s: Settings):
        self.current.state.settings = s.copy()
        self._ui_from_settings(s)
        self.engine.set_settings(s)
        self._history_changed()

    # ---------------------------------------------------------- history / snapshots
    def _load_history(self, item: PhotoItem):
        h = History.from_list(item.state.history) if item.state.history else History()
        cur = h.current()
        if cur is None:
            h.reset(item.state.settings, "Geöffnet")
        elif cur.to_dict() != item.state.settings.to_dict():
            h.push(item.state.settings, "Außerhalb geändert (Stapel/Einfügen)")
        self.hist = h
        self._fill_history()
        self._fill_snapshots()

    def _history_changed(self):
        if self.current is not None:
            self.current.state.history = self.hist.to_list()
            self.save_timer.start()
        self._fill_history()

    def _fill_history(self):
        self.hist_list.blockSignals(True)
        self.hist_list.clear()
        for i in range(len(self.hist.steps) - 1, -1, -1):   # newest on top, like Lightroom
            label = self.hist.steps[i][0]
            it = QListWidgetItem(label)
            it.setData(Qt.UserRole, i)
            if i > self.hist.pos:
                it.setForeground(Qt.gray)
            self.hist_list.addItem(it)
            if i == self.hist.pos:
                it.setSelected(True)
                self.hist_list.setCurrentItem(it)
        self.hist_list.blockSignals(False)
        self.a_undo.setEnabled(self.hist.can_undo() and self.pages.currentIndex() == 1)
        self.a_redo.setEnabled(self.hist.can_redo() and self.pages.currentIndex() == 1)

    def _hist_clicked(self, it):
        if self.current is None:
            return
        s = self.hist.goto(int(it.data(Qt.UserRole)))
        if s is not None:
            self._restore(s)

    def _hist_clear(self):
        if self.current is None:
            return
        self.hist.reset(self.current.state.settings, "Verlauf geleert")
        self._history_changed()

    def _fill_snapshots(self):
        self.snap_list.clear()
        if self.current is None:
            return
        for name, _ in self.current.state.snapshots:
            self.snap_list.addItem(name)

    def create_snapshot(self):
        if self.current is None:
            return
        n = len(self.current.state.snapshots) + 1
        default = time.strftime("%d.%m.%Y %H:%M")
        name, ok = QInputDialog.getText(self, "Schnappschuss erstellen", "Name des Schnappschusses:",
                                        text=f"Schnappschuss {n} – {default}")
        if not ok:
            return
        name = name.strip() or f"Schnappschuss {n}"
        self.current.state.snapshots.append([name, self.current.state.settings.to_dict()])
        self.library.save_state(self.current)
        self._fill_snapshots()
        self.statusBar().showMessage(f"Schnappschuss „{name}“ gespeichert", 3000)

    def _snap_clicked(self, it):
        if self.current is None:
            return
        row = self.snap_list.row(it)
        name, d = self.current.state.snapshots[row]
        s = Settings.from_dict(d)
        self._apply(s, commit=True, label=f"Schnappschuss: {name}")
        self._ui_from_settings(s)

    def _snap_rename(self, it):
        row = self.snap_list.row(it)
        snaps = self.current.state.snapshots
        name, ok = QInputDialog.getText(self, "Schnappschuss umbenennen", "Neuer Name:", text=snaps[row][0])
        if ok and name.strip():
            snaps[row][0] = name.strip()
            self.library.save_state(self.current)
            self._fill_snapshots()

    def _snap_delete(self):
        if self.current is None or self.snap_list.currentRow() < 0:
            return
        del self.current.state.snapshots[self.snap_list.currentRow()]
        self.library.save_state(self.current)
        self._fill_snapshots()

    def _toggle_left(self, on):
        self.left_panel.setVisible(on)
        self.qs.setValue("left_panel", "true" if on else "false")

    # ---------------------------------------------------------- compare views
    def _compare_toggled(self, on):
        if on and self.btn_split.isChecked():
            self.btn_split.setChecked(False)
        self.view_before.setVisible(on)
        self._refresh_views()

    def _split_toggled(self, on):
        if on and self.btn_compare.isChecked():
            self.btn_compare.setChecked(False)
        self._refresh_views()

    def _denoise_sliders(self):
        return (self.s_denoise, self.s_dn_color, self.s_dn_detail, self.s_dn_masked)

    def _auto_amount_changed(self, v):
        self.qs.setValue("auto_amount", float(v))
        if self._auto is not None and self.current is not None and not self._loading_ui:
            base, analysis = self._auto
            s = analysis.apply(base, v)
            self._apply(s, commit=False)
            self._ui_from_settings(s)

    def _auto_amount_committed(self, *_):
        if self._auto is not None and self.current is not None:
            self._commit(label=f"Auto-Stärke {self.s_auto_amount.value() * 100:.0f} %")

    # ---------------------------------------------------------- XMP (Lightroom)
    def _xmp_targets(self) -> list[PhotoItem]:
        sel = self._selected_items()
        if self.pages.currentIndex() == 1 and len(sel) <= 1 and self.current is not None:
            return [self.current]
        return sel

    def xmp_save(self):
        from ..xmp import write_xmp

        self._flush_save()
        items = self._xmp_targets()
        ok, failed = 0, []
        for it in items:
            try:
                write_xmp(it.path, it.state.settings, it.state.rating)
                ok += 1
            except OSError as e:
                failed.append(f"{it.name}: {e}")
        msg = f"XMP für {ok} Foto(s) gespeichert – in Lightroom: Metadaten → „Metadaten aus Datei lesen“"
        if failed:
            QMessageBox.warning(self, "XMP speichern", msg + "\n\nFehler:\n" + "\n".join(failed[:10]))
        else:
            self.statusBar().showMessage(msg, 8000)

    def xmp_load(self):
        from ..xmp import read_xmp

        self._flush_save()
        items = self._xmp_targets()
        found = 0
        for it in items:
            try:
                r = read_xmp(it.path, it.state.settings)
            except Exception as e:
                log.warning("XMP von %s nicht lesbar: %s", it.path, e)
                r = None
            if r is None:
                continue
            s, rating, source = r
            found += 1
            if rating:
                self.library.set_rating(it, rating)
            if it is self.current:
                self._apply(s, commit=True, label="XMP-Import (Lightroom)" if source == "lightroom" else "XMP-Import")
                self._ui_from_settings(s)
            else:
                self.library.set_settings(it, s)
        if found:
            self.statusBar().showMessage(f"Einstellungen aus XMP für {found} Foto(s) übernommen "
                                         "(Weißabgleich in Kelvin und lokale Korrekturen werden nicht übertragen)",
                                         8000)
        else:
            QMessageBox.information(self, "XMP importieren",
                                    "Zu den gewählten Fotos wurde keine XMP-Datei mit Entwicklungseinstellungen "
                                    "gefunden (erwartet wird z. B. DSC00085.xmp neben DSC00085.ARW).")

    def _save_current(self):
        if self.current is not None:
            self.library.save_state(self.current)

    def _flush_save(self):
        if self.save_timer.isActive():
            self.save_timer.stop()
            self._save_current()

    # ================================================================ presets / batch
    def _fill_preset_combo(self):
        self.preset_combo.blockSignals(True)
        self.preset_combo.clear()
        self.preset_combo.addItems(self.presets.names())
        self.preset_combo.setCurrentIndex(-1)
        self.preset_combo.setPlaceholderText("Preset wählen …")
        self.preset_combo.blockSignals(False)

    def _fill_preset_menu(self):
        self.preset_menu.clear()
        for n in self.presets.names():
            self.preset_menu.addAction(n, lambda n=n: self.apply_preset(n, to_selection=True))

    def apply_preset(self, name: str, to_selection: bool = False):
        values = self.presets.get(name)
        if values is None:
            return
        items = self._selected_items() if to_selection else ([self.current] if self.current else [])
        for it in items:
            s = preset_settings(values, it.state.settings)
            if it is self.current:
                self._apply(s, commit=True, label=f"Preset: {name}")
                self._ui_from_settings(s)
            else:
                self.library.set_settings(it, s)
        self.preset_combo.setCurrentIndex(-1)
        self.statusBar().showMessage(f"Preset „{name}“ auf {len(items)} Foto(s) angewendet", 4000)

    def save_preset(self):
        if self.current is None:
            return
        name, ok = QInputDialog.getText(self, "Preset speichern", "Name des Presets:")
        name = name.strip()
        if not ok or not name:
            return
        if self.presets.is_builtin(name):
            QMessageBox.information(self, "Preset", "Mitgelieferte Presets können nicht überschrieben werden.")
            return
        self.presets.save(name, self.current.state.settings)
        self._fill_preset_combo()

    def delete_preset(self):
        name = self.preset_combo.currentText()
        if not name or self.presets.is_builtin(name):
            QMessageBox.information(self, "Preset", "Wähle zuerst ein eigenes Preset aus der Liste.")
            return
        self.presets.delete(name)
        self._fill_preset_combo()

    def reset_settings(self):
        items = self._selected_items()
        for it in items:
            s = self._default_settings()
            if it is self.current:
                self._apply(s, commit=True, label="Auf Standard zurückgesetzt")
                self._ui_from_settings(s)
            else:
                self.library.set_settings(it, s)

    def copy_settings(self):
        src = self.current or (self._selected_items() or [None])[0]
        if src is not None:
            self.clipboard = src.state.settings.copy()
            self.statusBar().showMessage(f"Einstellungen von {src.name} kopiert", 3000)

    def paste_settings(self):
        if self.clipboard is None:
            self.statusBar().showMessage("Zuerst Einstellungen kopieren (Strg+Umschalt+C)", 4000)
            return
        self._transfer(self.clipboard, self._selected_items())

    def apply_to_selection(self):
        if self.current is None:
            return
        targets = [i for i in self._selected_items() if i is not self.current]
        if not targets:
            QMessageBox.information(self, "Auf Auswahl übertragen",
                                    "Markiere zuerst weitere Fotos in der Filmleiste (Strg/Umschalt + Klick).")
            return
        self._transfer(self.current.state.settings, targets)

    def _transfer(self, src: Settings, items: list[PhotoItem]):
        if not items:
            return
        dlg = PasteDialog(self, len(items))
        if not dlg.exec():
            return
        groups = dlg.groups()
        for it in items:
            s = it.state.settings.merged(src, groups)
            if it is self.current:
                self._apply(s, commit=True, label="Einstellungen eingefügt")
                self._ui_from_settings(s)
            else:
                self.library.set_settings(it, s)
        self.statusBar().showMessage(f"Einstellungen auf {len(items)} Foto(s) übertragen", 4000)

    def rate(self, r: int, toggle: bool = False):
        items = self._selected_items() if self.pages.currentIndex() == 0 else (
            [self.current] if self.current else [])
        for it in items:
            v = 0 if toggle and it.state.rating == r else r
            self.library.set_rating(it, v)
        if self.current in items:
            self.photo_title.setText(f"{self.current.name}  ·  {self._rating_text(self.current)}")
        if items:
            self.statusBar().showMessage(f"{len(items)} Foto(s): {self._rating_text(items[0])}", 2000)

    def _context_menu(self, view, pos):
        items = self._selected_items()
        if not items:
            return
        m = QMenu(self)
        n = len(items)
        m.addAction("Bearbeiten", lambda: self._open_index(view.indexAt(pos), edit=True))
        m.addAction(f"Exportieren ({n}) …", lambda: self.export_dialog(force_selected=True))
        m.addAction(f"✨ Automatisch optimieren ({n})", self.auto_optimize_selection)
        m.addAction(f"✦ KI-Entrauschen ({n})", self.denoise_selection)
        m.addSeparator()
        rm = m.addMenu("Bewerten")
        for i in range(6):
            rm.addAction("★" * i if i else "Keine Sterne", lambda i=i: self.rate(i))
        rm.addAction("✖ Ablehnen", lambda: self.rate(-1))
        pm = m.addMenu("Preset anwenden")
        for name in self.presets.names():
            pm.addAction(name, lambda name=name: self.apply_preset(name, to_selection=True))
        m.addAction("Einstellungen kopieren", self.copy_settings).setEnabled(n == 1)
        m.addAction(f"Einstellungen einfügen ({n}) …", self.paste_settings).setEnabled(self.clipboard is not None)
        m.addAction("Auf Standard zurücksetzen", self.reset_settings)
        m.addSeparator()
        m.addAction("Im Finder zeigen" if sys.platform == "darwin" else "Im Explorer zeigen",
                    lambda: self._reveal(items[0].path))
        m.addAction("Aus der Liste entfernen", self.remove_selected)
        m.exec(view.viewport().mapToGlobal(pos))

    @staticmethod
    def _reveal(path: Path):
        import subprocess

        if sys.platform == "win32":
            subprocess.Popen(["explorer", "/select,", str(path)])
        elif sys.platform == "darwin":
            subprocess.Popen(["open", "-R", str(path)])
        else:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.parent)))

    # ================================================================ export
    def export_dialog(self, force_selected=False):
        if not self.library.items:
            QMessageBox.information(self, "Exportieren", "Noch keine Fotos geladen.")
            return
        self._flush_save()
        sel = self._selected_items()
        visible = [self.proxy.index(r, 0).data(ItemRole) for r in range(self.proxy.rowCount())]
        dlg = ExportDialog(self, self.export_opts, len(sel), len(visible))
        if force_selected:
            dlg.scope.setCurrentIndex(0)
        if not dlg.exec():
            return
        opts = dlg.options()
        self.export_opts = opts
        self._save_qs_dict("export", opts.to_dict())
        items = sel if dlg.scope_value() == "selected" else visible
        items = [i for i in items if not (opts.skip_rejected and i.state.rating < 0)
                 and (opts.min_rating <= 0 or i.state.rating >= opts.min_rating)]
        if not items:
            QMessageBox.information(self, "Exportieren", "Keine Fotos entsprechen der Auswahl/Bewertung.")
            return
        self._start_export(items, opts)

    def _start_export(self, items, opts: ExportOptions):
        jobs = [(i, i.path, i.state.settings.copy(), i.state.rating) for i in items]
        for it, *_ in jobs:
            it.busy = "Export"
            self.library.itemChanged.emit(it)
        proc, lib = self.processor, self.library

        def run(progress, cancel):
            ok, errors, t0 = 0, [], time.time()
            for n, (item, path, s, rating) in enumerate(jobs):
                if cancel.is_set():
                    break
                try:
                    out = proc.export_file(path, s, opts, n + 1,
                                           status=lambda m, f, n=n, p=path: progress(
                                               f"{n + 1}/{len(jobs)} {p.name}: {m}", (n + f) / len(jobs)),
                                           cancel=cancel, rating=rating)
                    item.state.exported = str(out[0]) if out else ""
                    item.error = ""
                    ok += 1
                except Cancelled:
                    break
                except Exception as e:
                    log.exception("Export von %s", path)
                    item.error = f"Export fehlgeschlagen: {e}"
                    errors.append(f"{path.name}: {e}")
                finally:
                    item.busy = ""
                    lib.save_state(item)
            for item, *_ in jobs:
                if item.busy:
                    item.busy = ""
                    lib.itemChanged.emit(item)
            msg = f"{ok} von {len(jobs)} Fotos exportiert in {time.time() - t0:.0f} s"
            if errors:
                msg += f" – {len(errors)} Fehler:\n" + "\n".join(errors[:10])
            return msg

        self.jobs.submit("Export", run)

    def _job_started(self, title):
        for w in (self.job_label, self.job_bar, self.job_cancel):
            w.show()
        self.job_label.setText(f"{title} …")
        self.job_bar.setValue(0)

    def _job_progress(self, text, frac):
        self.job_label.setText(text[:90])
        self.job_bar.setValue(int(frac * 1000))
        dev = getattr(self.processor._denoiser, "device", None)
        if dev:
            self.device_label.setText(f"KI: {dev}")

    def _job_finished(self, title, ok, msg):
        first, _, rest = msg.partition("\n")
        self.statusBar().showMessage(f"{title}: {first}", 15000)
        if rest or (not ok and msg):
            QMessageBox.warning(self, title, msg)

    def _jobs_idle(self):
        for w in (self.job_label, self.job_bar, self.job_cancel):
            w.hide()
        self.btn_denoise.setEnabled(True)

    # ================================================================ tools
    def _merge_items(self, title, minimum=2):
        items = self._selected_items()
        if len(items) < minimum:
            QMessageBox.information(self, title, f"Bitte mindestens {minimum} Fotos in der Galerie markieren "
                                                 "(Strg/Umschalt + Klick).")
            return None
        self._flush_save()
        return [(i.path, i.state.settings.copy()) for i in items]

    def _ask_merge_options(self, title, text, default_size):
        from .dialogs import MergeDialog

        dlg = MergeDialog(self, title, text, default_size)
        return dlg.values() if dlg.exec() else None

    def make_hdr(self):
        items = self._merge_items("HDR")
        if not items:
            return
        opts = self._ask_merge_options(
            "HDR aus Belichtungsreihe",
            f"{len(items)} Belichtungen werden ausgerichtet und per Exposure Fusion zu einem Bild mit "
            "durchgezeichneten Lichtern und Schatten verschmolzen (16-Bit-TIFF neben dem ersten Foto).", 0)
        if opts:
            self._run_merge("HDR", items, opts)

    def make_panorama(self):
        items = self._merge_items("Panorama")
        if not items:
            return
        opts = self._ask_merge_options(
            "Panorama erstellen",
            f"{len(items)} überlappende Fotos werden zu einem Panorama zusammengesetzt (16-Bit-TIFF). "
            "Tipp: 30–50 % Überlappung, gleiche Belichtung und Brennweite.", 3000)
        if opts:
            self._run_merge("Panorama", items, opts)

    def _run_merge(self, kind, items, opts):
        from .. import merge

        proc = self.processor

        def run(progress, cancel):
            notes = []
            try:
                if kind == "HDR":
                    dest = merge.hdr_merge(proc, items, max_size=opts["max_size"], denoise=opts["denoise"],
                                           progress=progress, cancel=cancel)
                else:
                    dest = merge.panorama(proc, items, max_size=opts["max_size"], denoise=opts["denoise"],
                                          progress=progress, cancel=cancel, notes=notes)
            except merge.MergeError as e:
                raise RuntimeError(str(e))
            self.externalPaths.emit([str(dest)])
            msg = f"gespeichert: {dest.name}"
            if notes:
                msg += "\nHinweis: " + "; ".join(notes)
            return msg
        self.jobs.submit(kind, run)

    def find_series(self):
        items = [self.proxy.index(r, 0).data(ItemRole) for r in range(self.proxy.rowCount())]
        if len(items) < 2:
            return
        from .. import series

        paths = [i.path for i in items]
        lib = self.library

        def run(progress, cancel):
            res = series.find_series(paths, progress, cancel)
            for it in items:
                it.series = res.get(it.path)
                lib.itemChanged.emit(it)
            groups = len({v.group for v in res.values()})
            return f"{groups} Serien mit {len(res)} Fotos gefunden"
        self.jobs.submit("Serien", run)

    def reject_series(self):
        items = [i for i in self.library.items if i.series is not None]
        if not items:
            QMessageBox.information(self, "Serien", "Zuerst „Serien erkennen“ ausführen.")
            return
        n = 0
        for it in items:
            if not it.series.best and it.state.rating == 0:
                self.library.set_rating(it, -1)
                n += 1
        self.statusBar().showMessage(f"{n} weniger scharfe Serienfotos abgelehnt (bewertete bleiben unverändert)", 6000)

    # ================================================================ cards
    def _poll_cards(self):
        if self._card_scan_running or self.jobs.busy:
            return
        self._card_scan_running = True

        def scan():
            try:
                for root in importer.card_roots():
                    files = importer.scan_card(root)
                    hist = importer.ImportHistory()
                    new = importer.new_files(files, hist)
                    self.cardsFound.emit(root, new, len(files))
            except Exception as e:
                log.debug("Kartensuche: %s", e)
            finally:
                self._card_scan_running = False
        self._bg.submit(scan)

    def _on_cards(self, root, new, total):
        key = str(root)
        if not new or self._dismissed_cards.get(key) == len(new):
            return
        self._dismissed_cards[key] = len(new)
        self._card_offer = (root, new, total)
        self.notice.show_message(f"💾  Speicherkarte {root} erkannt – {len(new)} neue Fotos.", "Importieren …")

    def import_card(self):
        offer = getattr(self, "_card_offer", None)
        roots = importer.card_roots()
        if offer and offer[0] in roots:
            root = offer[0]
        elif roots:
            root = roots[0]
        else:
            d = QFileDialog.getExistingDirectory(self, "Keine Karte erkannt – Quellordner wählen (z. B. E:\\DCIM)")
            if not d:
                return
            root = Path(d)
        all_files = importer.scan_card(root)
        hist = importer.ImportHistory()
        new = importer.new_files(all_files, hist)
        base = self.qs.value("import_base", str(importer.default_import_base()))
        pattern = self.qs.value("import_pattern", "%Y-%m-%d")
        dlg = ImportDialog(self, root, len(new), len(all_files), base, pattern)
        if not dlg.exec():
            return
        include_jpeg = dlg.jpeg.isChecked()
        files = importer.scan_card(root, include_jpeg) if include_jpeg else all_files
        files = files if dlg.all.isChecked() else importer.new_files(files, hist)
        base, pattern = Path(dlg.base.text().strip() or base), dlg.pattern.currentData()
        self.qs.setValue("import_base", str(base))
        self.qs.setValue("import_pattern", pattern)
        if not files:
            QMessageBox.information(self, "Import", "Keine neuen Fotos auf der Karte.")
            return
        open_after = dlg.open_after.isChecked()
        self.notice.hide()

        def run(progress, cancel):
            copied, errors = importer.import_files(
                files, base, hist, pattern, lambda i, n, name: progress(f"Import {i}/{n} {name}", i / max(n, 1)),
                cancel)
            if open_after and copied:
                folders = sorted({str(p.parent) for p in copied})
                self.externalPaths.emit(folders)
            msg = f"{len(copied)} Fotos nach {base} importiert"
            if errors:
                msg += f" – {len(errors)} Fehler:\n" + "\n".join(errors[:10])
            return msg
        self.jobs.submit("Import", run)

    # ================================================================ misc
    def app_settings(self):
        ctx = winintegration.is_registered() if winintegration.available() else None
        dlg = AppSettingsDialog(self, self.app_cfg, self.presets.names(), ctx)
        if not dlg.exec():
            return
        v = dlg.values()
        if ctx is not None and v["context_menu"] != ctx:
            ok = winintegration.register() if v["context_menu"] else winintegration.unregister()
            if not ok:
                QMessageBox.warning(self, "Kontextmenü", "Das Explorer-Kontextmenü konnte nicht geändert werden.")
        v.pop("context_menu", None)
        appearance_changed = v.get("appearance") != self.app_cfg.get("appearance")
        self.app_cfg.update(v)
        if appearance_changed:
            from PySide6.QtWidgets import QApplication

            from . import theme

            theme.apply(QApplication.instance(), self.app_cfg["appearance"])
        self._save_qs_dict("app", self.app_cfg)
        self.processor.set_use_gpu(self.app_cfg["use_gpu"])
        if self.app_cfg["detect_cards"]:
            self.card_timer.start()
        else:
            self.card_timer.stop()
        if not self.app_cfg["watch_folders"] and self.watcher.directories():
            self.watcher.removePaths(self.watcher.directories())

    def _about(self):
        QMessageBox.about(self, "Über RAW KI", (
            f"<h3>RAW KI {__version__}</h3>"
            "<p>RAW-Fotos mit lokaler KI entrauschen und verbessern.</p>"
            f"<p>{self.processor.model_status()}</p>"
            "<p>KI-Modelle: SCUNet (Zhang et al.), Image-Adaptive 3D-LUT (Zeng et al.), Apache 2.0.<br>"
            "Objektivprofile: eingebettete Sony-Daten bzw. lensfun-Datenbank (CC BY-SA 3.0), u. a. Canon RF/EF/EF-S/EF-M und Sigma.</p>"
            f"<p>Protokoll: {log_file()}</p>"))

    def closeEvent(self, e):
        if self.jobs.busy:
            r = QMessageBox.question(self, "Beenden", "Es läuft noch ein Export/Import. Trotzdem beenden?")
            if r != QMessageBox.Yes:
                e.ignore()
                return
        self._flush_save()
        self.qs.setValue("geometry", self.saveGeometry())
        self.qs.setValue("session_sources", self.sources[-50:])
        self._save_qs_dict("app", self.app_cfg)
        self.jobs.shutdown()
        self.engine.shutdown()
        self.library.shutdown()
        self._bg.shutdown(wait=False, cancel_futures=True)
        super().closeEvent(e)
