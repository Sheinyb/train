"""Dialogs: export, card import, paste settings, program settings, help."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
                               QHBoxLayout, QLabel, QLineEdit, QPushButton, QSpinBox, QVBoxLayout, QWidget)

from ..settings import GROUPS, ExportOptions

SIZE_PRESETS = [("Volle Auflösung", 0), ("6000 px", 6000), ("4000 px", 4000), ("3000 px", 3000),
                ("2048 px", 2048), ("1600 px", 1600)]
NAME_PRESETS = ["{name}_ki", "{name}", "{date}_{name}", "{date}_{time}_{camera}", "{date}_{n}"]
FOLDER_PATTERNS = [("Datum (2024-05-17)", "%Y-%m-%d"), ("Jahr\\Datum", "%Y/%Y-%m-%d"),
                   ("Jahr\\Monat", "%Y/%m"), ("Kein Unterordner", "")]


def _path_row(edit: QLineEdit, title: str, parent) -> QWidget:
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    b = QPushButton("…")
    b.setFixedWidth(34)
    lay.addWidget(edit, 1)
    lay.addWidget(b)

    def choose():
        d = QFileDialog.getExistingDirectory(parent, title, edit.text())
        if d:
            edit.setText(d)
    b.clicked.connect(choose)
    return w


class ExportDialog(QDialog):
    def __init__(self, parent, opts: ExportOptions, n_selected: int, n_all: int):
        super().__init__(parent)
        self.setWindowTitle("Exportieren")
        self.setMinimumWidth(520)
        lay = QVBoxLayout(self)
        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignRight)

        self.scope = QComboBox()
        self.scope.addItem(f"Ausgewählte Fotos ({n_selected})", "selected")
        self.scope.addItem(f"Alle angezeigten Fotos ({n_all})", "all")
        self.scope.setCurrentIndex(0 if n_selected > 1 else 1 if n_selected == 0 else 0)
        form.addRow("Exportieren", self.scope)

        self.out_dir = QLineEdit(opts.out_dir)
        self.out_dir.setPlaceholderText("leer = Unterordner neben den RAWs")
        form.addRow("Zielordner", _path_row(self.out_dir, "Zielordner", self))
        self.subfolder = QLineEdit(opts.subfolder)
        form.addRow("Unterordner", self.subfolder)

        self.template = QComboBox()
        self.template.setEditable(True)
        self.template.addItems(NAME_PRESETS)
        self.template.setCurrentText(opts.name_template)
        self.template.setToolTip("Platzhalter: {name} {date} {time} {camera} {lens} {iso} {n} {rating}")
        form.addRow("Dateiname", self.template)

        self.format = QComboBox()
        self.format.addItems(["JPG", "TIFF", "JPG+TIFF"])
        self.format.setCurrentText(opts.format)
        self.format.setToolTip("TIFF: 16 Bit, verlustfrei – zum Weiterbearbeiten")
        form.addRow("Format", self.format)

        self.quality = QSpinBox()
        self.quality.setRange(30, 100)
        self.quality.setValue(opts.jpeg_quality)
        form.addRow("JPG-Qualität", self.quality)

        self.size = QComboBox()
        for name, v in SIZE_PRESETS:
            self.size.addItem(name, v)
        idx = next((i for i, (_, v) in enumerate(SIZE_PRESETS) if v == opts.max_size), 0)
        self.size.setCurrentIndex(idx)
        self.size.setToolTip("Kleiner = deutlich schneller: es wird vor dem KI-Entrauschen verkleinert.")
        form.addRow("Größe (lange Seite)", self.size)

        self.web = QCheckBox("Zusätzlich Web-Kopie (2048 px) im Unterordner „Web“")
        self.web.setChecked(opts.web_copy)
        form.addRow("", self.web)

        self.min_rating = QComboBox()
        for i, t in enumerate(["alle", "ab ★", "ab ★★", "ab ★★★", "ab ★★★★", "nur ★★★★★"]):
            self.min_rating.addItem(t, i)
        self.min_rating.setCurrentIndex(max(0, min(5, opts.min_rating)))
        form.addRow("Bewertung", self.min_rating)
        self.skip_rejected = QCheckBox("Abgelehnte (✖) überspringen")
        self.skip_rejected.setChecked(opts.skip_rejected)
        form.addRow("", self.skip_rejected)
        lay.addLayout(form)

        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Exportieren")
        bb.button(QDialogButtonBox.Ok).setObjectName("accent")
        bb.button(QDialogButtonBox.Cancel).setText("Abbrechen")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self._base = opts

    def options(self) -> ExportOptions:
        o = ExportOptions.from_dict(self._base.to_dict())
        o.out_dir = self.out_dir.text().strip()
        o.subfolder = self.subfolder.text().strip() or "KI_JPG"
        o.name_template = self.template.currentText().strip() or "{name}_ki"
        o.format = self.format.currentText()
        o.jpeg_quality = self.quality.value()
        o.max_size = int(self.size.currentData())
        o.web_copy = self.web.isChecked()
        o.min_rating = int(self.min_rating.currentData())
        o.skip_rejected = self.skip_rejected.isChecked()
        return o

    def scope_value(self) -> str:
        return self.scope.currentData()


class PasteDialog(QDialog):
    def __init__(self, parent, n: int, title="Einstellungen übertragen"):
        super().__init__(parent)
        self.setWindowTitle(title)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(f"Welche Einstellungen sollen auf {n} Foto(s) übertragen werden?"))
        self.checks = {}
        for key, (label, _) in GROUPS.items():
            cb = QCheckBox(label.replace("&", "&&"))
            cb.setChecked(key != "geometry")
            self.checks[key] = cb
            lay.addWidget(cb)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Übertragen")
        bb.button(QDialogButtonBox.Cancel).setText("Abbrechen")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def groups(self) -> list[str]:
        return [k for k, cb in self.checks.items() if cb.isChecked()]


class ImportDialog(QDialog):
    def __init__(self, parent, card: Path, n_new: int, n_total: int, base: str, pattern: str):
        super().__init__(parent)
        self.setWindowTitle("Speicherkarte importieren")
        self.setMinimumWidth(500)
        lay = QVBoxLayout(self)
        t = QLabel(f"<b>{card}</b><br>{n_new} neue von {n_total} Fotos auf der Karte")
        lay.addWidget(t)
        form = QFormLayout()
        self.base = QLineEdit(base)
        form.addRow("Zielordner", _path_row(self.base, "Importieren nach", self))
        self.pattern = QComboBox()
        for name, pat in FOLDER_PATTERNS:
            self.pattern.addItem(name, pat)
        idx = next((i for i, (_, p) in enumerate(FOLDER_PATTERNS) if p == pattern), 0)
        self.pattern.setCurrentIndex(idx)
        form.addRow("Ordner", self.pattern)
        self.all = QCheckBox("Auch bereits importierte Fotos erneut kopieren")
        form.addRow("", self.all)
        self.jpeg = QCheckBox("Auch JPGs importieren")
        form.addRow("", self.jpeg)
        self.open_after = QCheckBox("Danach in der Galerie öffnen")
        self.open_after.setChecked(True)
        form.addRow("", self.open_after)
        lay.addLayout(form)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Importieren")
        bb.button(QDialogButtonBox.Ok).setObjectName("accent")
        bb.button(QDialogButtonBox.Cancel).setText("Abbrechen")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)


class AppSettingsDialog(QDialog):
    def __init__(self, parent, values: dict, presets: list[str], context_menu: bool | None):
        super().__init__(parent)
        self.setWindowTitle("Programmeinstellungen")
        self.setMinimumWidth(480)
        lay = QVBoxLayout(self)
        form = QFormLayout()
        self.gpu = QCheckBox("Grafikkarte für die KI verwenden (DirectML)")
        self.gpu.setChecked(values.get("use_gpu", True))
        form.addRow(self.gpu)
        self.default_preset = QComboBox()
        self.default_preset.addItems(presets)
        self.default_preset.setCurrentText(values.get("default_preset", presets[0]))
        form.addRow("Preset für neue Fotos", self.default_preset)
        self.restore = QCheckBox("Letzte Sitzung beim Start wiederherstellen")
        self.restore.setChecked(values.get("restore_session", True))
        form.addRow(self.restore)
        self.watch = QCheckBox("Geöffnete Ordner überwachen (neue Fotos automatisch aufnehmen)")
        self.watch.setChecked(values.get("watch_folders", True))
        form.addRow(self.watch)
        self.cards = QCheckBox("Speicherkarten automatisch erkennen")
        self.cards.setChecked(values.get("detect_cards", True))
        form.addRow(self.cards)
        self.context = QCheckBox("Explorer-Kontextmenü „In RAW KI öffnen / exportieren“")
        if context_menu is None:
            self.context.setEnabled(False)
            self.context.setToolTip("Nur in der installierten Windows-Version verfügbar")
        else:
            self.context.setChecked(context_menu)
        form.addRow(self.context)
        lay.addLayout(form)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Cancel).setText("Abbrechen")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def values(self) -> dict:
        return {"use_gpu": self.gpu.isChecked(), "default_preset": self.default_preset.currentText(),
                "restore_session": self.restore.isChecked(), "watch_folders": self.watch.isChecked(),
                "detect_cards": self.cards.isChecked(), "context_menu": self.context.isChecked()}


SHORTCUTS = [
    ("G / E", "Galerie / Bearbeiten"), ("← →", "Vorheriges / nächstes Foto"), ("Enter", "Foto bearbeiten"),
    ("1 – 5", "Sterne vergeben"), ("0", "Bewertung entfernen"), ("X", "Ablehnen / Ablehnung aufheben"),
    ("Z", "100 %-Ansicht ein/aus"), ("B (halten)", "Vorher-Ansicht"), ("C", "Zuschneiden"),
    ("W", "Pipette für Weißabgleich"), ("Strg+Z / Strg+Y", "Rückgängig / Wiederholen"),
    ("Strg+Umschalt+C / V", "Einstellungen kopieren / einfügen"), ("Strg+E", "Exportieren"),
    ("Strg+O / Strg+Umschalt+O", "Fotos / Ordner öffnen"), ("Strg+I", "Speicherkarte importieren"),
    ("F11", "Vollbild"), ("Entf", "Aus der Liste entfernen"),
]


class HelpDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Tastenkürzel")
        lay = QFormLayout(self)
        for k, v in SHORTCUTS:
            kl = QLabel(f"<b>{k}</b>")
            lay.addRow(kl, QLabel(v))
        bb = QDialogButtonBox(QDialogButtonBox.Close)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)
