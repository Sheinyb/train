"""Appearance: native macOS look (follows light/dark mode and the accent
colour) or a custom dark/light Fusion theme (default on Windows/Linux).

Colour names below are read at paint time by the custom widgets, so a
theme change at runtime only needs a repaint.
"""
import sys

from PySide6.QtGui import QColor, QPalette

IS_MAC = sys.platform == "darwin"

# Neutral greys like Lightroom Classic; one calm blue for primary actions.
DARK = dict(ACCENT="#4d90e0", ACCENT_DARK="#3a73b8", BG="#1c1c1c", PANEL="#2a2a2a", PANEL2="#363636",
            BORDER="#141414", TEXT="#cfcfcf", TEXT_DIM="#8c8c8c", VIEW="#232323", STRIP="#181818",
            HEADER="#d8d8d8", HOVER="#444444", CHECKED="#4f4f4f")
LIGHT = dict(ACCENT="#2f74d0", ACCENT_DARK="#245ca8", BG="#e9e9e9", PANEL="#f5f5f5", PANEL2="#e2e2e2",
             BORDER="#cfcfcf", TEXT="#1f1f1f", TEXT_DIM="#6b6b6b", VIEW="#d9d9d9", STRIP="#e0e0e0",
             HEADER="#2a2a2a", HOVER="#d6d6d6", CHECKED="#c4c4c4")

ACCENT = ACCENT_DARK = BG = PANEL = PANEL2 = BORDER = TEXT = TEXT_DIM = VIEW = STRIP = HEADER = HOVER = CHECKED = ""
MODE = ""


def _set_colors(c: dict):
    g = globals()
    for k, v in c.items():
        g[k] = v


_set_colors(DARK)

_CUSTOM = """
QWidget {{ color: {TEXT}; font-size: 9.5pt; }}
QMainWindow, QDialog {{ background: {BG}; }}
QToolTip {{ background: {PANEL2}; color: {TEXT}; border: 1px solid {BORDER}; padding: 4px; }}
QMenuBar {{ background: {BG}; }}
QMenuBar::item:selected, QMenu::item:selected {{ background: {ACCENT_DARK}; color: white; }}
QMenu {{ background: {PANEL}; border: 1px solid {BORDER}; padding: 4px; }}
QMenu::item {{ padding: 5px 24px 5px 20px; border-radius: 3px; }}
QMenu::separator {{ height: 1px; background: {BORDER}; margin: 4px 8px; }}
QToolBar {{ background: {BG}; border: none; border-bottom: 1px solid {BORDER}; spacing: 4px; padding: 4px 8px; }}
QToolButton {{ padding: 5px 9px; border-radius: 3px; color: {TEXT_DIM}; }}
QToolButton:hover {{ background: {PANEL2}; color: {TEXT}; }}
QToolButton:checked {{ color: {HEADER}; }}
QToolButton#module {{ font-size: 12pt; padding: 4px 10px; color: {TEXT_DIM}; background: transparent; }}
QToolButton#module:checked {{ color: {HEADER}; font-weight: 600; }}
QToolButton#module:hover {{ color: {TEXT}; background: transparent; }}
QLabel#brand {{ font-size: 12pt; font-weight: 700; color: {HEADER}; padding: 0 12px 0 4px; letter-spacing: 1px; }}
QLabel#modsep {{ color: {TEXT_DIM}; font-size: 12pt; }}
QPushButton {{ background: {PANEL2}; border: 1px solid {BORDER}; border-radius: 3px; padding: 5px 10px; }}
QPushButton:hover {{ background: {HOVER}; }}
QPushButton:checked {{ background: {CHECKED}; color: {HEADER}; }}
QPushButton:disabled {{ color: #6a6a6a; }}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background: {PANEL2}; border: 1px solid {BORDER}; border-radius: 3px; padding: 3px 6px; }}
QLineEdit:focus, QSpinBox:focus, QComboBox:focus {{ border-color: {ACCENT}; }}
QComboBox QAbstractItemView {{ background: {PANEL}; selection-background-color: {ACCENT_DARK}; }}
QCheckBox::indicator {{ width: 13px; height: 13px; border-radius: 2px; border: 1px solid #555; background: {PANEL2}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}
QSlider::groove:horizontal {{ height: 2px; background: #5c5c5c; border-radius: 1px; }}
QSlider::sub-page:horizontal {{ background: #5c5c5c; }}
QSlider::handle:horizontal {{ background: #bdbdbd; width: 9px; height: 13px; margin: -6px 0; border-radius: 2px; }}
QSlider::handle:horizontal:hover {{ background: #ffffff; }}
QScrollArea, QScrollArea > QWidget > QWidget {{ background: {PANEL}; border: none; }}
QScrollBar:vertical {{ background: transparent; width: 8px; }}
QScrollBar::handle:vertical {{ background: #4a4a4a; border-radius: 3px; min-height: 30px; }}
QScrollBar:horizontal {{ background: transparent; height: 8px; }}
QScrollBar::handle:horizontal {{ background: #4a4a4a; border-radius: 3px; min-width: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QListView {{ background: {VIEW}; border: none; outline: 0; }}
QListView#strip {{ background: {STRIP}; border-top: 1px solid {BORDER}; }}
QListWidget {{ background: {PANEL2}; border: 1px solid {BORDER}; }}
QProgressBar {{ background: {PANEL2}; border: none; border-radius: 2px; height: 6px; text-align: center; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 2px; }}
QStatusBar {{ background: {BG}; color: {TEXT_DIM}; border-top: 1px solid {BORDER}; }}
QSplitter::handle {{ background: {BORDER}; width: 1px; }}
QGroupBox {{ border: 1px solid {BORDER}; border-radius: 3px; margin-top: 14px; padding-top: 8px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; color: {TEXT_DIM}; }}
QWidget#viewbar {{ background: {BG}; border-top: 1px solid {BORDER}; }}
"""

# Only for our own widgets – used in all modes (also on native macOS).
_COMMON = """
QLabel#dim {{ color: {TEXT_DIM}; }}
QLabel#title {{ font-size: 12pt; font-weight: 600; }}
QFrame#panel {{ background: {PANEL}; }}
QFrame#notice {{ background: {NOTICE}; border: 1px solid {ACCENT}; border-radius: 6px; }}
QPushButton#accent {{ background: {ACCENT}; color: {ACCENT_TEXT}; font-weight: 600; border: none;
    border-radius: 3px; padding: 6px 14px; }}
QPushButton#accent:hover {{ background: {ACCENT_DARK}; }}
QPushButton#flat {{ background: transparent; border: none; padding: 4px 6px; }}
QPushButton#flat:hover {{ color: {ACCENT}; }}
QPushButton#section {{ text-align: right; background: transparent; border: none; border-top: 1px solid {BORDER};
    border-radius: 0; padding: 9px 6px 7px 6px; font-size: 10.5pt; font-weight: 600; color: {HEADER}; }}
QPushButton#section:hover {{ color: white; background: transparent; }}
QLabel#sub {{ color: {TEXT_DIM}; font-size: 8.5pt; padding-top: 6px; }}
QLabel#meta {{ color: {TEXT_DIM}; font-size: 8.5pt; }}
"""


def _native_mac_colors(app):
    pal = app.palette()
    dark = pal.color(QPalette.Window).lightness() < 128
    accent = pal.color(QPalette.Highlight)
    if accent.saturation() < 30:  # graphite accent -> use a visible default
        accent = QColor("#0a84ff" if dark else "#007aff")
    return dict(ACCENT=accent.name(), ACCENT_DARK=accent.darker(120).name(),
                BG=pal.color(QPalette.Window).name(),
                PANEL=pal.color(QPalette.Window).lighter(108 if dark else 102).name(),
                PANEL2=pal.color(QPalette.Base).name(), BORDER=pal.color(QPalette.Mid).name(),
                TEXT=pal.color(QPalette.WindowText).name(),
                TEXT_DIM=pal.color(QPalette.PlaceholderText).name(),
                VIEW=pal.color(QPalette.Window).darker(115 if dark else 105).name(),
                STRIP=pal.color(QPalette.Window).darker(125 if dark else 108).name(),
                HEADER=pal.color(QPalette.WindowText).name(),
                HOVER=pal.color(QPalette.Midlight).name(), CHECKED=pal.color(QPalette.Mid).name())


def system_is_dark(app) -> bool:
    try:
        from PySide6.QtCore import Qt

        return app.styleHints().colorScheme() == Qt.ColorScheme.Dark
    except Exception:
        return True


def apply(app, mode: str = "auto"):
    """mode: auto (macOS: native, else dark), dark, light, system."""
    global MODE
    MODE = mode
    native = IS_MAC and mode in ("auto", "system")
    if native:
        app.setStyle("macos")
        app.setPalette(app.style().standardPalette())
        colors = _native_mac_colors(app)
        css = ""
    else:
        dark = mode == "dark" or (mode == "auto") or (mode == "system" and system_is_dark(app))
        colors = DARK if dark else LIGHT
        app.setStyle("Fusion")
        pal = QPalette()
        for role, key in [
            (QPalette.Window, "BG"), (QPalette.WindowText, "TEXT"), (QPalette.Base, "PANEL2"),
            (QPalette.AlternateBase, "PANEL"), (QPalette.Text, "TEXT"), (QPalette.Button, "PANEL2"),
            (QPalette.ButtonText, "TEXT"), (QPalette.Highlight, "ACCENT_DARK"), (QPalette.ToolTipBase, "PANEL2"),
            (QPalette.ToolTipText, "TEXT"), (QPalette.PlaceholderText, "TEXT_DIM"), (QPalette.Link, "ACCENT"),
        ]:
            pal.setColor(role, QColor(colors[key]))
        pal.setColor(QPalette.HighlightedText, QColor("#ffffff"))
        pal.setColor(QPalette.Disabled, QPalette.Text, QColor("#888"))
        pal.setColor(QPalette.Disabled, QPalette.ButtonText, QColor("#888"))
        app.setPalette(pal)
        css = _CUSTOM.format(**colors)
    _set_colors(colors)
    dark_bg = QColor(colors["BG"]).lightness() < 128
    extra = dict(colors, NOTICE="#2c3440" if dark_bg else "#e8f0fb",
                 ACCENT_TEXT="#1b1b1b" if QColor(colors["ACCENT"]).lightness() > 140 else "#ffffff")
    app.setStyleSheet(css + _COMMON.format(**extra))
    for w in app.allWidgets():
        w.update()


def follow_system(app, get_mode):
    """Re-apply when the user switches light/dark mode in the system."""
    try:
        app.styleHints().colorSchemeChanged.connect(lambda *_: apply(app, get_mode()))
    except Exception:
        pass
