"""Appearance: native macOS look (follows light/dark mode and the accent
colour) or a custom dark/light Fusion theme (default on Windows/Linux).

Colour names below are read at paint time by the custom widgets, so a
theme change at runtime only needs a repaint.
"""
import sys

from PySide6.QtGui import QColor, QPalette

IS_MAC = sys.platform == "darwin"

DARK = dict(ACCENT="#e8a33d", ACCENT_DARK="#b97c22", BG="#1e1f22", PANEL="#26282c", PANEL2="#2e3035",
            BORDER="#3a3d43", TEXT="#e6e6e6", TEXT_DIM="#9aa0a6")
LIGHT = dict(ACCENT="#d48a1c", ACCENT_DARK="#b8731a", BG="#f3f3f5", PANEL="#ffffff", PANEL2="#ececef",
             BORDER="#d0d0d6", TEXT="#1d1d1f", TEXT_DIM="#6e6e73")

ACCENT = ACCENT_DARK = BG = PANEL = PANEL2 = BORDER = TEXT = TEXT_DIM = ""
MODE = ""


def _set_colors(c: dict):
    g = globals()
    for k, v in c.items():
        g[k] = v


_set_colors(DARK)

_CUSTOM = """
QWidget {{ color: {TEXT}; font-size: 10pt; }}
QMainWindow, QDialog {{ background: {BG}; }}
QToolTip {{ background: {PANEL2}; color: {TEXT}; border: 1px solid {BORDER}; padding: 4px; }}
QMenuBar {{ background: {BG}; }}
QMenuBar::item:selected, QMenu::item:selected {{ background: {ACCENT_DARK}; color: white; }}
QMenu {{ background: {PANEL}; border: 1px solid {BORDER}; padding: 4px; }}
QMenu::item {{ padding: 5px 24px 5px 20px; border-radius: 4px; }}
QMenu::separator {{ height: 1px; background: {BORDER}; margin: 4px 8px; }}
QToolBar {{ background: {BG}; border: none; spacing: 6px; padding: 6px; }}
QToolButton {{ padding: 6px 10px; border-radius: 6px; }}
QToolButton:hover {{ background: {PANEL2}; }}
QToolButton:checked {{ background: {PANEL2}; color: {ACCENT}; }}
QPushButton {{ background: {PANEL2}; border: 1px solid {BORDER}; border-radius: 6px; padding: 6px 12px; }}
QPushButton:hover {{ border-color: {ACCENT}; }}
QPushButton:checked {{ background: {ACCENT_DARK}; color: white; border-color: {ACCENT}; }}
QPushButton:disabled {{ color: #888; border-color: {BORDER}; }}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background: {PANEL2}; border: 1px solid {BORDER}; border-radius: 5px; padding: 4px 6px; }}
QLineEdit:focus, QSpinBox:focus, QComboBox:focus {{ border-color: {ACCENT}; }}
QComboBox QAbstractItemView {{ background: {PANEL}; selection-background-color: {ACCENT_DARK}; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border-radius: 4px; border: 1px solid {BORDER}; background: {PANEL2}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}
QSlider::groove:horizontal {{ height: 4px; background: {BORDER}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT_DARK}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {TEXT}; width: 14px; height: 14px; margin: -6px 0; border-radius: 7px; }}
QSlider::handle:horizontal:hover {{ background: {ACCENT}; }}
QScrollArea, QScrollArea > QWidget > QWidget {{ background: {PANEL}; border: none; }}
QScrollBar:vertical {{ background: transparent; width: 10px; }}
QScrollBar::handle:vertical {{ background: {BORDER}; border-radius: 4px; min-height: 30px; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; }}
QScrollBar::handle:horizontal {{ background: {BORDER}; border-radius: 4px; min-width: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QListView {{ background: {BG}; border: none; outline: 0; }}
QProgressBar {{ background: {PANEL2}; border: none; border-radius: 4px; height: 8px; text-align: center; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 4px; }}
QStatusBar {{ background: {BG}; color: {TEXT_DIM}; }}
QSplitter::handle {{ background: {BG}; }}
QGroupBox {{ border: 1px solid {BORDER}; border-radius: 6px; margin-top: 14px; padding-top: 8px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; color: {TEXT_DIM}; }}
"""

# Only for our own widgets – used in all modes (also on native macOS).
_COMMON = """
QLabel#dim {{ color: {TEXT_DIM}; }}
QLabel#title {{ font-size: 12pt; font-weight: 600; }}
QFrame#panel {{ background: {PANEL}; border-radius: 8px; }}
QFrame#notice {{ background: {NOTICE}; border: 1px solid {ACCENT}; border-radius: 6px; }}
QPushButton#accent {{ background: {ACCENT}; color: {ACCENT_TEXT}; font-weight: 600; border: none;
    border-radius: 6px; padding: 6px 14px; }}
QPushButton#accent:hover {{ background: {ACCENT_DARK}; }}
QPushButton#flat {{ background: transparent; border: none; padding: 4px 6px; }}
QPushButton#flat:hover {{ color: {ACCENT}; }}
QPushButton#section {{ text-align: left; background: transparent; border: none; border-bottom: 1px solid {BORDER};
    border-radius: 0; padding: 8px 4px; font-weight: 600; color: {TEXT}; }}
QPushButton#section:hover {{ color: {ACCENT}; }}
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
                TEXT_DIM=pal.color(QPalette.PlaceholderText).name())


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
    extra = dict(colors, NOTICE="#3b3222" if dark_bg else "#fff4e0",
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
