"""Dark theme (Fusion + stylesheet)."""
from PySide6.QtGui import QColor, QPalette

ACCENT = "#e8a33d"
ACCENT_DARK = "#b97c22"
BG = "#1e1f22"
PANEL = "#26282c"
PANEL2 = "#2e3035"
BORDER = "#3a3d43"
TEXT = "#e6e6e6"
TEXT_DIM = "#9aa0a6"

STYLESHEET = f"""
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
QPushButton:disabled {{ color: #666; border-color: #333; }}
QPushButton#accent {{ background: {ACCENT}; color: #1b1b1b; font-weight: 600; border: none; }}
QPushButton#accent:hover {{ background: #f2b552; }}
QPushButton#flat {{ background: transparent; border: none; padding: 4px 6px; }}
QPushButton#flat:hover {{ color: {ACCENT}; }}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background: {PANEL2}; border: 1px solid {BORDER}; border-radius: 5px; padding: 4px 6px; }}
QLineEdit:focus, QSpinBox:focus, QComboBox:focus {{ border-color: {ACCENT}; }}
QComboBox QAbstractItemView {{ background: {PANEL}; selection-background-color: {ACCENT_DARK}; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border-radius: 4px; border: 1px solid {BORDER}; background: {PANEL2}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; image: none; }}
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
QTabWidget::pane {{ border: 1px solid {BORDER}; border-radius: 6px; }}
QTabBar::tab {{ background: {PANEL}; padding: 6px 14px; border-top-left-radius: 6px; border-top-right-radius: 6px; }}
QTabBar::tab:selected {{ background: {PANEL2}; color: {ACCENT}; }}
QGroupBox {{ border: 1px solid {BORDER}; border-radius: 6px; margin-top: 14px; padding-top: 8px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; color: {TEXT_DIM}; }}
QLabel#dim {{ color: {TEXT_DIM}; }}
QLabel#title {{ font-size: 12pt; font-weight: 600; }}
QFrame#panel {{ background: {PANEL}; border-radius: 8px; }}
QFrame#notice {{ background: #3b3222; border: 1px solid {ACCENT_DARK}; border-radius: 6px; }}
QPushButton#section {{ text-align: left; background: transparent; border: none; border-bottom: 1px solid {BORDER};
    border-radius: 0; padding: 8px 4px; font-weight: 600; }}
QPushButton#section:hover {{ color: {ACCENT}; }}
"""


def apply(app):
    app.setStyle("Fusion")
    pal = QPalette()
    for role, col in [
        (QPalette.Window, BG), (QPalette.WindowText, TEXT), (QPalette.Base, PANEL2),
        (QPalette.AlternateBase, PANEL), (QPalette.Text, TEXT), (QPalette.Button, PANEL2),
        (QPalette.ButtonText, TEXT), (QPalette.Highlight, ACCENT_DARK), (QPalette.HighlightedText, "#ffffff"),
        (QPalette.ToolTipBase, PANEL2), (QPalette.ToolTipText, TEXT), (QPalette.PlaceholderText, TEXT_DIM),
        (QPalette.Link, ACCENT),
    ]:
        pal.setColor(role, QColor(col))
    pal.setColor(QPalette.Disabled, QPalette.Text, QColor("#666"))
    pal.setColor(QPalette.Disabled, QPalette.ButtonText, QColor("#666"))
    app.setPalette(pal)
    app.setStyleSheet(STYLESHEET)
