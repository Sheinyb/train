"""Reusable widgets: value sliders, collapsible sections, histogram, image view."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QCursor, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QSlider,
                               QVBoxLayout, QWidget)

from ..geometry import ASPECTS
from . import theme


def to_qimage(arr: np.ndarray) -> QImage:
    """float 0..1 or uint8 RGB array -> QImage (deep copy, thread safe)."""
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0, 1) * 255 + 0.5).astype(np.uint8)
    arr = np.ascontiguousarray(arr)
    h, w = arr.shape[:2]
    return QImage(arr.data, w, h, 3 * w, QImage.Format_RGB888).copy()


class ValueSlider(QWidget):
    """Label + slider + value; double-click resets to the default.

    ``valueChanged(float)`` while dragging, ``committed()`` once the user is
    done (release, click, keyboard) – used for undo steps.
    """
    valueChanged = Signal(float)
    committed = Signal()

    def __init__(self, label: str, lo: float, hi: float, default: float, step: float = 0.01,
                 fmt=lambda v: f"{v:.2f}", tooltip: str = ""):
        super().__init__()
        self._step, self._default, self._fmt = step, default, fmt
        self.label = QLabel(label)
        self.label.setMinimumWidth(92)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setMinimumWidth(80)
        self.slider.setRange(round(lo / step), round(hi / step))
        self.slider.setValue(round(default / step))
        self.slider.setPageStep(max(1, round((hi - lo) / step / 20)))
        self.value_label = QLabel()
        self.value_label.setObjectName("dim")
        self.value_label.setMinimumWidth(64)
        self.value_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 2, 0, 2)
        lay.addWidget(self.label)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.value_label)
        if tooltip:
            self.setToolTip(tooltip + "\nDoppelklick: zurücksetzen")
        self.slider.valueChanged.connect(self._changed)
        self.slider.sliderReleased.connect(self.committed)
        self.slider.actionTriggered.connect(lambda a: None if self.slider.isSliderDown() else self._later_commit())
        self._update_label()

    def _later_commit(self):
        from PySide6.QtCore import QTimer

        QTimer.singleShot(0, self.committed.emit)

    def _changed(self, _):
        self._update_label()
        self.valueChanged.emit(self.value())

    def _update_label(self):
        self.value_label.setText(self._fmt(self.value()))

    def value(self) -> float:
        return self.slider.value() * self._step

    def setValue(self, v: float, emit: bool = False):
        old = self.slider.blockSignals(not emit)
        self.slider.setValue(round(v / self._step))
        self.slider.blockSignals(old)
        self._update_label()

    def mouseDoubleClickEvent(self, e):
        self.setValue(self._default, emit=True)
        self.committed.emit()


class Section(QWidget):
    """Collapsible panel section."""

    def __init__(self, title: str, expanded: bool = True):
        super().__init__()
        self.button = QPushButton()
        self.button.setObjectName("section")
        self.button.setCheckable(True)
        self.button.setChecked(expanded)
        self.button.setCursor(Qt.PointingHandCursor)
        self._title = title
        self.body = QWidget()
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(10, 2, 8, 10)
        self.body_layout.setSpacing(2)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.button)
        lay.addWidget(self.body)
        self.button.toggled.connect(self._toggle)
        self._toggle(expanded)

    def _toggle(self, on):
        self.button.setText(f"{self._title}   {'▾' if on else '◂'}")
        self.body.setVisible(on)

    def add(self, w):
        self.body_layout.addWidget(w)
        return w

    def add_layout(self, lay):
        self.body_layout.addLayout(lay)
        return lay


class Histogram(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(90)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._h = None
        self._clip = (0.0, 0.0)

    def sizeHint(self):
        return QSize(260, 96)

    def set_data(self, hist, clip=(0.0, 0.0)):
        self._h, self._clip = hist, clip
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = self.rect().adjusted(0, 0, -1, -1)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(theme.PANEL2))
        p.drawRoundedRect(r, 6, 6)
        if self._h is None:
            return
        h = self._h
        peak = max(float(np.percentile(h[:, 2:-2], 99.5)) if h.shape[1] > 4 else 1.0, 1e-9)
        colors = [QColor(230, 80, 80, 110), QColor(90, 200, 90, 110), QColor(90, 140, 240, 110),
                  QColor(220, 220, 220, 90)]
        p.setCompositionMode(QPainter.CompositionMode_Plus)
        for ch in range(h.shape[0]):
            path = QPainterPath(QPointF(r.left(), r.bottom()))
            n = h.shape[1]
            for i in range(n):
                x = r.left() + r.width() * i / (n - 1)
                y = r.bottom() - min(1.0, h[ch, i] / peak) * (r.height() - 4)
                path.lineTo(x, y)
            path.lineTo(r.right(), r.bottom())
            path.closeSubpath()
            p.setBrush(colors[ch])
            p.drawPath(path)
        p.setCompositionMode(QPainter.CompositionMode_SourceOver)
        # clipping warnings
        for frac, x in ((self._clip[0], r.left() + 3), (self._clip[1], r.right() - 9)):
            if frac > 0.002:
                p.setBrush(QColor(theme.ACCENT))
                p.drawEllipse(QRectF(x, r.top() + 4, 6, 6))


def histogram(img: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]:
    small = img[::4, ::4] if img.shape[0] * img.shape[1] > 400_000 else img
    u8 = (np.clip(small, 0, 1) * 255).astype(np.uint8).reshape(-1, 3)
    lum = (0.2126 * u8[:, 0] + 0.7152 * u8[:, 1] + 0.0722 * u8[:, 2]).astype(np.uint8)
    hs = [np.bincount(u8[:, c], minlength=256) for c in range(3)] + [np.bincount(lum, minlength=256)]
    h = np.sqrt(np.array(hs, np.float32))  # sqrt scale: easier to read
    n = max(1, lum.size)
    return h, (float((u8.max(1) <= 1).sum()) / n, float((u8.max(1) >= 254).sum()) / n)


class ImageView(QWidget):
    """Shows an image scaled to fit.

    Modes: normal (click -> ``clicked``), crop editing (drag a rectangle,
    move it or resize it at the corners), pipette (click -> ``picked``).
    With ``set_split`` the left part shows the "before" image, divided by a
    line that can be dragged (Lightroom's split before/after view).
    """
    clicked = Signal(float, float)
    picked = Signal(float, float)
    cropChanged = Signal(object)
    splitMoved = Signal(float)

    def __init__(self):
        super().__init__()
        self._img: QImage | None = None
        self._text = ""
        self._marker = None
        self.mode = "normal"
        self.crop = None            # normalised (x, y, w, h)
        self.aspect = None          # ratio w/h in pixels or None
        self._drag = None
        self.setMinimumSize(320, 240)
        self.setMouseTracking(True)
        self.label = ""
        self._split_img: QImage | None = None
        self.split = 0.5               # position of the divider (0..1)
        self._split_drag = False

    def set_split(self, before: QImage | None, pos: float | None = None):
        """Split view: ``before`` left of the divider, None switches it off."""
        self._split_img = before
        if pos is not None:
            self.split = min(max(pos, 0.0), 1.0)
        self.update()

    def _split_active(self) -> bool:
        return (self._split_img is not None and self._img is not None and self.mode == "normal"
                and self._split_img.size() == self._img.size())

    def set_image(self, img: QImage | None, marker=None):
        self._img, self._marker = img, marker
        self.update()

    def set_text(self, text: str):
        self._text = text
        self._img = None
        self.update()

    def set_mode(self, mode: str):
        self.mode = mode
        self.setCursor(Qt.CrossCursor if mode in ("pipette", "crop") else Qt.ArrowCursor)
        self.update()

    def set_aspect(self, name: str):
        r = ASPECTS.get(name)
        if r == "orig" and self._img is not None:
            r = self._img.width() / max(1, self._img.height())
        self.aspect = r if isinstance(r, float) else None

    def target(self) -> QRectF | None:
        if self._img is None or self._img.width() == 0:
            return None
        w, h = self._img.width(), self._img.height()
        s = min((self.width() - 16) / w, (self.height() - 16) / h)
        return QRectF((self.width() - w * s) / 2, (self.height() - h * s) / 2, w * s, h * s)

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(theme.VIEW or theme.BG))
        t = self.target()
        if t is None:
            p.setPen(QColor(theme.TEXT_DIM))
            p.drawText(self.rect().adjusted(20, 20, -20, -20), Qt.AlignCenter | Qt.TextWordWrap, self._text)
            return
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.drawImage(t, self._img)
        if self._split_active():
            sx = t.left() + t.width() * self.split
            src_w = self._img.width() * self.split
            p.drawImage(QRectF(t.left(), t.top(), sx - t.left(), t.height()), self._split_img,
                        QRectF(0, 0, src_w, self._img.height()))
            p.setPen(QPen(QColor(255, 255, 255, 220), 1.5))
            p.drawLine(QPointF(sx, t.top()), QPointF(sx, t.bottom()))
            p.setBrush(QColor(255, 255, 255, 230))
            p.setPen(Qt.NoPen)
            cy = t.center().y()
            p.drawEllipse(QPointF(sx, cy), 9, 9)
            p.setPen(QPen(QColor(40, 40, 40), 1.5))
            p.drawLine(QPointF(sx - 4, cy), QPointF(sx - 1, cy - 3))
            p.drawLine(QPointF(sx - 4, cy), QPointF(sx - 1, cy + 3))
            p.drawLine(QPointF(sx + 4, cy), QPointF(sx + 1, cy - 3))
            p.drawLine(QPointF(sx + 4, cy), QPointF(sx + 1, cy + 3))
            fm = p.fontMetrics()
            for text, right in (("Vorher", False), ("Nachher", True)):
                bw = fm.horizontalAdvance(text) + 14
                x = sx + 8 if right else sx - 8 - bw
                br = QRectF(x, t.top() + 8, bw, fm.height() + 6)
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(0, 0, 0, 150))
                p.drawRoundedRect(br, 4, 4)
                p.setPen(QColor(theme.TEXT))
                p.drawText(br, Qt.AlignCenter, text)
        if self.label:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(0, 0, 0, 150))
            fm = p.fontMetrics()
            br = QRectF(t.left() + 8, t.top() + 8, fm.horizontalAdvance(self.label) + 16, fm.height() + 8)
            p.drawRoundedRect(br, 4, 4)
            p.setPen(QColor(theme.TEXT))
            p.drawText(br, Qt.AlignCenter, self.label)
        if self.mode == "crop" and self.crop:
            x, y, w, h = self.crop
            cr = QRectF(t.x() + x * t.width(), t.y() + y * t.height(), w * t.width(), h * t.height())
            shade = QPainterPath()
            shade.addRect(t)
            inner = QPainterPath()
            inner.addRect(cr)
            p.fillPath(shade.subtracted(inner), QColor(0, 0, 0, 140))
            p.setPen(QPen(QColor(255, 255, 255, 90), 1))
            for i in (1, 2):  # rule of thirds
                p.drawLine(QPointF(cr.left() + cr.width() * i / 3, cr.top()),
                           QPointF(cr.left() + cr.width() * i / 3, cr.bottom()))
                p.drawLine(QPointF(cr.left(), cr.top() + cr.height() * i / 3),
                           QPointF(cr.right(), cr.top() + cr.height() * i / 3))
            p.setPen(QPen(QColor(theme.ACCENT), 2))
            p.setBrush(Qt.NoBrush)
            p.drawRect(cr)
            p.setBrush(QColor(theme.ACCENT))
            for c in (cr.topLeft(), cr.topRight(), cr.bottomLeft(), cr.bottomRight()):
                p.drawRect(QRectF(c.x() - 5, c.y() - 5, 10, 10))

    def _rel(self, pos) -> tuple[float, float] | None:
        t = self.target()
        if t is None:
            return None
        return ((pos.x() - t.x()) / t.width(), (pos.y() - t.y()) / t.height())

    def mousePressEvent(self, e):
        rel = self._rel(e.position())
        if rel is None or e.button() != Qt.LeftButton:
            return
        x, y = rel
        if self._split_active() and abs((x - self.split) * self.target().width()) < 14:
            self._split_drag = True
            return
        if self.mode == "pipette":
            if 0 <= x <= 1 and 0 <= y <= 1:
                self.picked.emit(x, y)
            return
        if self.mode != "crop":
            if 0 <= x <= 1 and 0 <= y <= 1:
                self.clicked.emit(x, y)
            return
        x, y = min(max(x, 0), 1), min(max(y, 0), 1)
        c = self.crop or (0, 0, 1, 1)
        corners = {"tl": (c[0], c[1]), "tr": (c[0] + c[2], c[1]), "bl": (c[0], c[1] + c[3]),
                   "br": (c[0] + c[2], c[1] + c[3])}
        t = self.target()
        for name, (cx, cy) in corners.items():
            if abs((cx - x) * t.width()) < 12 and abs((cy - y) * t.height()) < 12:
                opp = {"tl": "br", "tr": "bl", "bl": "tr", "br": "tl"}[name]
                self._drag = ("resize", corners[opp])
                return
        if c[0] <= x <= c[0] + c[2] and c[1] <= y <= c[1] + c[3] and self.crop:
            self._drag = ("move", (x - c[0], y - c[1]))
        else:
            self._drag = ("resize", (x, y))

    def mouseMoveEvent(self, e):
        rel = self._rel(e.position())
        if self._split_drag and rel is not None:
            self.split = min(max(rel[0], 0.0), 1.0)
            self.update()
            return
        if self._split_active() and rel is not None and self._drag is None and self.mode == "normal":
            near = abs((rel[0] - self.split) * self.target().width()) < 14
            self.setCursor(Qt.SplitHCursor if near else Qt.ArrowCursor)
        if self.mode == "crop" and rel is not None and self._drag is None:
            c = self.crop or (0, 0, 1, 1)
            t = self.target()
            near = any(abs((cx - rel[0]) * t.width()) < 12 and abs((cy - rel[1]) * t.height()) < 12
                       for cx, cy in ((c[0], c[1]), (c[0] + c[2], c[1]), (c[0], c[1] + c[3]),
                                      (c[0] + c[2], c[1] + c[3])))
            inside = c[0] <= rel[0] <= c[0] + c[2] and c[1] <= rel[1] <= c[1] + c[3]
            self.setCursor(Qt.SizeAllCursor if near else Qt.OpenHandCursor if inside else Qt.CrossCursor)
        if self._drag is None or rel is None:
            return
        x, y = min(max(rel[0], 0), 1), min(max(rel[1], 0), 1)
        kind, ref = self._drag
        if kind == "move":
            c = self.crop
            nx = min(max(x - ref[0], 0), 1 - c[2])
            ny = min(max(y - ref[1], 0), 1 - c[3])
            self.crop = (nx, ny, c[2], c[3])
        else:
            ax, ay = ref
            w, h = abs(x - ax), abs(y - ay)
            if self.aspect and self._img is not None:
                # ratio in normalised units
                r = self.aspect * self._img.height() / self._img.width()
                if w / max(h, 1e-6) > r:
                    w = h * r
                else:
                    h = w / r
                w = min(w, ax if x < ax else 1 - ax)
                h = min(h, ay if y < ay else 1 - ay)
                if w / max(h, 1e-6) > r:
                    w = h * r
                else:
                    h = w / r
            nx = ax - w if x < ax else ax
            ny = ay - h if y < ay else ay
            self.crop = (nx, ny, w, h)
        self.update()

    def mouseReleaseEvent(self, e):
        if self._split_drag:
            self._split_drag = False
            self.splitMoved.emit(self.split)
            return
        if self._drag is not None:
            self._drag = None
            if self.crop and (self.crop[2] < 0.02 or self.crop[3] < 0.02):
                self.crop = None
            self.cropChanged.emit(self.crop)
            self.update()


class Notice(QFrame):
    """Dismissable notification bar with an action button."""
    accepted = Signal()

    def __init__(self):
        super().__init__()
        self.setObjectName("notice")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 6, 6, 6)
        self.text = QLabel()
        self.button = QPushButton()
        self.button.setObjectName("accent")
        close = QPushButton("✕")
        close.setObjectName("flat")
        lay.addWidget(self.text, 1)
        lay.addWidget(self.button)
        lay.addWidget(close)
        self.button.clicked.connect(lambda: (self.hide(), self.accepted.emit()))
        close.clicked.connect(self.hide)
        self.hide()

    def show_message(self, text: str, button: str):
        self.text.setText(text)
        self.button.setText(button)
        self.show()


def busy_cursor(on: bool):
    from PySide6.QtWidgets import QApplication

    if on:
        QApplication.setOverrideCursor(QCursor(Qt.BusyCursor))
    else:
        QApplication.restoreOverrideCursor()


class CurveEditor(QWidget):
    """Tone curve: click to add a point, drag to move, double-click or
    right-click a point to remove it. ``changed`` while dragging,
    ``committed`` on release."""
    changed = Signal(object)
    committed = Signal()

    def __init__(self):
        super().__init__()
        self.setMinimumSize(220, 220)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.points = [(0.0, 0.0), (1.0, 1.0)]
        self._drag = None
        self._hist = None
        self.setMouseTracking(True)

    def sizeHint(self):
        return QSize(260, 240)

    def heightForWidth(self, w):
        return w

    def set_points(self, pts):
        self.points = [tuple(p) for p in pts] if pts else [(0.0, 0.0), (1.0, 1.0)]
        self.update()

    def set_histogram(self, hist):
        self._hist = hist
        self.update()

    def _area(self) -> QRectF:
        s = min(self.width(), self.height()) - 12
        return QRectF((self.width() - s) / 2, 6, s, s)

    def _to_px(self, p):
        a = self._area()
        return QPointF(a.left() + p[0] * a.width(), a.bottom() - p[1] * a.height())

    def _from_px(self, pos):
        a = self._area()
        return (min(max((pos.x() - a.left()) / a.width(), 0.0), 1.0),
                min(max((a.bottom() - pos.y()) / a.height(), 0.0), 1.0))

    def _hit(self, pos):
        for i, p in enumerate(self.points):
            q = self._to_px(p)
            if abs(q.x() - pos.x()) < 9 and abs(q.y() - pos.y()) < 9:
                return i
        return None

    def paintEvent(self, _):
        from ..color import curve_table

        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        a = self._area()
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(theme.PANEL2))
        p.drawRoundedRect(a, 4, 4)
        if self._hist is not None:
            h = self._hist[3] if self._hist.shape[0] > 3 else self._hist.mean(0)
            peak = max(float(np.percentile(h, 99)), 1e-6)
            path = QPainterPath(QPointF(a.left(), a.bottom()))
            for i, v in enumerate(h):
                path.lineTo(a.left() + a.width() * i / (len(h) - 1), a.bottom() - min(1, v / peak) * a.height() * 0.9)
            path.lineTo(a.right(), a.bottom())
            c = QColor(theme.TEXT_DIM)
            c.setAlpha(70)
            p.fillPath(path, c)
        p.setPen(QPen(QColor(theme.BORDER), 1))
        for i in (1, 2, 3):
            p.drawLine(QPointF(a.left() + a.width() * i / 4, a.top()), QPointF(a.left() + a.width() * i / 4, a.bottom()))
            p.drawLine(QPointF(a.left(), a.top() + a.height() * i / 4), QPointF(a.right(), a.top() + a.height() * i / 4))
        p.setPen(QPen(QColor(theme.TEXT_DIM), 1, Qt.DashLine))
        p.drawLine(a.bottomLeft(), a.topRight())
        table = curve_table(self.points, 256)
        if table is None:
            table = np.linspace(0, 1, 256)
        path = QPainterPath(self._to_px((0, table[0])))
        for i, v in enumerate(table):
            path.lineTo(self._to_px((i / 255, float(v))))
        p.setPen(QPen(QColor(theme.ACCENT), 2))
        p.setBrush(Qt.NoBrush)
        p.drawPath(path)
        p.setBrush(QColor(theme.TEXT))
        p.setPen(QPen(QColor(theme.ACCENT), 1.5))
        for pt in self.points:
            p.drawEllipse(self._to_px(pt), 4.5, 4.5)

    def mousePressEvent(self, e):
        pos = e.position()
        i = self._hit(pos)
        if e.button() == Qt.RightButton:
            if i is not None and 0 < i < len(self.points) - 1:
                del self.points[i]
                self._emit(True)
            return
        if i is None:
            pt = self._from_px(pos)
            self.points.append(pt)
            self.points.sort()
            i = self.points.index(pt)
        self._drag = i
        self._emit(False)

    def mouseMoveEvent(self, e):
        if self._drag is None:
            self.setCursor(Qt.PointingHandCursor if self._hit(e.position()) is not None else Qt.CrossCursor)
            return
        x, y = self._from_px(e.position())
        i = self._drag
        lo = self.points[i - 1][0] + 0.01 if i > 0 else 0.0
        hi = self.points[i + 1][0] - 0.01 if i < len(self.points) - 1 else 1.0
        if i == 0:
            x = 0.0 if len(self.points) > 1 and self.points[0][0] == 0.0 else min(x, hi)
        elif i == len(self.points) - 1:
            x = 1.0 if self.points[-1][0] == 1.0 else max(x, lo)
        else:
            x = min(max(x, lo), hi)
        self.points[i] = (x, y)
        self._emit(False)

    def mouseReleaseEvent(self, e):
        if self._split_drag:
            self._split_drag = False
            self.splitMoved.emit(self.split)
            return
        if self._drag is not None:
            self._drag = None
            self._emit(True)

    def mouseDoubleClickEvent(self, e):
        i = self._hit(e.position())
        if i is not None and 0 < i < len(self.points) - 1:
            del self.points[i]
            self._emit(True)
        elif i is None and len(self.points) > 2:
            pass

    def reset(self):
        self.points = [(0.0, 0.0), (1.0, 1.0)]
        self._emit(True)

    def _emit(self, commit):
        self.update()
        self.changed.emit(list(self.points))
        if commit:
            self.committed.emit()
