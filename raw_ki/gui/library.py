"""Photo library: items with per-photo state, gallery model, filter, delegate."""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from PySide6.QtCore import (QAbstractListModel, QModelIndex, QObject, QRect, QRectF, QSize,
                            QSortFilterProxyModel, Qt, Signal)
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import QStyle, QStyledItemDelegate

from ..metadata import PhotoInfo, read_info
from ..raw_io import is_supported, load_thumbnail
from ..settings import PhotoState, Settings, SidecarStore
from . import theme
from .widgets import to_qimage

log = logging.getLogger(__name__)
ItemRole = Qt.UserRole + 1


@dataclass
class PhotoItem:
    path: Path
    state: PhotoState = field(default_factory=PhotoState)
    info: PhotoInfo | None = None
    thumb: QImage | None = None
    thumb_requested: bool = False
    busy: str = ""          # e.g. "Export …"
    error: str = ""
    series: object = None   # series.SeriesInfo

    @property
    def name(self):
        return self.path.name

    @property
    def sort_date(self):
        return self.info.date.timestamp() if self.info and self.info.date else 0.0


class Library(QObject):
    """All photos of the session; owns per-photo settings (sidecars)."""
    itemsAdded = Signal(int)
    itemChanged = Signal(object)     # PhotoItem
    thumbReady = Signal(object)      # PhotoItem
    _thumbLoaded = Signal(object, object, object)

    def __init__(self, sidecars: SidecarStore, default_settings=lambda: Settings()):
        super().__init__()
        self.items: list[PhotoItem] = []
        self._by_path: dict[str, PhotoItem] = {}
        self.sidecars = sidecars
        self.default_settings = default_settings
        self._pool = ThreadPoolExecutor(3, thread_name_prefix="thumb")
        self._thumbLoaded.connect(self._on_thumb)

    def find(self, path) -> PhotoItem | None:
        return self._by_path.get(_key(path))

    def add_paths(self, paths) -> list[PhotoItem]:
        new: list[PhotoItem] = []
        for p in paths:
            p = Path(p)
            try:
                if p.is_dir():
                    cands = sorted((x for x in p.iterdir() if x.is_file() and is_supported(x)),
                                   key=lambda x: x.name.lower())
                elif p.is_file() and is_supported(p):
                    cands = [p]
                else:
                    cands = []
            except OSError as e:
                log.warning("Ordner %s nicht lesbar: %s", p, e)
                continue
            for c in cands:
                k = _key(c)
                if k in self._by_path:
                    continue
                item = PhotoItem(c, self.sidecars.load(c, self.default_settings()))
                self.items.append(item)
                self._by_path[k] = item
                new.append(item)
        if new:
            self.itemsAdded.emit(len(new))
        return new

    def remove(self, items):
        rm = {id(i) for i in items}
        self.items = [i for i in self.items if id(i) not in rm]
        self._by_path = {_key(i.path): i for i in self.items}
        self.itemsAdded.emit(0)

    def clear(self):
        self.items.clear()
        self._by_path.clear()
        self.itemsAdded.emit(0)

    def save_state(self, item: PhotoItem):
        item.state.edited = not item.state.settings.is_default() or item.state.edited
        self.sidecars.save(item.path, item.state)
        self.itemChanged.emit(item)

    def set_settings(self, item: PhotoItem, s: Settings):
        item.state.settings = s
        item.state.edited = True
        self.save_state(item)

    def set_rating(self, item: PhotoItem, rating: int):
        item.state.rating = max(-1, min(5, rating))
        self.save_state(item)

    def request_thumb(self, item: PhotoItem):
        if item.thumb_requested:
            return
        item.thumb_requested = True
        self._pool.submit(self._load_thumb, item)

    def _load_thumb(self, item: PhotoItem):
        try:
            info = item.info or read_info(item.path)
            arr = load_thumbnail(item.path, 360, info.orientation)
            img = to_qimage(arr) if arr is not None else None
            self._thumbLoaded.emit(item, info, img)
        except Exception as e:  # never let a broken file kill the pool
            log.warning("Miniatur für %s fehlgeschlagen: %s", item.path, e)
            self._thumbLoaded.emit(item, item.info, None)

    def _on_thumb(self, item, info, img):
        item.info = info or item.info
        item.thumb = img
        if img is None:
            item.error = item.error or "Keine Vorschau"
        self.thumbReady.emit(item)

    def shutdown(self):
        self._pool.shutdown(wait=False, cancel_futures=True)


def _key(p) -> str:
    try:
        return str(Path(p).resolve()).lower()
    except OSError:
        return str(p).lower()


class GalleryModel(QAbstractListModel):
    def __init__(self, lib: Library):
        super().__init__()
        self.lib = lib
        lib.itemsAdded.connect(self._reset)
        lib.itemChanged.connect(self._changed)
        lib.thumbReady.connect(self._changed)

    def _reset(self, _n=0):
        self.beginResetModel()
        self.endResetModel()

    def _changed(self, item):
        try:
            row = self.lib.items.index(item)
        except ValueError:
            return
        idx = self.index(row)
        self.dataChanged.emit(idx, idx)

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.lib.items)

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid() or index.row() >= len(self.lib.items):
            return None
        item = self.lib.items[index.row()]
        if role == Qt.DisplayRole:
            return item.name
        if role == ItemRole:
            return item
        if role == Qt.ToolTipRole:
            lines = [str(item.path)]
            if item.info:
                lines += [x for x in (item.info.camera, item.info.lens, item.info.exposure_text()) if x]
            if item.state.exported:
                lines.append(f"Exportiert: {item.state.exported}")
            if item.series is not None:
                sr = item.series
                lines.append(f"Serie {sr.group}, Foto {sr.index}/{sr.size} – Schärfe {sr.sharpness * 100:.0f} %"
                             + (" (schärfstes)" if sr.best else ""))
            if item.error:
                lines.append(item.error)
            return "\n".join(lines)
        return None


class GalleryFilter(QSortFilterProxyModel):
    def __init__(self):
        super().__init__()
        self.min_rating = 0
        self.show_rejected = True
        self.text = ""
        self.sort_key = "name"
        self.best_of_series = False

    def set_filter(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)
        self.invalidate()
        self.sort(0)

    def filterAcceptsRow(self, row, parent):
        item: PhotoItem = self.sourceModel().index(row, 0, parent).data(ItemRole)
        if item is None:
            return False
        r = item.state.rating
        if r < 0 and not self.show_rejected:
            return False
        if self.min_rating > 0 and r < self.min_rating:
            return False
        if self.text and self.text.lower() not in str(item.path).lower():
            return False
        if self.best_of_series and item.series is not None and not item.series.best:
            return False
        return True

    def lessThan(self, a, b):
        ia, ib = a.data(ItemRole), b.data(ItemRole)
        if self.sort_key == "date":
            return (ia.sort_date, ia.name.lower()) < (ib.sort_date, ib.name.lower())
        if self.sort_key == "rating":
            return (-ia.state.rating, ia.name.lower()) < (-ib.state.rating, ib.name.lower())
        return (str(ia.path.parent).lower(), ia.name.lower()) < (str(ib.path.parent).lower(), ib.name.lower())


class GalleryDelegate(QStyledItemDelegate):
    def __init__(self, lib: Library, compact: bool = False):
        super().__init__()
        self.lib = lib
        self.compact = compact
        self.size = 200 if not compact else 110

    def sizeHint(self, option, index):
        if self.compact:
            return QSize(self.size, self.size - 18)
        return QSize(self.size, int(self.size * 0.82) + 46)

    def paint(self, p: QPainter, option, index):
        item: PhotoItem = index.data(ItemRole)
        if item is None:
            return
        if item.thumb is None:
            self.lib.request_thumb(item)
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        r = QRectF(option.rect).adjusted(4, 4, -4, -4)
        selected = option.state & QStyle.State_Selected
        hover = option.state & QStyle.State_MouseOver
        # Lightroom-like grid cell: grey tile, lighter when selected/hovered
        p.setPen(QPen(QColor(theme.HEADER or theme.ACCENT), 1.5) if selected else Qt.NoPen)
        p.setBrush(QColor((theme.CHECKED or theme.PANEL2) if selected else
                          (theme.HOVER or theme.PANEL2) if hover else theme.PANEL2))
        p.drawRoundedRect(r, 3, 3)
        text_h = 0 if self.compact else 40
        img_r = r.adjusted(6, 6, -6, -6 - text_h)
        if item.thumb is not None and not item.thumb.isNull():
            tw, th = item.thumb.width(), item.thumb.height()
            s = min(img_r.width() / tw, img_r.height() / th)
            tr = QRectF(img_r.center().x() - tw * s / 2, img_r.center().y() - th * s / 2, tw * s, th * s)
            p.drawImage(tr, item.thumb)
            if item.state.rating < 0:
                p.fillRect(tr, QColor(0, 0, 0, 150))
        else:
            p.setPen(QColor(theme.TEXT_DIM))
            p.drawText(img_r, Qt.AlignCenter, "⚠ " + item.error if item.error else "…")
        # badges (top right)
        badges = []
        if item.state.rating < 0:
            badges.append(("✖", "#d9534f"))
        if item.state.edited:
            badges.append(("✎", theme.ACCENT))
        if item.state.exported:
            badges.append(("✔", "#5cb85c"))
        if item.busy:
            badges.append(("⏳", theme.TEXT))
        if item.series is not None:
            badges.append(("◎" if item.series.best else f"{item.series.index}", theme.ACCENT if item.series.best
                           else theme.TEXT_DIM))
        f = QFont(p.font())
        f.setPointSizeF(9)
        p.setFont(f)
        x = img_r.right() - 4
        for sym, col in badges:
            br = QRectF(x - 20, img_r.top() + 4, 20, 20)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(0, 0, 0, 160))
            p.drawEllipse(br)
            p.setPen(QColor(col))
            p.drawText(br, Qt.AlignCenter, sym)
            x -= 24
        if not self.compact:
            tr = QRectF(r.left() + 8, r.bottom() - text_h, r.width() - 16, 20)
            p.setPen(QColor(theme.TEXT))
            p.drawText(tr, Qt.AlignLeft | Qt.AlignVCenter,
                       p.fontMetrics().elidedText(item.name, Qt.ElideMiddle, int(tr.width())))
            sr = QRectF(r.left() + 8, r.bottom() - 20, r.width() - 16, 16)
            rating = max(item.state.rating, 0)
            p.setPen(QColor(theme.HEADER or theme.TEXT))
            p.drawText(sr, Qt.AlignLeft | Qt.AlignVCenter, "★" * rating)
            p.setPen(QColor(theme.TEXT_DIM))
            p.drawText(sr.adjusted(p.fontMetrics().horizontalAdvance("★" * rating), 0, 0, 0),
                       Qt.AlignLeft | Qt.AlignVCenter, "★" * (5 - rating))
            right = f"ISO {item.info.iso}" if item.info and item.info.iso else ""
            if item.series is not None:
                right = f"Serie {item.series.group} · {item.series.index}/{item.series.size}"
            if right:
                p.setPen(QColor(theme.TEXT_DIM))
                p.drawText(sr, Qt.AlignRight | Qt.AlignVCenter, right)
        elif item.state.rating > 0:
            p.setPen(QColor(theme.HEADER or theme.TEXT))
            p.drawText(QRect(int(r.left()) + 8, int(r.bottom()) - 20, int(r.width()), 16),
                       Qt.AlignLeft, "★" * item.state.rating)
        p.restore()
