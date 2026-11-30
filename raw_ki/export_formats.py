"""Export formats with a short quality description for the user."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

from .raw_io import _atomic, srgb_icc, to_uint8

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ExportFormat:
    key: str
    label: str
    ext: str
    bits: str
    lossy: bool          # uses the quality setting
    info: str            # shown in the export dialog
    writer: Callable

    def available(self) -> bool:
        try:
            return _AVAILABLE[self.key]()
        except Exception:
            return False


# --------------------------------------------------------------------------
# writers: (img float 0..1, path, quality, exif) -> None
# --------------------------------------------------------------------------
def _pil_writer(fmt: str, **fixed):
    def write(img, path, quality, exif):
        im = Image.fromarray(to_uint8(img), "RGB")
        kw = dict(fixed)
        if "quality" not in kw and quality is not None:
            kw["quality"] = int(quality)
        if fmt == "JPEG":
            kw.update(optimize=True, subsampling=0 if quality >= 90 else 2, progressive=True)
        if fmt == "WEBP" and quality >= 100:
            kw.update(lossless=True, quality=100, method=6)
        if fmt == "JXL" and quality >= 100:
            kw.update(lossless=True)
        if fmt == "JPEG2000":
            kw.pop("quality", None)
            if quality < 100:  # 100 = lossless, otherwise PSNR target
                kw.update(quality_mode="dB", quality_layers=[30 + quality * 0.2])
            kw.update(irreversible=quality < 100)
        try:
            im.save(path, fmt, icc_profile=srgb_icc(), exif=exif or b"", **kw)
        except (TypeError, ValueError, KeyError):
            im.save(path, fmt, **kw)  # format without ICC/EXIF support
        except OSError:
            if fmt != "JPEG" or not (kw.get("optimize") or kw.get("progressive")):
                raise
            # Pillow ≥ 13 reserves only ~1 byte/pixel for optimised/progressive
            # JPEGs; very detailed or noisy photos at 4:4:4 do not fit
            # ("Suspension not allowed here"). Baseline JPEG streams instead.
            kw.update(optimize=False, progressive=False)
            im.save(path, fmt, icc_profile=srgb_icc(), exif=exif or b"", **kw)
    return write


def _heic(img, path, quality, exif):
    import pillow_heif

    data = (np.clip(img, 0, 1) * 65535 + 0.5).astype(np.uint16)
    h = pillow_heif.from_bytes(mode="RGB;16", size=(data.shape[1], data.shape[0]), data=data.tobytes())
    kw = {"quality": -1 if quality >= 100 else int(quality)}
    if exif:
        kw["exif"] = exif
    h.save(str(path), format="HEIF", **kw)


def _png16(img, path, quality, exif):
    import cv2

    data = (np.clip(img, 0, 1) * 65535 + 0.5).astype(np.uint16)
    ok, buf = cv2.imencode(".png", np.ascontiguousarray(data[..., ::-1]), [cv2.IMWRITE_PNG_COMPRESSION, 6])
    if not ok:
        raise OSError("PNG konnte nicht kodiert werden")
    with open(path, "wb") as f:
        f.write(buf.tobytes())


def _tiff(bits: int):
    def write(img, path, quality, exif):
        import tifffile

        if bits == 8:
            data = to_uint8(img)
        elif bits == 16:
            data = (np.clip(img, 0, 1) * 65535 + 0.5).astype(np.uint16)
        else:  # 32-bit float, linear light (for HDR / compositing)
            from .color import srgb_to_linear

            data = srgb_to_linear(img).astype(np.float32)
        extratags = [] if bits == 32 else [(34675, "B", len(srgb_icc()), srgb_icc(), True)]
        tifffile.imwrite(path, data, photometric="rgb", compression="zlib", extratags=extratags)
    return write


def _check_module(name):
    def check():
        __import__(name)
        return True
    return check


def _check_pil(fmt):
    def check():
        _register_plugins()
        return fmt in Image.SAVE
    return check


_PLUGINS_DONE = False


def _register_plugins():
    global _PLUGINS_DONE
    if _PLUGINS_DONE:
        return
    _PLUGINS_DONE = True
    Image.init()
    try:
        import pillow_heif

        pillow_heif.register_heif_opener()
    except Exception:
        pass
    try:
        import importlib

        importlib.import_module("pillow_jxl")  # registers the JXL plugin
    except Exception:
        pass


FORMATS: dict[str, ExportFormat] = {f.key: f for f in [
    ExportFormat("JPG", "JPEG", "jpg", "8 Bit", True,
                 "Der Standard – öffnet überall (Web, Handy, Druckdienste). Verlustbehaftet: bei Qualität 90–95 "
                 "praktisch nicht vom Original zu unterscheiden, ca. 5–12 MB bei 26 MP. Nur 8 Bit, daher bei "
                 "starker Nachbearbeitung Gefahr von Tonwertabrissen.", _pil_writer("JPEG")),
    ExportFormat("HEIC", "HEIC / HEIF", "heic", "10 Bit", True,
                 "Apple-Standard (iPhone, macOS, iOS). Bei gleicher Qualität etwa halb so groß wie JPEG, 10 Bit "
                 "für feinere Verläufe. Windows braucht die kostenlose „HEIF-Erweiterung“, manche Web-Dienste "
                 "akzeptieren es nicht.", _heic),
    ExportFormat("AVIF", "AVIF", "avif", "8 Bit", True,
                 "Modernes Web-Format: sehr kleine Dateien (oft 30–50 % von JPEG) bei guter Qualität. Von allen "
                 "aktuellen Browsern unterstützt, in älteren Programmen nicht. Feine Strukturen werden bei "
                 "niedriger Qualität etwas geglättet.", _pil_writer("AVIF")),
    ExportFormat("JXL", "JPEG XL", "jxl", "8 Bit", True,
                 "Nachfolger von JPEG: deutlich kleiner bei gleicher Qualität, bei Qualität 100 verlustfrei. "
                 "Unterstützt von macOS/iOS (Safari, Fotos), Photoshop, Lightroom; unter Windows nur mit Zusatz.",
                 _pil_writer("JXL")),
    ExportFormat("WEBP", "WebP", "webp", "8 Bit", True,
                 "Web-Format von Google: ca. 25–35 % kleiner als JPEG, bei Qualität 100 verlustfrei. Ideal für "
                 "Webseiten; Fotolabore und Bildbearbeitungen unterstützen es teils nicht.", _pil_writer("WEBP")),
    ExportFormat("PNG8", "PNG (8 Bit)", "png", "8 Bit", False,
                 "Verlustfrei, überall lesbar. Für Fotos sehr groß (ca. 40–60 MB bei 26 MP) ohne Qualitätsvorteil "
                 "gegenüber JPEG 100 – eher für Grafiken/Screenshots.", _pil_writer("PNG", optimize=False)),
    ExportFormat("PNG16", "PNG (16 Bit)", "png", "16 Bit", False,
                 "Verlustfrei mit 16 Bit Farbtiefe – volle Qualität für die Weiterbearbeitung, sehr große Dateien "
                 "(ca. 80–120 MB). Gut als Austauschformat, wenn TIFF nicht geht.", _png16),
    ExportFormat("TIFF8", "TIFF (8 Bit)", "tif", "8 Bit", False,
                 "Verlustfrei (komprimiert), Standard in Druck und Layout. Gleiche Farbtiefe wie JPEG, aber ohne "
                 "Kompressionsartefakte. Ca. 40–70 MB.", _tiff(8)),
    ExportFormat("TIFF16", "TIFF (16 Bit)", "tif", "16 Bit", False,
                 "Beste Wahl zum Weiterbearbeiten (Photoshop, Affinity, GIMP): verlustfrei, 16 Bit – keine "
                 "Tonwertabrisse auch bei starken Korrekturen. Groß (ca. 90–150 MB).", _tiff(16)),
    ExportFormat("TIFF32", "TIFF (32 Bit Gleitkomma, linear)", "tif", "32 Bit float", False,
                 "Für HDR-Programme und Compositing: lineares Licht ohne Begrenzung, maximale Genauigkeit. Sieht in "
                 "normalen Bildbetrachtern zu dunkel aus. Sehr groß (ca. 300 MB).", _tiff(32)),
    ExportFormat("JP2", "JPEG 2000", "jp2", "8 Bit", True,
                 "Archiv- und Medizin-Format, bei Qualität 100 verlustfrei. Kaum noch verbreitet – nur wählen, "
                 "wenn es ausdrücklich verlangt wird.", _pil_writer("JPEG2000")),
]}

_AVAILABLE = {
    "JPG": lambda: True, "PNG8": lambda: True, "PNG16": _check_module("cv2"), "TIFF8": _check_module("tifffile"),
    "TIFF16": _check_module("tifffile"), "TIFF32": _check_module("tifffile"),
    "HEIC": _check_module("pillow_heif"), "AVIF": _check_pil("AVIF"), "JXL": _check_pil("JXL"),
    "WEBP": _check_pil("WEBP"), "JP2": _check_pil("JPEG2000"),
}
LEGACY = {"JPG": ["JPG"], "TIFF": ["TIFF16"], "JPG+TIFF": ["JPG", "TIFF16"]}


def quality_hint(quality: int) -> str:
    if quality >= 100:
        return "100 = maximal (bei JPEG XL, WebP, HEIC, JPEG 2000 verlustfrei)"
    if quality >= 93:
        return "sehr hoch – kein sichtbarer Unterschied, größere Dateien"
    if quality >= 85:
        return "hoch – für fast alle Zwecke ideal"
    if quality >= 70:
        return "mittel – gut fürs Web, leichte Artefakte bei 100 %-Ansicht"
    return "niedrig – kleine Dateien, sichtbare Artefakte"


def write(fmt_key: str, img: np.ndarray, path: Path, quality: int = 92, exif: bytes | None = None) -> Path:
    _register_plugins()
    fmt = FORMATS[fmt_key]
    if not fmt.available():
        raise RuntimeError(f"Format {fmt.label} ist auf diesem System nicht verfügbar")
    return _atomic(Path(path), lambda tmp: fmt.writer(img, tmp, quality, exif))


# --------------------------------------------------------------------------
# Watermark
# --------------------------------------------------------------------------
POSITIONS = ["unten rechts", "unten links", "oben rechts", "oben links", "Mitte"]
_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf",
    "/System/Library/Fonts/SFNS.ttf", "/System/Library/Fonts/Helvetica.ttc", "/Library/Fonts/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


def _font(size: int):
    from PIL import ImageFont

    for f in _FONT_CANDIDATES:
        if os.path.exists(f):
            try:
                return ImageFont.truetype(f, size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # very old Pillow
        return ImageFont.load_default()


def watermark(img: np.ndarray, text: str, position: str = "unten rechts", size: float = 3.0,
              opacity: float = 0.6) -> np.ndarray:
    """Draw ``text`` (size in % of the short image side)."""
    text = (text or "").strip()
    if not text:
        return img
    from PIL import ImageDraw

    h, w = img.shape[:2]
    px = max(8, int(min(w, h) * size / 100))
    font = _font(px)
    layer = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(layer)
    x0, y0, x1, y1 = draw.textbbox((0, 0), text, font=font)
    tw, th = x1 - x0, y1 - y0
    m = int(px * 0.8)
    pos = {"unten rechts": (w - tw - m, h - th - m), "unten links": (m, h - th - m),
           "oben rechts": (w - tw - m, m), "oben links": (m, m),
           "Mitte": ((w - tw) // 2, (h - th) // 2)}.get(position, (w - tw - m, h - th - m))
    pos = (pos[0] - x0, pos[1] - y0)
    shadow = Image.new("L", (w, h), 0)
    ImageDraw.Draw(shadow).text((pos[0] + max(1, px // 20), pos[1] + max(1, px // 20)), text, font=font, fill=255)
    draw.text(pos, text, font=font, fill=255)
    a = np.asarray(layer, np.float32)[..., None] / 255.0 * opacity
    sh = np.asarray(shadow, np.float32)[..., None] / 255.0 * opacity * 0.6
    out = img * (1 - sh)
    return np.clip(out * (1 - a) + a, 0, 1)
