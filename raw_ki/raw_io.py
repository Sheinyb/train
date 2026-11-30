"""Reading RAW/image files, thumbnails, and writing JPEG/TIFF files."""
from __future__ import annotations

import io
import logging
import os
from pathlib import Path

import numpy as np
import rawpy
from PIL import Image, ImageCms, ImageOps

from .color import linear_to_srgb
from .metadata import PhotoInfo

log = logging.getLogger(__name__)
Image.MAX_IMAGE_PIXELS = 400_000_000  # large panoramas are fine

RAW_EXTENSIONS = {".arw", ".srf", ".sr2", ".dng", ".cr2", ".cr3", ".nef", ".raf", ".orf", ".rw2", ".pef"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".heic", ".heif", ".avif", ".jxl", ".webp"}
SUPPORTED_EXTENSIONS = RAW_EXTENSIONS | IMAGE_EXTENSIONS


class ImageLoadError(Exception):
    """Readable error message for the user."""


def is_supported(path: str | Path) -> bool:
    p = Path(path)
    return p.suffix.lower() in SUPPORTED_EXTENSIONS and not p.name.startswith("._")


def is_raw(path: str | Path) -> bool:
    return Path(path).suffix.lower() in RAW_EXTENSIONS


def _open_raw(path: Path):
    # Reading via a buffer also works for non-ASCII paths on Windows.
    try:
        with open(path, "rb") as f:
            return rawpy.imread(f)
    except FileNotFoundError:
        raise ImageLoadError(f"Datei nicht gefunden: {path.name}")
    except PermissionError:
        raise ImageLoadError(f"Keine Leseberechtigung: {path.name}")
    except (rawpy.LibRawError, OSError, ValueError) as e:
        raise ImageLoadError(f"{path.name} ist keine lesbare RAW-Datei ({type(e).__name__}).")


def load_image(path: str | Path, half_size: bool = False, auto_bright: bool = True,
               raw_denoise: float = 0.0) -> np.ndarray:
    """sRGB-encoded float32 image (H x W x 3, 0..1), upright.

    RAWs are developed in linear light with the camera white balance and
    a gentle auto exposure, then encoded with the sRGB curve.
    ``raw_denoise`` (0..1) smooths the sensor data before demosaicing.
    """
    path = Path(path)
    if is_raw(path):
        raw = _open_raw(path)
        try:
            if raw_denoise > 0.001:
                from . import rawdenoise

                rawdenoise.apply(raw, raw_denoise)
            rgb = raw.postprocess(
                use_camera_wb=True,
                half_size=half_size,
                output_bps=16,
                output_color=rawpy.ColorSpace.sRGB,
                demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD,
                highlight_mode=rawpy.HighlightMode.Blend,
                gamma=(1, 1),
                auto_bright_thr=0.002,
                no_auto_bright=not auto_bright,
            )
        except (rawpy.LibRawError, MemoryError) as e:
            raise ImageLoadError(f"{path.name} konnte nicht entwickelt werden: {e}")
        finally:
            raw.close()
        lin = rgb.astype(np.float32)
        lin *= np.float32(1 / 65535.0)
        return linear_to_srgb(lin)

    if path.suffix.lower() in (".tif", ".tiff"):
        arr = _load_tiff(path)
        if arr is not None:
            if half_size and max(arr.shape[:2]) > 3000:
                import cv2

                arr = cv2.resize(arr, (arr.shape[1] // 2, arr.shape[0] // 2), interpolation=cv2.INTER_AREA)
            return arr
    _register_plugins()
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            if half_size:
                im.draft("RGB", (max(1, im.width // 2), max(1, im.height // 2)))
            mode16 = im.mode in ("I;16", "I;16B", "I;16L", "I")
            if mode16:
                arr = np.asarray(im, dtype=np.float32) / 65535.0
                arr = np.repeat(arr[..., None], 3, axis=2)
            else:
                arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    except FileNotFoundError:
        raise ImageLoadError(f"Datei nicht gefunden: {path.name}")
    except Exception as e:
        raise ImageLoadError(f"{path.name} kann nicht geöffnet werden ({e}).")
    if half_size and max(arr.shape[:2]) > 3000:
        import cv2

        arr = cv2.resize(arr, (arr.shape[1] // 2, arr.shape[0] // 2), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(arr)


def _register_plugins():
    try:
        from .export_formats import _register_plugins as reg

        reg()
    except Exception:
        pass


def _load_tiff(path: Path) -> np.ndarray | None:
    """16-bit and float TIFFs (e.g. HDR/panorama results) via tifffile."""
    try:
        import tifffile

        arr = tifffile.imread(str(path))
    except Exception:
        return None
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    if arr.ndim != 3 or arr.shape[2] < 3:
        return None
    arr = arr[..., :3]
    if arr.dtype == np.uint8:
        return arr.astype(np.float32) / 255.0
    if arr.dtype == np.uint16:
        return arr.astype(np.float32) / 65535.0
    if arr.dtype.kind == "f":  # linear float -> sRGB
        return linear_to_srgb(np.nan_to_num(arr.astype(np.float32)))
    return None


def load_thumbnail(path: str | Path, size: int = 320, orientation: int = 1) -> np.ndarray | None:
    """Fast thumbnail: embedded JPEG preview of RAWs, uint8 RGB."""
    path = Path(path)
    try:
        im = None
        if is_raw(path):
            raw = _open_raw(path)
            try:
                th = raw.extract_thumb()
                if th.format == rawpy.ThumbFormat.JPEG:
                    im = Image.open(io.BytesIO(th.data))
                    im.draft("RGB", (size * 2, size * 2))
                    im = im.convert("RGB")
                elif th.format == rawpy.ThumbFormat.BITMAP:
                    im = Image.fromarray(th.data)
            except (rawpy.LibRawNoThumbnailError, rawpy.LibRawUnsupportedThumbnailError, rawpy.LibRawError):
                im = None
            finally:
                raw.close()
            if im is not None:
                im = _orient(im, orientation)
            else:  # no thumbnail: develop a small version
                arr = load_image(path, half_size=True)
                im = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))
        else:
            _register_plugins()
            try:
                with Image.open(path) as src:
                    src.draft("RGB", (size * 2, size * 2))
                    im = ImageOps.exif_transpose(src).convert("RGB")
            except Exception:
                arr = load_image(path, half_size=True)
                im = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))
        im.thumbnail((size, size), Image.Resampling.LANCZOS)
        return np.asarray(im)
    except Exception as e:
        log.info("Kein Vorschaubild für %s: %s", path.name, e)
        return None


def _orient(im: Image.Image, orientation: int) -> Image.Image:
    ops = {3: Image.Transpose.ROTATE_180, 6: Image.Transpose.ROTATE_270, 8: Image.Transpose.ROTATE_90}
    return im.transpose(ops[orientation]) if orientation in ops else im


# --------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------
_SRGB_ICC: bytes | None = None


def srgb_icc() -> bytes:
    global _SRGB_ICC
    if _SRGB_ICC is None:
        _SRGB_ICC = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    return _SRGB_ICC


def to_uint8(img: np.ndarray) -> np.ndarray:
    return (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def build_exif(info: PhotoInfo | None, software: str = "RAW KI") -> bytes | None:
    if info is None:
        return None
    try:
        ex = Image.Exif()
        if info.make:
            ex[0x010F] = info.make
        if info.model:
            ex[0x0110] = info.model
        ex[0x0112] = 1
        ex[0x0131] = software
        sub = {}
        if info.date:
            ds = info.date.strftime("%Y:%m:%d %H:%M:%S")
            ex[0x0132] = ds
            sub[0x9003] = ds
            sub[0x9004] = ds
        if info.exposure:
            from fractions import Fraction

            fr = Fraction(info.exposure).limit_denominator(100000)
            sub[0x829A] = (fr.numerator, fr.denominator)
        if info.fnumber:
            sub[0x829D] = (int(round(info.fnumber * 100)), 100)
        if info.iso:
            sub[0x8827] = int(info.iso)
        if info.focal:
            sub[0x920A] = (int(round(info.focal * 100)), 100)
        if info.focal35:
            sub[0xA405] = int(info.focal35)
        if info.lens:
            sub[0xA434] = info.lens
        if info.lens_make:
            sub[0xA433] = info.lens_make
        if sub:
            ex[0x8769] = sub
        return ex.tobytes()
    except Exception as e:
        log.warning("EXIF konnte nicht erzeugt werden: %s", e)
        return None


def _atomic(path: Path, writer):
    """Write to a temporary file, then rename: no half-written files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.part{path.suffix}")
    try:
        writer(tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return path


def save_jpeg(img: np.ndarray, path: str | Path, quality: int = 95, exif: bytes | None = None) -> Path:
    path = Path(path)
    im = Image.fromarray(to_uint8(img), "RGB")
    kwargs = dict(quality=int(quality), optimize=True, subsampling=0 if quality >= 90 else 2,
                  icc_profile=srgb_icc())

    def write(tmp):
        try:
            im.save(tmp, "JPEG", exif=exif or b"", **kwargs)
        except (ValueError, TypeError, OSError) as e:
            if isinstance(e, OSError) and e.errno is not None:
                raise  # disk full, permission … -> real error
            im.save(tmp, "JPEG", **kwargs)  # broken EXIF must not stop the export

    return _atomic(path, write)


def save_tiff16(img: np.ndarray, path: str | Path) -> Path:
    import tifffile

    path = Path(path)
    data = (np.clip(img, 0.0, 1.0) * 65535.0 + 0.5).astype(np.uint16)

    def write(tmp):
        tifffile.imwrite(tmp, data, photometric="rgb", compression="zlib",
                         extratags=[(34675, "B", len(srgb_icc()), srgb_icc(), True)])

    return _atomic(path, write)
