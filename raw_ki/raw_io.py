"""Reading RAW files (Sony ARW etc.) and writing JPEGs."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import rawpy
from PIL import Image, ImageCms

RAW_EXTENSIONS = {".arw", ".srf", ".sr2", ".dng", ".cr2", ".cr3", ".nef", ".raf", ".orf", ".rw2", ".pef"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
SUPPORTED_EXTENSIONS = RAW_EXTENSIONS | IMAGE_EXTENSIONS


def is_supported(path: str | Path) -> bool:
    return Path(path).suffix.lower() in SUPPORTED_EXTENSIONS


def load_image(path: str | Path, half_size: bool = False) -> np.ndarray:
    """Return an sRGB image as float32 HxWx3 in [0, 1].

    RAW files are developed with the white balance set in the camera,
    AHD demosaicing and a gentle automatic brightness (like the camera
    preview). ``half_size`` is ~4x faster and is used for previews.
    """
    path = Path(path)
    if path.suffix.lower() in RAW_EXTENSIONS:
        with rawpy.imread(str(path)) as raw:
            rgb = raw.postprocess(
                use_camera_wb=True,
                half_size=half_size,
                output_bps=16,
                output_color=rawpy.ColorSpace.sRGB,
                demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD,
                highlight_mode=rawpy.HighlightMode.Blend,
                auto_bright_thr=0.002,
            )
        return rgb.astype(np.float32) / 65535.0

    with Image.open(path) as im:
        im = _apply_exif_orientation(im).convert("RGB")
        if half_size:
            im = im.resize((max(1, im.width // 2), max(1, im.height // 2)), Image.Resampling.BOX)
        return np.asarray(im, dtype=np.float32) / 255.0


def _apply_exif_orientation(im: Image.Image) -> Image.Image:
    from PIL import ImageOps

    return ImageOps.exif_transpose(im)


def read_exif(path: str | Path) -> bytes | None:
    """Best effort: copy camera EXIF (date, lens, ISO …) from the source.

    Sony ARW files are TIFF based, so Pillow can usually read their EXIF.
    Orientation is reset because the pixels are already rotated.
    """
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            if not exif:
                return None
            # Pull the Exif sub-IFD (ISO, exposure, lens …) into the result.
            exif_ifd = exif.get_ifd(0x8769)
            if exif_ifd:
                exif[0x8769] = exif_ifd
            exif[0x0112] = 1  # Orientation: normal
            for tag in (0x0111, 0x0117, 0x0103, 0x0100, 0x0101, 0x0102, 0x0106, 0x0115, 0x011C, 0x014A):
                exif.pop(tag, None)  # strip TIFF strip/layout tags of the RAW
            exif.pop(0x0201, None)
            exif.pop(0x0202, None)
            return exif.tobytes()
    except Exception:
        return None


_SRGB_ICC: bytes | None = None


def _srgb_icc() -> bytes:
    global _SRGB_ICC
    if _SRGB_ICC is None:
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
        _SRGB_ICC = profile.tobytes()
    return _SRGB_ICC


def to_uint8(img: np.ndarray) -> np.ndarray:
    return (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def save_jpeg(img: np.ndarray, path: str | Path, quality: int = 95, exif: bytes | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(to_uint8(img), "RGB")
    kwargs = dict(quality=int(quality), optimize=True, subsampling=0 if quality >= 90 else 2,
                  icc_profile=_srgb_icc())
    if exif:
        kwargs["exif"] = exif
    try:
        im.save(path, "JPEG", **kwargs)
    except Exception:
        kwargs.pop("exif", None)  # broken EXIF must never stop the export
        im.save(path, "JPEG", **kwargs)
    return path
