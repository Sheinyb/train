"""Minimal, defensive TIFF/EXIF reader for camera RAW files (Sony ARW,
Canon CR2/CR3 etc.).

Reads what the app needs without external tools: camera, lens, exposure
data and Sony's embedded lens-correction tables (SubIFD tags 0x7032,
0x7035, 0x7037 – the same data the camera uses for its own JPEGs).
Canon CR3 is no TIFF but an ISO media container; its EXIF lives in
TIFF-formatted boxes CMT1 (IFD0) and CMT2 (EXIF IFD) inside ``moov``.
Every error is swallowed: missing metadata must never break processing.
"""
from __future__ import annotations

import logging
import struct
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

log = logging.getLogger(__name__)

# TIFF type -> (struct code, size)
_TYPES = {1: ("B", 1), 2: ("c", 1), 3: ("H", 2), 4: ("I", 4), 5: ("II", 8), 6: ("b", 1),
          7: ("B", 1), 8: ("h", 2), 9: ("i", 4), 10: ("ii", 8), 11: ("f", 4), 12: ("d", 8),
          13: ("I", 4), 16: ("Q", 8)}

TAG_MAKE, TAG_MODEL, TAG_ORIENTATION = 0x010F, 0x0110, 0x0112
TAG_SUBIFDS, TAG_EXIF_IFD = 0x014A, 0x8769
TAG_EXPOSURE, TAG_FNUMBER, TAG_ISO = 0x829A, 0x829D, 0x8827
TAG_DATETIME_ORIG, TAG_FOCAL, TAG_FOCAL35 = 0x9003, 0x920A, 0xA405
TAG_LENS_MAKE, TAG_LENS_MODEL, TAG_LENS_SPEC = 0xA433, 0xA434, 0xA432
TAG_SONY_VIGNETTING, TAG_SONY_CA, TAG_SONY_DISTORTION = 0x7032, 0x7035, 0x7037
MAX_FILE_READ = 4 * 1024 * 1024  # metadata lives in the first few MB


@dataclass
class SonyCorrection:
    """Embedded lens correction (nc knots from centre to corner)."""
    distortion: list[int]
    ca_r: list[int]
    ca_b: list[int]
    vignetting: list[int]


@dataclass
class PhotoInfo:
    make: str = ""
    model: str = ""
    lens: str = ""
    lens_make: str = ""
    focal: float = 0.0
    focal35: float = 0.0
    fnumber: float = 0.0
    exposure: float = 0.0
    iso: int = 0
    date: datetime | None = None
    orientation: int = 1
    sony_correction: SonyCorrection | None = None
    extra: dict = field(default_factory=dict)

    @property
    def camera(self) -> str:
        m = self.model.strip()
        mk = self.make.strip().title()
        return m if not mk or m.lower().startswith(mk.lower()) else f"{mk} {m}"

    def exposure_text(self) -> str:
        parts = []
        if self.focal:
            parts.append(f"{self.focal:g} mm")
        if self.fnumber:
            parts.append(f"f/{self.fnumber:.1f}".replace(".0", ""))
        if self.exposure:
            parts.append(f"1/{round(1 / self.exposure)} s" if self.exposure < 0.5 else f"{self.exposure:g} s")
        if self.iso:
            parts.append(f"ISO {self.iso}")
        return "  ·  ".join(parts)


class _Tiff:
    def __init__(self, data: bytes):
        if data[:2] == b"II":
            self.e = "<"
        elif data[:2] == b"MM":
            self.e = ">"
        else:
            raise ValueError("kein TIFF")
        self.d = data
        (magic,) = struct.unpack(self.e + "H", data[2:4])
        if magic not in (42, 0x4F52, 0x5352):  # TIFF, ORF variants
            raise ValueError("kein TIFF")
        (self.first,) = struct.unpack(self.e + "I", data[4:8])

    def ifd(self, off: int) -> tuple[dict[int, object], int]:
        d, e = self.d, self.e
        if off <= 0 or off + 2 > len(d):
            return {}, 0
        (n,) = struct.unpack(e + "H", d[off:off + 2])
        if n > 1000:
            return {}, 0
        tags: dict[int, object] = {}
        for i in range(n):
            p = off + 2 + 12 * i
            if p + 12 > len(d):
                break
            tag, typ, cnt = struct.unpack(e + "HHI", d[p:p + 8])
            if typ not in _TYPES or cnt > 1_000_000:
                continue
            code, size = _TYPES[typ]
            total = size * cnt
            if total <= 4:
                vp = p + 8
            else:
                (vp,) = struct.unpack(e + "I", d[p + 8:p + 12])
            if vp + total > len(d):
                continue
            raw = d[vp:vp + total]
            try:
                if typ == 2:
                    val: object = raw.split(b"\0", 1)[0].decode("utf-8", "replace").strip()
                elif typ in (5, 10):
                    nums = struct.unpack(e + code[0] * (2 * cnt), raw)
                    val = [nums[i] / nums[i + 1] if nums[i + 1] else 0.0 for i in range(0, len(nums), 2)]
                elif typ == 7:
                    val = raw
                else:
                    val = list(struct.unpack(e + code * cnt, raw))
            except struct.error:
                continue
            tags[tag] = val
        np_ = off + 2 + 12 * n
        nxt = struct.unpack(e + "I", d[np_:np_ + 4])[0] if np_ + 4 <= len(d) else 0
        return tags, nxt


def _first(v, default=None):
    if isinstance(v, list):
        return v[0] if v else default
    return v if v is not None else default


def _cr3_boxes(data: bytes) -> dict[str, bytes]:
    """TIFF payloads of the CMT1..CMT4 boxes of a Canon CR3 file."""
    out = {}
    for name in (b"CMT1", b"CMT2", b"CMT3", b"CMT4"):
        i = data.find(name, 0, 1 << 20)
        if i < 4:
            continue
        (size,) = struct.unpack(">I", data[i - 4:i])
        if 8 < size < len(data) - i + 4:
            out[name.decode()] = data[i + 4:i - 4 + size]
    return out


def _read_info_cr3(data: bytes, info: PhotoInfo) -> PhotoInfo:
    boxes = _cr3_boxes(data)
    if "CMT1" in boxes:
        t = _Tiff(boxes["CMT1"])
        ifd0, _ = t.ifd(t.first)
        info.make = str(ifd0.get(TAG_MAKE, "") or "")
        info.model = str(ifd0.get(TAG_MODEL, "") or "")
        info.orientation = int(_first(ifd0.get(TAG_ORIENTATION), 1) or 1)
    if "CMT2" in boxes:
        t = _Tiff(boxes["CMT2"])
        exif, _ = t.ifd(t.first)
        _fill_exif(info, exif)
    return info


def read_info(path: str | Path) -> PhotoInfo:
    info = PhotoInfo()
    try:
        with open(path, "rb") as f:
            data = f.read(MAX_FILE_READ)
        if data[4:8] == b"ftyp" and data[8:12] == b"crx ":
            try:
                return _read_info_cr3(data, info)
            except Exception as e:
                log.warning("CR3-Metadaten von %s unvollständig: %s", path, e)
                return info
        t = _Tiff(data)
    except Exception:
        return _read_info_pillow(path, info)
    try:
        ifd0, _ = t.ifd(t.first)
        exif, _ = t.ifd(_first(ifd0.get(TAG_EXIF_IFD), 0))
        subs = []
        for off in ifd0.get(TAG_SUBIFDS, []) if isinstance(ifd0.get(TAG_SUBIFDS), list) else []:
            subs.append(t.ifd(off)[0])
        info.make = str(ifd0.get(TAG_MAKE, "") or "")
        info.model = str(ifd0.get(TAG_MODEL, "") or "")
        info.orientation = int(_first(ifd0.get(TAG_ORIENTATION), 1) or 1)
        _fill_exif(info, exif)
        for tags in [ifd0, *subs]:
            corr = _sony_correction(tags)
            if corr:
                info.sony_correction = corr
                break
    except Exception as e:  # pragma: no cover - defensive
        log.warning("Metadaten von %s unvollständig: %s", path, e)
    return info


def _fill_exif(info: PhotoInfo, exif: dict):
    info.lens = str(exif.get(TAG_LENS_MODEL, "") or "").strip()
    info.lens_make = str(exif.get(TAG_LENS_MAKE, "") or "").strip()
    info.focal = float(_first(exif.get(TAG_FOCAL), 0) or 0)
    info.focal35 = float(_first(exif.get(TAG_FOCAL35), 0) or 0)
    info.fnumber = float(_first(exif.get(TAG_FNUMBER), 0) or 0)
    info.exposure = float(_first(exif.get(TAG_EXPOSURE), 0) or 0)
    info.iso = int(_first(exif.get(TAG_ISO), 0) or 0)
    dt = exif.get(TAG_DATETIME_ORIG)
    if isinstance(dt, str):
        try:
            info.date = datetime.strptime(dt[:19], "%Y:%m:%d %H:%M:%S")
        except ValueError:
            pass
    if info.lens in ("", "----", "Unknown"):
        info.lens = ""


def _sony_correction(tags: dict) -> SonyCorrection | None:
    d, c, v = tags.get(TAG_SONY_DISTORTION), tags.get(TAG_SONY_CA), tags.get(TAG_SONY_VIGNETTING)
    if not (isinstance(d, list) and isinstance(c, list) and isinstance(v, list)) or not d:
        return None
    nc = int(d[0])
    # Same validation as darktable: nc knots, CA has 2*nc values (R then B).
    if not (2 <= nc <= 16 and len(d) >= nc + 1 and c and c[0] == 2 * nc and len(c) >= 2 * nc + 1
            and v[0] == nc and len(v) >= nc + 1):
        return None
    return SonyCorrection(
        distortion=[int(x) for x in d[1:nc + 1]],
        ca_r=[int(x) for x in c[1:nc + 1]],
        ca_b=[int(x) for x in c[nc + 1:2 * nc + 1]],
        vignetting=[int(x) for x in v[1:nc + 1]],
    )


def _read_info_pillow(path, info: PhotoInfo) -> PhotoInfo:
    """JPEG/PNG/… via Pillow."""
    try:
        from PIL import Image

        with Image.open(path) as im:
            ex = im.getexif()
            info.make = str(ex.get(TAG_MAKE, "") or "")
            info.model = str(ex.get(TAG_MODEL, "") or "")
            info.orientation = int(ex.get(TAG_ORIENTATION, 1) or 1)
            sub = ex.get_ifd(TAG_EXIF_IFD)
            norm = {}
            for k, val in sub.items():
                if isinstance(val, tuple):
                    val = list(val)
                elif hasattr(val, "numerator"):
                    val = float(val)
                norm[k] = val
            _fill_exif(info, norm)
    except Exception:
        pass
    return info
