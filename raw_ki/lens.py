"""Automatic lens correction (distortion, chromatic aberration, vignetting).

Two sources, tried in this order:

1. **Embedded Sony profile** – every Sony E-mount camera writes the lens
   correction tables of the attached lens into the ARW file (the data the
   camera uses for its own JPEGs).  This covers all Sony lenses and
   practically every third-party AF lens (Sigma, Tamron, Samyang, Viltrox,
   Zeiss …) automatically, without any database.  Interpretation follows
   darktable's implementation (src/iop/lens.cc).
2. **lensfun database** (bundled, CC BY-SA 3.0) for files without embedded
   data (e.g. Canon CR2/CR3), matched by the lens name in the EXIF data and
   restricted to lenses that fit the camera's mount (with the usual adapters:
   EF/EF-S on RF and EF-M bodies, EF via MC-11 on Sony E).

All corrections are expressed as functions of the radius so that the same
profile works for a preview, a 100 % crop and the full image.
"""
from __future__ import annotations

import functools
import logging
import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .appdirs import resource_dir
from .metadata import PhotoInfo, SonyCorrection

log = logging.getLogger(__name__)


class LensCorrection:
    """Radial correction model.

    ``geometry(r)`` returns, for an undistorted radius ``r`` (pixels),
    the factor by which to scale the radius to find the source pixel – one
    array per colour channel (R, G, B).  ``vignetting(r)`` returns the gain
    for a source pixel at radius ``r``.
    """
    name = ""
    source = ""
    has_geometry = True
    has_ca = False
    has_vignetting = False

    def setup(self, width: int, height: int):
        self.half_diag = 0.5 * math.hypot(width, height)
        self.half_short = 0.5 * min(width, height)

    def geometry(self, r: np.ndarray, strength: float, ca: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        raise NotImplementedError

    def vignetting(self, r: np.ndarray, strength: float) -> np.ndarray:
        return np.ones_like(r)

    def describe(self) -> str:
        parts = []
        if self.has_geometry:
            parts.append("Verzeichnung")
        if self.has_ca:
            parts.append("Farbsäume")
        if self.has_vignetting:
            parts.append("Vignettierung")
        return ", ".join(parts)


class SonyEmbeddedCorrection(LensCorrection):
    source = "Kamera-Profil (in der RAW-Datei)"

    def __init__(self, c: SonyCorrection, lens_name: str = ""):
        self.c = c
        self.name = lens_name or "Sony E-Mount-Objektiv"
        nc = len(c.distortion)
        self.knots = np.array([(i + 0.5) / (nc - 1) for i in range(nc)], np.float64)
        self.dist = np.array(c.distortion, np.float64) * 2.0 ** -14
        self.car = np.array(c.ca_r, np.float64) * 2.0 ** -21
        self.cab = np.array(c.ca_b, np.float64) * 2.0 ** -21
        self.vig = np.array(c.vignetting, np.float64) * 2.0 ** -13
        self.has_ca = bool(np.any(self.car) or np.any(self.cab))
        self.has_vignetting = bool(np.any(self.vig))
        self.has_geometry = bool(np.any(self.dist))

    def geometry(self, r, strength, ca):
        u = r / self.half_diag
        g = 1.0 + strength * np.interp(u, self.knots, self.dist)
        if not ca:
            return g, g, g
        return g * (1.0 + np.interp(u, self.knots, self.car)), g, g * (1.0 + np.interp(u, self.knots, self.cab))

    def vignetting(self, r, strength):
        u = r / self.half_diag
        v = np.interp(u, self.knots, self.vig) * strength
        sf = np.power(2.0, 0.5 - np.power(2.0, v - 1.0)) ** 2  # darktable: square of the factor
        return 1.0 / np.maximum(sf, 1e-4)


@dataclass
class LensfunLens:
    maker: str
    model: str
    crop: float
    mounts: list[str]
    distortion: list[tuple[float, str, dict]] = field(default_factory=list)
    tca: list[tuple[float, str, dict]] = field(default_factory=list)
    vignetting: list[tuple[float, float, float, tuple]] = field(default_factory=list)

    @property
    def full_name(self):
        return self.model if self.model.lower().startswith(self.maker.lower()) else f"{self.maker} {self.model}"


class LensfunCorrection(LensCorrection):
    source = "lensfun-Datenbank"

    def __init__(self, lens: LensfunLens, focal: float, aperture: float, camera_crop: float):
        self.lens = lens
        self.name = lens.full_name
        self.scale = lens.crop / camera_crop if camera_crop > 0 else 1.0
        self.dist = _interp_focal(lens.distortion, focal)
        self.tca = _interp_focal(lens.tca, focal)
        self.vig = _interp_vignetting(lens.vignetting, focal, aperture)
        self.has_geometry = self.dist is not None
        self.has_ca = self.tca is not None
        self.has_vignetting = self.vig is not None

    def geometry(self, r, strength, ca):
        rh = r / self.half_short * self.scale  # Hugin units: 1 = half the short side
        g = np.ones_like(rh)
        if self.dist is not None:
            m, p = self.dist
            if m == "ptlens":
                a, b, c = p.get("a", 0), p.get("b", 0), p.get("c", 0)
                g = a * rh ** 3 + b * rh ** 2 + c * rh + (1 - a - b - c)
            elif m == "poly3":
                k1 = p.get("k1", 0)
                g = 1 - k1 + k1 * rh ** 2
            elif m == "poly5":
                g = 1 + p.get("k1", 0) * rh ** 2 + p.get("k2", 0) * rh ** 4
            g = 1 + strength * (g - 1)
        if not ca or self.tca is None:
            return g, g, g
        m, p = self.tca
        if m == "linear":
            fr, fb = p.get("kr", 1.0), p.get("kb", 1.0)
            return g * fr, g, g * fb
        fr = p.get("br", 0) * rh ** 2 + p.get("cr", 0) * rh + p.get("vr", 1)
        fb = p.get("bb", 0) * rh ** 2 + p.get("cb", 0) * rh + p.get("vb", 1)
        return g * fr, g, g * fb

    def vignetting(self, r, strength):
        if self.vig is None:
            return np.ones_like(r)
        k1, k2, k3 = self.vig
        rv = r / self.half_diag * self.scale  # pa model: 1 = half diagonal
        r2 = rv * rv
        c = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        return np.power(1.0 / np.maximum(c, 0.05), strength)


def _interp_focal(entries, focal):
    if not entries:
        return None
    entries = sorted(entries, key=lambda e: e[0])
    if focal <= 0 or len(entries) == 1:
        e = entries[len(entries) // 2] if focal <= 0 else entries[0]
        return e[1], e[2]
    if focal <= entries[0][0]:
        return entries[0][1], entries[0][2]
    if focal >= entries[-1][0]:
        return entries[-1][1], entries[-1][2]
    for lo, hi in zip(entries, entries[1:]):
        if lo[0] <= focal <= hi[0]:
            if lo[1] != hi[1]:
                near = lo if focal - lo[0] < hi[0] - focal else hi
                return near[1], near[2]
            t = (focal - lo[0]) / (hi[0] - lo[0]) if hi[0] > lo[0] else 0
            keys = set(lo[2]) | set(hi[2])
            return lo[1], {k: lo[2].get(k, 0) + t * (hi[2].get(k, 0) - lo[2].get(k, 0)) for k in keys}
    return entries[-1][1], entries[-1][2]


def _interp_vignetting(entries, focal, aperture):
    if not entries:
        return None
    far = max(e[2] for e in entries)  # use the "infinity" calibration
    entries = [e for e in entries if e[2] == far]
    focals = sorted({e[0] for e in entries})

    def at_focal(f):
        rows = sorted((e for e in entries if e[0] == f), key=lambda e: e[1])
        if aperture <= 0:
            return np.array(rows[0][3])
        la = math.log(aperture)
        aps = [math.log(e[1]) for e in rows]
        if la <= aps[0]:
            return np.array(rows[0][3])
        if la >= aps[-1]:
            return np.array(rows[-1][3])
        for i in range(len(rows) - 1):
            if aps[i] <= la <= aps[i + 1]:
                t = (la - aps[i]) / (aps[i + 1] - aps[i]) if aps[i + 1] > aps[i] else 0
                return np.array(rows[i][3]) * (1 - t) + np.array(rows[i + 1][3]) * t
        return np.array(rows[-1][3])

    if focal <= focals[0] or len(focals) == 1:
        return tuple(at_focal(focals[0]))
    if focal >= focals[-1]:
        return tuple(at_focal(focals[-1]))
    for lo, hi in zip(focals, focals[1:]):
        if lo <= focal <= hi:
            t = (focal - lo) / (hi - lo)
            return tuple(at_focal(lo) * (1 - t) + at_focal(hi) * t)
    return None


# --------------------------------------------------------------------------
# lensfun database
# --------------------------------------------------------------------------
# Mounts a camera mount accepts (lensfun mount names), incl. common adapters.
MOUNT_FITS = {
    "Sony E": {"Sony E", "Canon EF"},                          # Sigma MC-11 / Metabones
    "Canon RF": {"Canon RF", "Canon EF", "Canon EF-S"},         # EF-EOS R adapter
    "Canon EF-M": {"Canon EF-M", "Canon EF", "Canon EF-S"},     # EF-EOS M adapter
    "Canon EF": {"Canon EF"},
    "Canon EF-S": {"Canon EF", "Canon EF-S"},
}
SUPPORTED_MOUNTS = set().union(*MOUNT_FITS.values()) | {"Canon RF-S"}
# Third-party mirrorless lenses (Sigma DG DN / DC DN …) share the optics across
# these mounts; a profile measured on L or E mount is valid for the RF version.
MIRRORLESS = {"Sony E", "Canon RF", "Canon EF-M", "Leica L", "Nikon Z", "Fujifilm X"}


def _mount_ok(lens_mounts, camera_mount: str | None, third_party: bool = False) -> bool:
    mounts = {m.strip() for m in lens_mounts}
    if camera_mount is None:
        return bool(mounts & (SUPPORTED_MOUNTS | MIRRORLESS))
    fits = MOUNT_FITS.get(camera_mount, {camera_mount})
    if mounts & fits:
        return True
    return third_party and camera_mount in MIRRORLESS and bool(mounts & MIRRORLESS)


@functools.lru_cache(maxsize=1)
def lensfun_db() -> tuple[list[LensfunLens], dict[str, float]]:
    lenses: list[LensfunLens] = []
    cameras: dict[str, float] = {}
    mounts = _CAMERA_MOUNTS
    mounts.clear()
    folder = resource_dir() / "raw_ki" / "data" / "lensfun"
    if not folder.is_dir():
        folder = Path(__file__).resolve().parent / "data" / "lensfun"
    for xml in sorted(folder.glob("*.xml")):
        try:
            root = ET.parse(xml).getroot()
        except ET.ParseError as e:
            log.warning("lensfun-Datei %s fehlerhaft: %s", xml.name, e)
            continue
        for cam in root.findall("camera"):
            model = (cam.findtext("model") or "").strip()
            try:
                cameras[model.upper()] = float(cam.findtext("cropfactor") or 0)
            except ValueError:
                pass
            if cam.findtext("mount"):
                mounts[model.upper()] = cam.findtext("mount").strip()
        for le in root.findall("lens"):
            try:
                lens = _parse_lens(le)
            except Exception as e:  # pragma: no cover - defensive
                log.debug("Objektiv übersprungen: %s", e)
                continue
            if lens and _mount_ok(lens.mounts, None):
                lenses.append(lens)
    log.info("lensfun: %d Objektive (Sony E, Canon RF/EF/EF-S/EF-M) geladen", len(lenses))
    return lenses, cameras


_CAMERA_MOUNTS: dict[str, str] = {}


def camera_mount(info: PhotoInfo | None) -> str | None:
    """lensfun mount name of the camera body (None = unknown: no filter)."""
    if info is None:
        return None
    lensfun_db()
    model = info.model.upper().strip()
    if model in _CAMERA_MOUNTS:
        return _CAMERA_MOUNTS[model]
    make = info.make.lower()
    if model.startswith(("ILCE-", "ILME-", "NEX-", "ZV-E")):
        return "Sony E"
    if "canon" in make or model.startswith("CANON"):
        if re.search(r"EOS R\d*\b|EOS R\d+ ?MARK|EOS RP\b|EOS R$", model):
            return "Canon RF"
        if re.search(r"EOS M\d*\b", model):
            return "Canon EF-M"
        if re.search(r"EOS[- ](\d{3,4}D|\d{2}D|REBEL|KISS)", model):
            return "Canon EF-S"
        return "Canon EF"
    return None


def _parse_lens(le) -> LensfunLens | None:
    model = next((m.text for m in le.findall("model") if "lang" not in m.attrib), None)
    if not model:
        return None
    lens = LensfunLens(maker=(le.findtext("maker") or "").strip(), model=model.strip(),
                       crop=float(le.findtext("cropfactor") or 1.0),
                       mounts=[m.text or "" for m in le.findall("mount")])
    cal = le.find("calibration")
    if cal is None:
        return lens
    for d in cal.findall("distortion"):
        attrs = {k: float(v) for k, v in d.attrib.items() if k not in ("model", "focal")}
        lens.distortion.append((float(d.get("focal", 0)), d.get("model", ""), attrs))
    for t in cal.findall("tca"):
        attrs = {k: float(v) for k, v in t.attrib.items() if k not in ("model", "focal")}
        lens.tca.append((float(t.get("focal", 0)), t.get("model", ""), attrs))
    for v in cal.findall("vignetting"):
        if v.get("model") == "pa":
            lens.vignetting.append((float(v.get("focal", 0)), float(v.get("aperture", 0)),
                                    float(v.get("distance", 1000)),
                                    (float(v.get("k1", 0)), float(v.get("k2", 0)), float(v.get("k3", 0)))))
    lens.distortion = [d for d in lens.distortion if d[1] in ("ptlens", "poly3", "poly5")]
    lens.tca = [t for t in lens.tca if t[1] in ("linear", "poly3")]
    return lens


_MAKERS = {"sony", "sigma", "tamron", "samyang", "rokinon", "zeiss", "carl", "tokina", "viltrox", "lens", "canon"}
# Sigma product lines: EXIF says "| Art 017", lensfun "| A"
_SYNONYMS = {"art": "a", "contemporary": "c", "sports": "s"}
# Tokens that mark a different optical design: Sigma DN (mirrorless) / DC
# (APS-C) / DG, lens generations, Canon STM versions, Sigma product lines,
# Canon systems RF / EF / -S / -M.
_CRITICAL = {"dn", "dc", "dg", "ii", "iii", "iv", "stm", "a", "c", "s", "rf", "ef", "m"}


def _tokens(name: str) -> tuple[str, str, set[str]]:
    s = name.lower().replace("f/", "f").replace("ƒ", "f")
    s = re.sub(r"\(.*?\)", " ", s)  # "(SEL35F14GM)" etc.
    s = re.sub(r"\b(?:mk|mark)\s*(iv|iii|ii)\b", r" \1", s)       # lensfun "MkII" = EXIF "II"
    s = re.sub(r"\b(?:i|ii)/(?:ii|iii)\b", " ", s)                  # "OSS I/II": profile fits both
    s = re.sub(r"\b(rf|ef)-?s(?=\d|\s)", r"\1-s ", s)            # "RF-S18-150mm" -> "rf-s 18-150mm"
    s = re.sub(r"\b(rf|ef|ef-m|ef-s)(?=\d)", r"\1 ", s)            # "EF24-70mm" -> "ef 24-70mm"
    s = re.sub(r"\|\s*(art|contemporary|sports|[acs])\s+\d{3}\b", r"| \1", s)   # Sigma "| Art 017"
    focal = re.search(r"(\d+(?:\.\d+)?(?:-\d+(?:\.\d+)?)?)\s*mm", s)
    aperture = re.search(r"\bf\s*(\d+(?:\.\d+)?)", s)
    words = set(re.findall(r"[a-z]+|\d+", re.sub(r"\d+(?:\.\d+)?(?:-\d+(?:\.\d+)?)?\s*mm|\bf\s*\d+(?:\.\d+)?(?:-\d+(?:\.\d+)?)?", " ", s)))
    words = {_SYNONYMS.get(w, w) for w in words}
    return (focal.group(1) if focal else "", aperture.group(1).rstrip("0").rstrip(".") if aperture else "",
            words - _MAKERS)


def find_lensfun(lens_name: str, mount: str | None = None) -> LensfunLens | None:
    if not lens_name:
        return None
    lenses, _ = lensfun_db()
    f, a, words = _tokens(lens_name)
    if not f:
        return None
    best, best_score = None, 0.0
    for lens in lenses:
        if mount is not None and not _mount_ok(lens.mounts, mount,
                                               third_party=lens.maker.lower() not in ("canon", "sony")):
            continue
        lf, la, lw = _tokens(lens.model)
        if lf != f or (a and la and la != a):
            continue
        if (words ^ lw) & _CRITICAL:      # different optics with the same focal length
            continue
        union = words | lw
        score = (len(words & lw) / len(union) if union else 1.0) + (0.5 if a and la == a else 0)
        score += 0.01 * (len(lens.distortion) > 0) + 0.01 * (len(lens.vignetting) > 0)
        if score > best_score:
            best, best_score = lens, score
    return best if best_score >= 0.5 else None


def camera_crop(info: PhotoInfo) -> float:
    if info.focal > 0 and info.focal35 > 0:
        return info.focal35 / info.focal
    _, cams = lensfun_db()
    c = cams.get(info.model.upper())
    if c:
        return c
    model = info.model.upper().strip()
    if "CANON" in info.make.upper() or model.startswith("CANON"):
        # APS-C bodies: EOS R7/R10/R50/R100, EOS M, xxD/xxxD/xxxxD, Rebel/Kiss
        aps_c = re.search(r"EOS (R(7|10|50|100)\b|M\d*\b|\d{2,4}D\b|REBEL|KISS)", model)
        return 1.6 if aps_c else 1.0
    full_frame = re.match(r"^(ILCE-[179]|ZV-E1$|ILME-FX[23]$)", model)
    return 1.0 if full_frame else 1.534


def find_correction(info: PhotoInfo | None) -> LensCorrection | None:
    """Best available correction for this photo (or None)."""
    if info is None:
        return None
    if info.sony_correction is not None:
        try:
            return SonyEmbeddedCorrection(info.sony_correction, info.lens)
        except Exception as e:
            log.warning("Eingebettetes Objektivprofil unbrauchbar: %s", e)
    try:
        lens = find_lensfun(info.lens, camera_mount(info))
    except Exception as e:  # pragma: no cover - defensive
        log.warning("lensfun-Suche fehlgeschlagen: %s", e)
        lens = None
    if lens is not None:
        corr = LensfunCorrection(lens, info.focal, info.fnumber, camera_crop(info))
        if corr.has_geometry or corr.has_vignetting or corr.has_ca:
            return corr
    return None
