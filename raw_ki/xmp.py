"""Exchange of edit settings with Adobe Lightroom / Camera Raw via XMP sidecars.

Writing (``write_xmp``) creates ``<photo>.xmp`` – the file name Lightroom
Classic and Camera Raw look for – with

* the settings that have a Lightroom counterpart as ``crs:`` values
  (exposure, clarity, vibrance, saturation, tone curve, crop/straighten,
  lens profile, chromatic aberration, noise reduction, sharpening, grain)
  and the star rating, and
* *all* RAW KI settings in their own namespace, so that reading the file
  back gives exactly the same result.

An existing XMP written by Lightroom is not replaced: the values are merged
into it (a copy ``.xmp.bak`` of the original is kept once).

Reading (``read_xmp``) takes RAW KI's own values if present; otherwise it
converts Lightroom's: Exposure, Contrast/Highlights/Shadows/Whites/Blacks
(approximated with the tone curve), point curve, Clarity, Vibrance,
Saturation, crop, lens profile, noise reduction, sharpening, grain, rating.

Not transferred: Lightroom's absolute white balance in Kelvin (RAW KI works
relative to the camera white balance), local adjustments/masks, HSL, colour
grading and profiles. RAW KI's AI look and sky/subject masks have no
Lightroom counterpart.
"""
from __future__ import annotations

import json
import logging
import math
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

from .settings import Settings, atomic_write_text, valid_curve

log = logging.getLogger(__name__)

NS = {
    "x": "adobe:ns:meta/",
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "crs": "http://ns.adobe.com/camera-raw-settings/1.0/",
    "xmp": "http://ns.adobe.com/xap/1.0/",
    "tiff": "http://ns.adobe.com/tiff/1.0/",
    "exif": "http://ns.adobe.com/exif/1.0/",
    "aux": "http://ns.adobe.com/exif/1.0/aux/",
    "photoshop": "http://ns.adobe.com/photoshop/1.0/",
    "xmpMM": "http://ns.adobe.com/xap/1.0/mm/",
    "stEvt": "http://ns.adobe.com/xap/1.0/sType/ResourceEvent#",
    "stRef": "http://ns.adobe.com/xap/1.0/sType/ResourceRef#",
    "dc": "http://purl.org/dc/elements/1.1/",
    "lr": "http://ns.adobe.com/lightroom/1.0/",
    "rawki": "https://github.com/Sheinyb/train/ns/rawki/1.0/",
}
for _p, _u in NS.items():
    ET.register_namespace(_p, _u)

_RDF = "{%s}" % NS["rdf"]
_CRS = "{%s}" % NS["crs"]
_XMP = "{%s}" % NS["xmp"]
_RAWKI = "{%s}" % NS["rawki"]

# Lightroom's defaults for a RAW file (used when a value is missing)
LR_SHARPNESS_DEFAULT = 40
LR_COLOR_NR_DEFAULT = 25

# Lightroom keys RAW KI writes – removed from a merged file first so that no
# stale value of an earlier export remains.
_WRITTEN = ("Exposure2012", "Contrast2012", "Highlights2012", "Shadows2012", "Whites2012", "Blacks2012",
            "Clarity2012", "Vibrance", "Saturation", "ToneCurveName2012", "ToneCurvePV2012",
            "HasCrop", "CropLeft", "CropTop", "CropRight", "CropBottom", "CropAngle", "CropConstrainToWarp",
            "LensProfileEnable", "AutoLateralCA", "LuminanceSmoothing", "ColorNoiseReduction",
            "Sharpness", "GrainAmount", "GrainSize", "GrainFrequency", "ProcessVersion", "HasSettings")


def xmp_path(photo: str | Path) -> Path:
    """``DSC00085.ARW`` -> ``DSC00085.xmp`` (Lightroom/Camera Raw convention)."""
    p = Path(photo)
    return p.with_suffix(".xmp")


# ----------------------------------------------------------------------
# RAW KI -> Lightroom
# ----------------------------------------------------------------------
def _fmt(v: float, digits: int = 2) -> str:
    """Lightroom style: "+0.50", "-1.25", "0.00", "+20", "0"."""
    if digits:
        return f"{0.0:.{digits}f}" if abs(v) < 0.5 * 10 ** -digits else f"{v:+.{digits}f}"
    n = int(round(v))
    return "0" if n == 0 else f"{n:+d}"


def lightroom_values(s: Settings, rating: int = 0) -> tuple[dict, list | None]:
    """(crs attribute values, tone-curve points 0..255 or None)."""
    v: dict[str, str] = {
        "ProcessVersion": "11.0",
        "HasSettings": "True",
        "Exposure2012": _fmt(s.exposure),
        "Clarity2012": _fmt(round(s.local_contrast * 100), 0),
        "Vibrance": _fmt(round(s.vibrance * 100), 0),
        "Saturation": _fmt(round(s.saturation * 100), 0),
        "LensProfileEnable": "1" if s.lens_enabled else "0",
        "AutoLateralCA": "1" if (s.lens_enabled and s.lens_ca) else "0",
        "Sharpness": str(int(round(LR_SHARPNESS_DEFAULT + s.sharpen * 60))),
    }
    if s.denoise:
        v["LuminanceSmoothing"] = str(int(round(s.denoise_strength * 50)))
        v["ColorNoiseReduction"] = str(int(round(s.denoise_color * 50)))
    else:
        v["LuminanceSmoothing"] = "0"
        v["ColorNoiseReduction"] = str(LR_COLOR_NR_DEFAULT)
    if s.grain > 0.001:
        v["GrainAmount"] = str(int(round(s.grain * 100)))
        v["GrainSize"] = "20"
        v["GrainFrequency"] = "50"
    # crop/straighten: Lightroom's crop is in the coordinates of the photo
    # before the user's 90° turns – only transferred without such a turn.
    if s.rotate90 % 4 == 0 and (s.crop or abs(s.angle) > 0.01):
        x, y, w, h = s.crop or (0.0, 0.0, 1.0, 1.0)
        v.update({"HasCrop": "True", "CropLeft": f"{x:.6f}", "CropTop": f"{y:.6f}",
                  "CropRight": f"{x + w:.6f}", "CropBottom": f"{y + h:.6f}", "CropAngle": f"{s.angle:.2f}",
                  "CropConstrainToWarp": "1" if s.lens_autoscale else "0"})
    curve = None
    if s.curve:
        curve = [(int(round(px * 255)), int(round(py * 255))) for px, py in s.curve]
        v["ToneCurveName2012"] = "Custom"
    else:
        v["ToneCurveName2012"] = "Linear"
    return v, curve


def _description(root: ET.Element) -> ET.Element:
    rdf = root.find(f"{_RDF}RDF") if root.tag != f"{_RDF}RDF" else root
    if rdf is None:
        rdf = ET.SubElement(root, f"{_RDF}RDF")
    desc = rdf.find(f"{_RDF}Description")
    if desc is None:
        desc = ET.SubElement(rdf, f"{_RDF}Description", {f"{_RDF}about": ""})
    return desc


def _new_root() -> ET.Element:
    root = ET.Element("{%s}xmpmeta" % NS["x"], {"{%s}xmptk" % NS["x"]: "RAW KI"})
    ET.SubElement(root, f"{_RDF}RDF")
    return root


def _set_curve(desc: ET.Element, curve):
    for el in list(desc):
        if el.tag in (f"{_CRS}ToneCurvePV2012",):
            desc.remove(el)
    pts = curve or [(0, 0), (255, 255)]
    c = ET.SubElement(desc, f"{_CRS}ToneCurvePV2012")
    seq = ET.SubElement(c, f"{_RDF}Seq")
    for x, y in pts:
        ET.SubElement(seq, f"{_RDF}li").text = f"{x}, {y}"


def write_xmp(photo: str | Path, s: Settings, rating: int = 0, path: Path | None = None) -> Path:
    """Write/merge the XMP sidecar of ``photo``; returns its path."""
    path = Path(path) if path else xmp_path(photo)
    root = None
    if path.is_file():
        try:
            root = ET.parse(path).getroot()
            text = path.read_text("utf-8", errors="replace")
            if NS["rawki"] not in text:                      # written by Lightroom: keep a copy
                bak = path.with_name(path.name + ".bak")
                if not bak.exists():
                    shutil.copy2(path, bak)
        except (ET.ParseError, OSError) as e:
            log.warning("XMP %s nicht lesbar (%s) – wird neu geschrieben", path, e)
            root = None
    if root is None:
        root = _new_root()
    desc = _description(root)
    for key in _WRITTEN:
        desc.attrib.pop(_CRS + key, None)
        for el in desc.findall(_CRS + key):
            desc.remove(el)
    for el in desc.findall(_RAWKI + "Settings"):
        desc.remove(el)
    values, curve = lightroom_values(s, rating)
    for k, val in values.items():
        desc.set(_CRS + k, val)
    if rating:
        desc.set(_XMP + "Rating", str(int(rating)))
    else:
        desc.attrib.pop(_XMP + "Rating", None)
    desc.set(_RAWKI + "Version", "1")
    desc.set(_RAWKI + "Settings", json.dumps(s.to_dict(), separators=(",", ":"), ensure_ascii=False))
    _set_curve(desc, curve)
    ET.indent(root, space=" ")
    body = ET.tostring(root, encoding="unicode")
    atomic_write_text(path, '<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>\n' + body +
                      '\n<?xpacket end="w"?>\n')
    return path


# ----------------------------------------------------------------------
# Lightroom -> RAW KI
# ----------------------------------------------------------------------
def _num(d: dict, key: str, default=None):
    v = d.get(key)
    if v is None:
        return default
    try:
        f = float(str(v).strip().replace(",", "."))
        return f if math.isfinite(f) else default
    except ValueError:
        return default


def _parse(path: Path) -> tuple[dict, list | None, int]:
    """(crs/rawki values, point curve, rating) from an XMP file."""
    root = ET.parse(path).getroot()
    vals: dict[str, str] = {}
    curve = None
    rating = 0
    for desc in root.iter(f"{_RDF}Description"):
        for k, v in desc.attrib.items():
            for pre, key in ((_CRS, "crs:"), (_RAWKI, "rawki:"), (_XMP, "xmp:")):
                if k.startswith(pre):
                    vals[key + k[len(pre):]] = v
        for el in desc:
            for pre, key in ((_CRS, "crs:"), (_RAWKI, "rawki:"), (_XMP, "xmp:")):
                if el.tag.startswith(pre):
                    name = el.tag[len(pre):]
                    if name == "ToneCurvePV2012":
                        pts = []
                        for li in el.iter(f"{_RDF}li"):
                            m = re.match(r"\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)", li.text or "")
                            if m:
                                pts.append((float(m.group(1)), float(m.group(2))))
                        curve = pts or None
                    elif el.text and el.text.strip():
                        vals[key + name] = el.text.strip()
    r = _num(vals, "xmp:Rating", 0)
    rating = int(max(-1, min(5, r))) if r is not None else 0
    return vals, curve, rating


def _parametric_curve(vals: dict, point_curve) -> tuple | None:
    """Approximate Lightroom's Contrast/Highlights/Shadows/Whites/Blacks and
    its point curve with one RAW KI tone curve (sRGB 0..1)."""
    c = _num(vals, "crs:Contrast2012", 0.0) / 100
    hi = _num(vals, "crs:Highlights2012", 0.0) / 100
    sh = _num(vals, "crs:Shadows2012", 0.0) / 100
    wh = _num(vals, "crs:Whites2012", 0.0) / 100
    bl = _num(vals, "crs:Blacks2012", 0.0) / 100
    xs = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
    ys = list(xs)
    ys[2] -= 0.05 * c
    ys[4] += 0.05 * c
    ys[1] -= 0.02 * c
    ys[5] += 0.02 * c
    ys[4] += 0.07 * hi
    ys[5] += 0.04 * hi
    ys[3] += 0.02 * (hi + sh)
    ys[2] += 0.07 * sh
    ys[1] += 0.05 * sh
    ys[5] += 0.04 * wh
    ys[6] = 1.0 + 0.06 * min(wh, 0.0)
    ys[1] += 0.03 * bl
    ys[0] = 0.04 * max(bl, 0.0)
    ys = [min(max(y, 0.0), 1.0) for y in ys]
    if point_curve:
        pxs = [p[0] / 255 for p in point_curve]
        pys = [p[1] / 255 for p in point_curve]
        if len(pxs) >= 2 and not all(abs(a - b) < 1e-3 for a, b in zip(pxs, pys)):
            import numpy as np

            ys = [float(np.interp(y, pxs, pys)) for y in ys]
    # keep it monotonic
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1])
    return valid_curve(list(zip(xs, ys)))


def settings_from_lightroom(vals: dict, curve, base: Settings | None = None) -> Settings:
    s = (base or Settings()).copy()
    s.exposure = _num(vals, "crs:Exposure2012", s.exposure) if "crs:Exposure2012" in vals else \
        _num(vals, "crs:Exposure", s.exposure)
    if "crs:Clarity2012" in vals:
        s.local_contrast = max(0.0, _num(vals, "crs:Clarity2012", 0.0) / 100)
    if "crs:Vibrance" in vals:
        s.vibrance = _num(vals, "crs:Vibrance", 0.0) / 100
    if "crs:Saturation" in vals:
        s.saturation = _num(vals, "crs:Saturation", 0.0) / 100
    s.curve = _parametric_curve(vals, curve)
    if "crs:LensProfileEnable" in vals:
        s.lens_enabled = str(vals["crs:LensProfileEnable"]).strip() in ("1", "True", "true")
    if "crs:AutoLateralCA" in vals:
        s.lens_ca = str(vals["crs:AutoLateralCA"]).strip() in ("1", "True", "true")
    lum = _num(vals, "crs:LuminanceSmoothing", 0.0)
    if lum > 0:
        s.denoise = True
        s.denoise_strength = min(1.0, lum / 50)
        s.denoise_color = min(1.0, _num(vals, "crs:ColorNoiseReduction", LR_COLOR_NR_DEFAULT) / 50)
    if "crs:Sharpness" in vals:
        s.sharpen = min(1.0, max(0.0, (_num(vals, "crs:Sharpness", LR_SHARPNESS_DEFAULT) - LR_SHARPNESS_DEFAULT) / 60))
    if "crs:GrainAmount" in vals:
        s.grain = min(1.0, max(0.0, _num(vals, "crs:GrainAmount", 0.0) / 100))
    if str(vals.get("crs:HasCrop", "")).lower() == "true":
        x0, y0 = _num(vals, "crs:CropLeft", 0.0), _num(vals, "crs:CropTop", 0.0)
        x1, y1 = _num(vals, "crs:CropRight", 1.0), _num(vals, "crs:CropBottom", 1.0)
        s.rotate90 = 0
        s.angle = _num(vals, "crs:CropAngle", 0.0)
        s.crop = None if (x0 <= 0 and y0 <= 0 and x1 >= 1 and y1 >= 1) else (x0, y0, x1 - x0, y1 - y0)
    return Settings.from_dict(s.to_dict())


def read_xmp(photo: str | Path, base: Settings | None = None, path: Path | None = None):
    """(settings, rating, source) from the XMP sidecar of ``photo``, or None.

    ``source`` is "rawki" (exact) or "lightroom" (converted)."""
    path = Path(path) if path else xmp_path(photo)
    if not path.is_file():
        return None
    vals, curve, rating = _parse(path)
    own = vals.get("rawki:Settings")
    if own:
        try:
            return Settings.from_dict(json.loads(own), base), rating, "rawki"
        except (ValueError, TypeError) as e:
            log.warning("RAW-KI-Werte in %s defekt (%s) – Lightroom-Werte werden verwendet", path, e)
    if not any(k.startswith("crs:") for k in vals):
        return None
    return settings_from_lightroom(vals, curve, base), rating, "lightroom"
