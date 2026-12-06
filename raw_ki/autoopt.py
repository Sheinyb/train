"""One-click auto optimisation: recognise the kind of photo and recommend
the best automatic corrections.

The analysis combines
* camera data (ISO, shutter speed, aperture, focal length),
* image statistics (brightness, contrast, clipping, noise, colour cast),
* AI results: faces (YuNet), main subject (IS-Net), sky mask,
* line analysis (horizon / verticals for straightening).

Each recommendation is a small, explained change; the user can untick
single recommendations after the one-click optimisation.
"""
from __future__ import annotations

import logging
import math
import threading
from dataclasses import dataclass, field

import cv2
import numpy as np

from .autostraighten import detect_angle_ex
from .color import srgb_to_linear
from .denoise import estimate_noise_robust
from .metadata import PhotoInfo
from .settings import Settings

log = logging.getLogger(__name__)
FACE_MODEL = "face_yunet.onnx"


# --------------------------------------------------------------------------
# Adaptive tone curve ("Auto-Tonwerte"), calibrated on Lightroom Classic
# "Auto" edits of 33 Sony α6700 photos: Lightroom's auto tone is almost
# exactly one global curve per photo (remaining error 1.3 L*). The curve is
# predicted from the L* percentiles of the photo as rendered so far:
#   out(q) = w0 * in(q) + w1 * in(median) + w2 * in(2 %) + w3
# (ridge regression), then re-anchored at the median and toned down (see
# AUTOTONE_SHADOWS …). Leave-one-out on the 33 Lightroom pairs of the full
# curve: 6.2 ΔE (old one-click result: 9.7, unedited: 6.9).
# --------------------------------------------------------------------------
AUTOTONE_Q = (0.5, 2, 10, 25, 50, 75, 90, 98, 99.5)
AUTOTONE_W = (
    (0.1729, 0.0407, 0.3139, -0.0628),
    (0.3220, 0.0865, 0.3220, 0.4066),
    (0.4452, 0.2150, 0.0797, 0.4899),
    (0.4263, 0.3181, -0.1000, 1.8264),
    (0.4101, 0.4101, -0.3273, 6.9207),
    (0.8630, 0.1414, -0.2549, -0.1417),
    (0.9703, 0.1116, -0.2665, -3.7577),
    (0.9538, 0.1357, -0.2580, -1.1020),
    (0.9303, 0.1467, -0.3240, 2.1007),
)


# --------------------------------------------------------------------------
# Camera profiles. The rules in this module were calibrated on Sony (α6700 + Lightroom
# references); that is the default and must stay as it is. Brand profiles
# only change what was measured on that brand.
# --------------------------------------------------------------------------
DEFAULT_PROFILE = {"name": "Sony/Standard", "ev_min": -1.5, "iso_scale": 1.0, "camera_ref": "neutral",
                   "look_scale": 1.0}


def camera_profile(info: PhotoInfo | None) -> dict:
    """Calibration differences per camera brand (default: the Sony calibration)."""
    if info is None or "canon" not in (info.make or "").lower():
        return DEFAULT_PROFILE
    from .lens import camera_crop

    full_frame = camera_crop(info) < 1.2
    # Calibrated on 31 EOS R8 RAWs of the dpreview sample gallery:
    # * Canon corrects RF lenses in the camera (the RF 24-50 at 24 mm has black
    #   corners in the raw data) -> the camera-JPEG brightness is compared with
    #   the lens-corrected development, else photos came out up to 1 EV too bright.
    # * Dark scenes: the camera JPEG was up to 2.1 EV darker than the LibRaw
    #   auto brightness (clock at ISO 4000: 1.6 EV too bright with -1.5 EV).
    # * Full frame: R8 at ISO 1600 is as clean as the a6700 at ISO 800
    #   (measured noise), so the ISO hint for denoising counts half.
    # * AI look: the Sony value (0.3, from the user's Lightroom edits) lifted the
    #   blacks of the contrasty Canon pictures by 3.4 L* over the camera JPEGs;
    #   0.5 keeps them at +1.5 L* (ΔE to the camera JPEGs 11.7 -> 11.3, |EV| 0.34 -> 0.30).
    return {"name": "Canon" + (" Vollformat" if full_frame else " APS-C"), "ev_min": -2.5,
            "iso_scale": 0.5 if full_frame else 1.0, "camera_ref": "lens_corrected",
            "look_scale": 5 / 3}


# How much of Lightroom's auto tone is used. Users found the full Lightroom
# shadow lift veiling ("Schleier"). Measured on 26 Sony + 31 Canon gallery
# RAWs against the camera JPEGs: contrast (L* spread) -3.2 -> -0.8 and black
# point +2.1 -> -0.6 L*; the Lightroom deviation (33 pairs) goes from 5.9 to
# 7.2 ΔE – still below the unedited photos (7.4) and the old one-click (9.7).
# Version 3.5 (user's own Lightroom edits, see _recommend/look): letting
# more of Lightroom's lift through (0.7/0.85/0.1) matched those edits only
# slightly better (ΔE 6.0 instead of 6.4) but brought back the flat, lifted
# look against the camera JPEGs (contrast -3.3 L*) – kept as before.
AUTOTONE_SHADOWS = 0.4        # share of the shadow lift
AUTOTONE_HIGHLIGHTS = 0.7     # share of the highlight compression
AUTOTONE_KEEP_BLACK = True    # never lift the black point
AUTOTONE_CONTRAST = 0.2       # extra mid-tone contrast around the median


def _lstar_to_srgb(L):
    L = np.asarray(L, dtype=np.float64)
    y = np.where(L > 8, ((L + 16) / 116) ** 3, L / 903.3)
    return np.where(y <= 0.0031308, 12.92 * y, 1.055 * np.power(np.maximum(y, 0), 1 / 2.4) - 0.055)


def autotone(img: np.ndarray) -> tuple[tuple, np.ndarray, np.ndarray]:
    """(curve control points in sRGB 0..1, input L* percentiles, target L* percentiles)."""
    small = img
    if max(img.shape[:2]) > 800:
        f = 800 / max(img.shape[:2])
        small = cv2.resize(img, (max(1, round(img.shape[1] * f)), max(1, round(img.shape[0] * f))),
                           interpolation=cv2.INTER_AREA)
    L = cv2.cvtColor(np.clip(small, 0, 1).astype(np.float32), cv2.COLOR_RGB2Lab)[..., 0]
    pin = np.percentile(L, AUTOTONE_Q)
    w = np.asarray(AUTOTONE_W)
    pout = w[:, 0] * pin + w[:, 1] * pin[4] + w[:, 2] * pin[1] + w[:, 3]
    # Keep the mid tones where the exposure step put them: the brightness
    # Lightroom picks did not generalise between scene types (fog scenes from
    # 5 RAWs got 0.8 EV too dark), the shape of shadows/highlights did.
    q = np.asarray(AUTOTONE_Q, dtype=np.float64)
    pout = pout + (pin[4] - pout[4]) * np.exp(-((q - 50) / 40) ** 2)
    d = (pout - pin) * np.where(q < 50, AUTOTONE_SHADOWS, np.where(q > 50, AUTOTONE_HIGHLIGHTS, 1.0))
    if AUTOTONE_KEEP_BLACK:
        d[q <= 2] = np.minimum(d[q <= 2], 0.0)
    pout = pin + d
    pout = pin[4] + (pout - pin[4]) * (1 + AUTOTONE_CONTRAST * np.exp(-((q - 50) / 35) ** 2))
    pout = np.maximum.accumulate(np.clip(pout, 0, 100))
    xs, ys = _lstar_to_srgb(pin), _lstar_to_srgb(pout)
    # safety net for unusual histograms: never move a tone by more than 0.2
    ys = np.clip(ys, xs - 0.2, xs + 0.2)
    pts = [(0.0, 0.0)]
    for x, y in zip(xs, ys):
        if 0.01 < x < 0.99 and x - pts[-1][0] > 0.02:
            pts.append((round(float(x), 4), round(float(max(y, pts[-1][1])), 4)))
    pts.append((1.0, 1.0))
    return tuple(pts), pin, pout


# --------------------------------------------------------------------------
# Faces (YuNet, OpenCV Zoo, MIT licence)
# --------------------------------------------------------------------------
class FaceDetector:
    def __init__(self, model_path):
        self.det = cv2.FaceDetectorYN.create(str(model_path), "", (320, 320), 0.75, 0.3, 50)
        self._lock = threading.Lock()

    def __call__(self, img: np.ndarray) -> list[tuple[float, float, float, float, float]]:
        """Faces as normalised (x, y, w, h, score)."""
        h, w = img.shape[:2]
        s = 640 / max(h, w)
        small = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
        bgr = np.ascontiguousarray((np.clip(small, 0, 1) * 255).astype(np.uint8)[..., ::-1])
        with self._lock:
            self.det.setInputSize((bgr.shape[1], bgr.shape[0]))
            _, faces = self.det.detect(bgr)
        out = []
        if faces is not None:
            for f in faces:
                x, y, fw, fh, score = f[0], f[1], f[2], f[3], f[-1]
                out.append((x / bgr.shape[1], y / bgr.shape[0], fw / bgr.shape[1], fh / bgr.shape[0], float(score)))
        return out


# --------------------------------------------------------------------------
@dataclass
class Recommendation:
    key: str
    title: str
    reason: str
    changes: dict
    enabled: bool = True


@dataclass
class Analysis:
    scenes: list[tuple[str, float]] = field(default_factory=list)   # (label, confidence)
    features: dict = field(default_factory=dict)
    recommendations: list[Recommendation] = field(default_factory=list)

    @property
    def main_scene(self) -> str:
        return self.scenes[0][0] if self.scenes else "Allgemein"

    def summary(self) -> str:
        f = self.features
        parts = [" · ".join(s for s, _ in self.scenes[:3]) or "Allgemein"]
        if f.get("sky", 0) > 0.03:
            parts.append(f"Himmel {f['sky'] * 100:.0f} %")
        if f.get("faces"):
            parts.append(f"{f['faces']} Gesicht(er)")
        elif f.get("subject", 0) > 0.03:
            parts.append(f"Motiv {f['subject'] * 100:.0f} %")
        if f.get("iso"):
            parts.append(f"ISO {f['iso']}")
        return " · ".join(parts)

    def apply(self, base: Settings, amount: float = 1.0) -> Settings:
        """Settings with the enabled recommendations; ``amount`` (0..1) scales
        every numeric change and the tone curve towards ``base``."""
        amount = float(min(max(amount, 0.0), 1.0))
        s = base.copy()
        for r in self.recommendations:
            if r.enabled:
                for k, v in r.changes.items():
                    setattr(s, k, scaled_change(k, getattr(base, k, None), v, amount))
        return Settings.from_dict(s.to_dict())   # validate / clamp


def _curve_y(curve, x: float) -> float:
    if not curve:
        return x
    xs = [p[0] for p in curve]
    ys = [p[1] for p in curve]
    return float(np.interp(x, xs, ys))


def scaled_change(key: str, old, new, amount: float):
    """``old`` moved by ``amount`` towards ``new`` (0 = unchanged, 1 = ``new``)."""
    if amount >= 0.999:
        return new
    if amount <= 0.001:
        return old
    if key == "curve":
        if not new:
            return old if amount < 0.5 else new
        pts = tuple((float(x), _curve_y(old, x) + (float(y) - _curve_y(old, x)) * amount) for x, y in new)
        return None if all(abs(y - x) < 1e-4 for x, y in pts) else pts
    if isinstance(new, bool) or isinstance(old, bool):
        return new if amount >= 0.5 else old
    if isinstance(new, float) and isinstance(old, (int, float)):
        return float(old) + (new - float(old)) * amount
    return new if amount >= 0.5 else old


# --------------------------------------------------------------------------
def _features(img: np.ndarray, info: PhotoInfo | None, sky, subject, faces) -> dict:
    lin = srgb_to_linear(img)
    lum = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    h, w = lum.shape
    # ignore the outer 4 % (uncorrected vignetting would bias everything)
    my, mx = int(h * 0.04), int(w * 0.04)
    core = lum[my:h - my, mx:w - mx]
    f: dict = {}
    f["median"] = float(np.median(core))
    f["mean"] = float(core.mean())
    f["p01"], f["p99"] = (float(v) for v in np.percentile(core, [1, 99]))
    f["p999"] = float(np.percentile(core, 99.9))
    f["clip_hi"] = float((img.max(axis=2) > 0.985).mean())
    f["clip_lo"] = float((lum < 0.002).mean())
    # contrast in stops between bright and dark parts
    f["range_ev"] = math.log2(max(f["p99"], 1e-4) / max(f["p01"], 1e-4))
    f["noise"] = estimate_noise_robust(img)
    # colour cast on near-neutral mid tones: pick grey pixels *after* removing
    # a provisional cast (a strong cast makes grey things look colourful),
    # then measure the cast on them – coloured objects are ignored.
    hsv = cv2.cvtColor(img.astype(np.float32), cv2.COLOR_RGB2HSV)
    mid = (lum > 0.03) & (lum < 0.7)
    # sky (blue by nature) and vegetation (green) are never neutral references
    mid &= ~((hsv[..., 0] > 60) & (hsv[..., 0] < 170) & (hsv[..., 1] > 0.15))
    if sky is not None:
        mid &= sky < 0.3
    means = np.array([float(lin[..., c][mid].mean()) if mid.any() else 1.0 for c in range(3)]) + 1e-6
    neutral = mid
    for _ in range(2):
        corr = lin * (means[1] / means)
        mx, mn = corr.max(axis=2), corr.min(axis=2)
        neutral = mid & ((mx - mn) / np.maximum(mx, 1e-6) < 0.25)
        if neutral.mean() < 0.02:
            break
        means = np.array([float(lin[..., c][neutral].mean()) for c in range(3)]) + 1e-6
    f["neutral_share"] = float(neutral.mean())
    r, g, b = (float(v) for v in means)
    f["cast_rb"] = math.log2(max(r, 1e-5) / max(b, 1e-5))         # >0 warm, <0 cool
    f["cast_g"] = math.log2(max(g, 1e-5) / max(math.sqrt(r * b), 1e-5))  # >0 green, <0 magenta
    f["saturation"] = float(hsv[..., 1][lum > 0.02].mean()) if (lum > 0.02).any() else 0.0
    f["warm_ratio"] = float(((hsv[..., 0] < 50) & (hsv[..., 1] > 0.35) & (hsv[..., 2] > 0.3)).mean())
    f["green"] = float(((hsv[..., 0] > 60) & (hsv[..., 0] < 170) & (hsv[..., 1] > 0.18) & (hsv[..., 2] > 0.08)).mean())
    # sky / subject / faces
    f["sky"] = float(sky.mean()) if sky is not None else 0.0
    iso_ = (info.iso if info is not None else 0) or 0
    if sky is not None and f["sky"] > 0.02:
        hue_sky = float(np.median(hsv[..., 0][sky > 0.5])) if (sky > 0.5).any() else 0.0
        blue_sky = 170 < hue_sky < 260
        # A non-blue "sky" in a dark high-ISO photo is a lamp-lit wall, not a sky.
        ev_ = None
        if info is not None and info.exposure and info.fnumber and info.iso:
            ev_ = math.log2(info.fnumber ** 2 / info.exposure) - math.log2(info.iso / 100)
        if not blue_sky and ((iso_ >= 1000 and float(np.median(lum)) < 0.08) or (ev_ is not None and ev_ < 5)):
            f["sky"], sky = 0.0, None
        # Indoors (light value of rooms) a "sky" is a window – or a wall/tiles
        # that only look like one (seen on α6700 party/living-room photos).
        # Keep it only if it is clearly brighter than the room, like a window.
        if sky is not None and ev_ is not None and ev_ < 8:
            m_ = sky > 0.5
            if m_.any() and (~m_).any() and float(np.median(lum[m_])) < 3 * float(np.median(lum[~m_])):
                f["sky"], sky = 0.0, None
    f["fg_median"] = f["median"]
    f["fg_p999"] = f["p999"]
    if sky is not None and f["sky"] > 0.02:
        m = sky > 0.5
        fg = ~m
        fg[:my] = False
        if fg.sum() > 0.1 * fg.size:
            f["fg_median"] = float(np.median(lum[fg]))
            f["fg_p999"] = float(np.percentile(lum[fg], 99.9))
        f["sky_lum"] = float(lum[m].mean()) if m.any() else 0.0
        f["sky_sat"] = float(hsv[..., 1][m].mean()) if m.any() else 0.0
        f["sky_hue"] = float(np.median(hsv[..., 0][m])) if m.any() else 0.0
        f["sky_clip"] = float((img[m].max(axis=1) > 0.985).mean()) if m.any() else 0.0
    f["subject"] = float(subject.mean()) if subject is not None else 0.0
    if subject is not None and f["subject"] > 0.02:
        ms = subject > 0.5
        bg = (subject < 0.2) & ((sky < 0.5) if sky is not None else True)
        f["subject_lum"] = float(np.median(lum[ms])) if ms.any() else 0.0
        f["bg_lum"] = float(np.median(lum[bg])) if np.any(bg) else f["median"]
        gray = cv2.cvtColor(img.astype(np.float32), cv2.COLOR_RGB2GRAY)
        lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
        f["subject_sharp"] = float(lap[ms].mean()) if ms.any() else 0.0
        f["bg_sharp"] = float(lap[bg].mean()) if np.any(bg) else 0.0
    f["faces"] = len(faces)
    f["face_area"] = float(sum(fw * fh for _, _, fw, fh, _ in faces))
    f["face_max"] = float(max((fw * fh for _, _, fw, fh, _ in faces), default=0.0))
    f["face_lum"] = 0.0
    if faces:
        vals = []
        for x, y, fw, fh, _ in faces:
            x0, y0 = int(max(0, x) * w), int(max(0, y) * h)
            x1, y1 = int(min(1, x + fw) * w), int(min(1, y + fh) * h)
            if x1 > x0 and y1 > y0:
                vals.append(float(np.median(lum[y0:y1, x0:x1])))
        f["face_lum"] = float(np.mean(vals)) if vals else 0.0
    # lines (architecture) and tilt
    gray8 = (np.clip(cv2.cvtColor(img.astype(np.float32), cv2.COLOR_RGB2GRAY), 0, 1) * 255).astype(np.uint8)
    edges = cv2.Canny(cv2.GaussianBlur(gray8, (3, 3), 0), 60, 160)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 360, 80, minLineLength=0.1 * max(h, w), maxLineGap=5)
    nv = nh = 0
    f["lines_total"] = 0 if lines is None else int(np.asarray(lines).reshape(-1, 4).shape[0])
    for x1, y1, x2, y2 in (np.asarray(lines).reshape(-1, 4) if lines is not None else []):
        a = abs(math.degrees(math.atan2(y2 - y1, x2 - x1))) % 180
        if a < 10 or a > 170:
            nh += 1
        elif 80 < a < 100:
            nv += 1
    f["lines_v"], f["lines_h"] = nv, nh
    top = lum[: max(1, h // 5)]
    f["top_dark"] = bool(float(np.median(top)) < 0.35 * max(float(np.median(lum[h // 2:])), 1e-4))
    f["tilt"], f["tilt_sources"] = detect_angle_ex(img)
    if info is not None:
        f.update(iso=info.iso, shutter=info.exposure, fnumber=info.fnumber, focal=info.focal,
                 focal35=info.focal35 or info.focal)
        if info.exposure and info.fnumber and info.iso:
            # light value of the scene: daylight ~10-15, indoors ~5-9, night < 5
            f["ev100"] = math.log2(info.fnumber ** 2 / info.exposure) - math.log2(info.iso / 100)
    return f


def _classify(f: dict) -> list[tuple[str, float]]:
    s: list[tuple[str, float]] = []
    iso, shutter = f.get("iso", 0) or 0, f.get("shutter", 0) or 0
    names = lambda: {n for n, _ in s}  # noqa: E731
    ev = f.get("ev100")
    dark = f["median"] < 0.04
    if ev is not None:
        # Rooms in the evening have the same light value as streets at night
        # (EV 3-7). Only a dark top (night sky) tells them apart; a dark median
        # is no help (lamps in the photo keep the auto brightness low).
        night = ev < 3 or (ev < 6 and f.get("top_dark", False))
    else:
        night = (iso >= 3200 and f["median"] < 0.12) or (dark and (iso >= 1600 or shutter >= 1 / 15)) \
            or f["median"] < 0.012
    if night:
        s.append(("Nacht / wenig Licht", 0.9 if (ev is not None and ev < 3) else 0.7))
    elif ev is not None and ev >= 10 and f["median"] < 0.025:
        s.append(("Hoher Kontrast (Tageslicht)", 0.6))
    if f["face_max"] > 0.006 and (f["faces"] <= 3 or f["face_max"] > 0.02):
        s.append(("Porträt", min(1.0, 0.6 + f["face_max"] * 15)))
    elif f["faces"]:
        s.append(("Menschen", 0.45))
    fno = f.get("fnumber") or 0
    shallow = (f.get("subject_sharp", 0) > 2.5 * max(f.get("bg_sharp", 0), 1e-4) and f["subject"] > 0.03
               and (fno == 0 or fno <= 4.0))
    if shallow:
        s.append(("Nahaufnahme / Freisteller", 0.7))
    if f["sky"] > 0.08 and f.get("sky_hue", 999) < 45 and f.get("sky_sat", 0) > 0.25 and (ev is None or ev >= 6):
        s.append(("Sonnenuntergang", 0.8))
    subj_l = f.get("face_lum") or f.get("subject_lum") or 0
    around = max(f.get("bg_lum", 0), f.get("sky_lum", 0))
    # Backlight means a person (or a subject against a bright sky); a black
    # motorbike in a sunny street is just dark (dpreview α6700 samples).
    if subj_l and around and subj_l < around * 0.3 and subj_l < 0.6 * f["median"] \
            and (f["face_max"] > 0.004 or (f["subject"] > 0.03 and f["sky"] > 0.05)):
        s.append(("Gegenlicht", 0.7))
    elif f["sky"] > 0.05 and f.get("sky_lum", 0) > 5 * max(f["median"], 1e-4):
        s.append(("Hoher Kontrast (heller Himmel)", 0.55))
    if ((f["lines_v"] + f["lines_h"] >= 12 and f["lines_v"] >= 4) or f["lines_total"] >= 30) and f["green"] < 0.4:
        s.append(("Architektur", min(1.0, 0.4 + (f["lines_v"] + f["lines_h"]) / 60)))
    outdoor_sky = ev is None or ev >= 8 or 170 < f.get("sky_hue", 0) < 260   # bright windows are no landscape
    if f["sky"] > 0.12 and "Sonnenuntergang" not in names() and outdoor_sky:
        s.append(("Landschaft / Stadtansicht", min(1.0, 0.4 + f["sky"])))
    if f["green"] > 0.3 and not shallow:
        s.append(("Natur / Grün", min(1.0, 0.3 + f["green"])))
    indoor_light = (ev < 9.5) if ev is not None else (iso >= 400 or shutter >= 1 / 40 or f["cast_rb"] > 0.5)
    if f["sky"] < 0.01 and f["green"] < 0.15 and indoor_light and "Nacht / wenig Licht" not in names():
        s.append(("Innen / Kunstlicht" if f["cast_rb"] > 0.5 else "Innenraum", 0.5))
    if f["median"] > 0.45 and f["saturation"] < 0.15:
        s.append(("Hell / Schnee", 0.6))
    if f["range_ev"] < 4.0 and f["median"] > 0.05:
        s.append(("Flau / dunstig", 0.45))
    s.sort(key=lambda x: -x[1])
    return s



def denoise_advice(f: dict) -> tuple[bool, float, str]:
    """(denoising worthwhile, suggested strength, reason) from measured noise and ISO."""
    prof = f.get("profile", DEFAULT_PROFILE)
    sigma, iso = f["noise"], f.get("iso", 0) or 0
    # Calibrated on 297 Sony sample RAWs (preview scale): ISO 100 ≈ 1.2e-3,
    # ISO 400 ≈ 1.9e-3, ISO 1600 ≈ 2.7e-3, ISO 6400 ≈ 4.1e-3, ISO 25600 ≈ 12.6e-3
    strength = float(np.clip((sigma - 0.0022) / 0.004, 0, 1))
    iso_eff = iso * prof["iso_scale"]
    if iso_eff >= 800:
        strength = max(strength, min(1.0, 0.3 + iso_eff / 8000))
    if strength >= 0.25:
        # How strong: compared with Lightroom's AI Denoise on the user's own
        # α6700 photos (ISO 800–6400), the closest match was the full AI result
        # – a blend at 80 % left ~20 % of the noise in flat areas (skin, walls)
        # that Lightroom removes. Texture is kept by the "Details" setting.
        strength = max(strength, 0.85 + 0.15 * float(np.clip((iso_eff - 800) / 2400, 0, 1)))
        return True, min(strength, 1.0), f"Rauschen erkannt (ISO {iso or '?'}, Rauschmaß {sigma * 1000:.1f})"
    return False, max(strength, 0.3), f"kaum Rauschen (ISO {iso or '?'}, Rauschmaß {sigma * 1000:.1f})"


def denoise_strength_for(img: np.ndarray, info: PhotoInfo | None = None) -> tuple[bool, float, str]:
    """Denoising suggestion for a developed preview (e.g. 1600 px)."""
    f = {"noise": float(estimate_noise_robust(img)), "iso": info.iso if info else 0, "profile": camera_profile(info)}
    return denoise_advice(f)

def _recommend(f: dict, scenes: list[tuple[str, float]], has_lens: bool) -> list[Recommendation]:
    names = {n for n, _ in scenes}
    recs: list[Recommendation] = []
    night = "Nacht / wenig Licht" in names
    portrait = "Porträt" in names
    landscape = "Landschaft / Stadtansicht" in names or "Natur / Grün" in names
    arch = "Architektur" in names
    sunset = "Sonnenuntergang" in names
    backlit = "Gegenlicht" in names
    flat = "Flau / dunstig" in names
    bright = "Hell / Schnee" in names

    # -- noise: shown as a suggestion only – denoising is started separately
    need, strength, why = denoise_advice(f)
    if need:
        recs.append(Recommendation("denoise", "KI-Entrauschen (Vorschlag)", why + " – mit „KI-Entrauschen“ "
                                   "starten oder hier anhaken", {"denoise": True,
                                                                "denoise_strength": round(strength, 2)},
                                   enabled=False))

    # -- exposure: bring the median to a scene-dependent target
    target = 0.10 if night else 0.30 if bright else 0.15 if portrait else 0.12
    # exposure is judged on the foreground – a bright sky is handled by the sky mask
    med = max(f["fg_median"], 1e-4)
    ev = math.log2(target / med)
    cam_ev = f.get("camera_ev")
    if cam_ev is not None:
        # The adaptive tone curve (see autotone) expects a "neutral" rendering
        # as Lightroom shows it before editing. Calibrated on 17 α6700 RAWs:
        # the embedded camera JPEG matches that brightness (±0.1 EV), the
        # LibRaw auto brightness does not (-1.9 .. +1.1 EV) -> follow the camera.
        ev = cam_ev
    else:
        # Without a camera reference the tone curve sets the brightness
        # (tested on 33 Lightroom edits: a median target made it worse);
        # only very dark photos as a whole are pre-corrected (a dark
        # foreground under a big sky is not – Lightroom kept those).
        ev_all = math.log2(target / max(f["median"], 1e-4))
        ev = ev_all * 0.5 if ev_all > 2.0 else 0.0
    # do not blow out highlights – a bright sky is darkened separately
    sky_handled = f["sky"] > 0.04
    headroom = math.log2(1.0 / max(f["fg_p999"] if sky_handled else f["p999"], 1e-3))
    if ev > 0:
        # With the camera JPEG as reference its clipping is accepted (the soft
        # shoulder and the tone curve hold highlights back): a sun or lamps in
        # the frame otherwise left photos up to 1.7 EV too dark (dpreview
        # α6700 sample, party photos). Without a reference: careful.
        ev = min(ev, max(headroom, 0.0) + (1.5 if cam_ev is not None else 0.5))
    ev = float(np.clip(ev, f.get("profile", DEFAULT_PROFILE)["ev_min"], 2.0 if not night else 1.5))
    if abs(ev) >= 0.25:   # below a quarter stop the camera exposure is kept
        where = "Vordergrund" if f["sky"] > 0.02 else "Bild"
        why = (f"wie von der Kamera gemessen ({'heller' if ev > 0 else 'dunkler'} als die neutrale Entwicklung)"
               if cam_ev is not None else
               f"{where} ist {'zu dunkel' if ev > 0 else 'zu hell'} (Mitteltöne {med * 100:.1f} %)")
        recs.append(Recommendation("exposure", "Belichtung", why, {"exposure": round(ev * 4) / 4}))

    # -- white balance. Tested on 297 photos: the camera's auto white balance
    # is reliable in daylight, a grey-world estimate is not (coloured city
    # scenes). So: automatic only under artificial/low light, otherwise only
    # an unticked suggestion for very strong casts.
    rb, gg = f["cast_rb"], f["cast_g"]
    ev100 = f.get("ev100")
    artificial = (ev100 is not None and ev100 < 9.5) or bool(names & {"Innen / Kunstlicht", "Innenraum",
                                                                       "Nacht / wenig Licht"})
    strong = abs(rb) > 0.6 or abs(gg) > 0.45
    if not sunset and f.get("neutral_share", 0) > 0.1 and ((artificial and (abs(rb) > 0.35 or abs(gg) > 0.3))
                                                         or strong):
        part = 0.6
        temp = float(np.clip(-rb * part / 1.5 * 100, -35, 35))
        tint = float(np.clip(gg * part / 0.75 * 100, -25, 25)) if abs(gg) > 0.3 else 0.0
        if abs(temp) >= 5 or abs(tint) >= 5:
            what = "warm" if rb > 0 else "kühl"
            auto = artificial
            recs.append(Recommendation(
                "wb", "Weißabgleich" if auto else "Weißabgleich (bitte prüfen)",
                (f"Kunstlicht: graue Flächen wirken {what} – wird zum Teil ausgeglichen" if auto else
                 f"graue Flächen wirken {what} – Häkchen setzen, falls es kein gewollter Look ist"),
                {"wb_temp": round(temp), "wb_tint": round(tint)}, enabled=auto))

    # -- look per scene. Calibrated against Lightroom "Auto" (33 photos) and,
    # in version 3.5, the user's own Lightroom edits (120 α6700 photos, mostly
    # indoor portraits): the AI look at 0.3 instead of 0.6 brought ΔE from 8.2
    # to 6.4 (Lightroom pairs: 7.4 -> 5.8) – at 0.6 blacks were ~9 L* deeper and
    # mid-tones brighter than in those edits. Extra clarity and vibrance made
    # photos harsher and more colourful than Lightroom. Scenes only nudge it.
    look = {"enhance": True, "enhance_strength": 0.3, "local_contrast": 0.0, "vibrance": 0.0, "saturation": 0.0}
    why = "ausgewogener Standard (abgestimmt auf Lightroom-Auto)"
    if landscape or arch:
        look.update(local_contrast=0.1 if arch else 0.05, vibrance=0.05)
        why = "Landschaft/Architektur: etwas mehr Klarheit"
    if portrait:
        look.update(enhance_strength=0.3, saturation=-0.03)
        why = "Porträt: weiche Haut, natürliche Farben"
    if night:
        look.update(enhance_strength=0.25)
        why = "wenig Licht: zurückhaltend, damit kein Rauschen verstärkt wird"
    if sunset:
        look.update(enhance_strength=0.45, vibrance=0.15)
        why = "Sonnenuntergang: warme Farben betonen"
    if flat:
        look["local_contrast"] = max(look["local_contrast"], 0.1)
        why += "; flaues Bild: etwas mehr Klarheit"
    look["enhance_strength"] = round(min(1.0, look["enhance_strength"] * f.get("profile", DEFAULT_PROFILE)
                                         .get("look_scale", 1.0)), 2)
    recs.append(Recommendation("look", "KI-Look & Klarheit", why, look))
    # (the tone curve is added in analyze(), it needs the rendered look)

    # -- sky
    if f["sky"] > 0.04:
        ch = {}
        why = []
        # The auto tone curve already holds back bright skies; compared with
        # Lightroom-Auto (33 photos) extra sky darkening only paid off for
        # (nearly) clipped skies and backlight.
        if f.get("sky_clip", 0) > 0.02 or backlit:
            ch["sky_exposure"] = -0.5 if (f.get("sky_clip", 0) > 0.05 or backlit) else -0.3
            why.append("heller Himmel wird abgedunkelt")
        if f.get("sky_sat", 0) > 0.12 and not sunset:
            ch["sky_saturation"] = 0.1
            why.append("Blau etwas kräftiger")
        if sunset:
            ch["sky_saturation"], ch["sky_temp"] = 0.2, 10.0
            why.append("Abendrot betonen")
        if ch:
            recs.append(Recommendation("sky", "Himmel", ", ".join(why) + f" (Himmel {f['sky'] * 100:.0f} %)", ch))

    # -- subject / faces
    subj_lum = f.get("face_lum") or f.get("subject_lum") or 0
    if (backlit or (portrait and f.get("face_lum", 0) and f["face_lum"] < 0.6 * med)) and subj_lum \
            and (f["subject"] > 0.03 or f["faces"]):
        gain = float(np.clip(math.log2(max(med, 0.05) / max(subj_lum, 1e-3)) * 0.6, 0.3, 1.2))
        recs.append(Recommendation("subject", "Motiv aufhellen", "Motiv/Gesicht dunkler als die Umgebung",
                                   {"subject_exposure": round(gain * 4) / 4}))
    elif "Nahaufnahme / Freisteller" in names:
        recs.append(Recommendation("subject", "Motiv betonen", "scharfes Motiv vor unscharfem Hintergrund",
                                   {"subject_clarity": 0.25, "subject_saturation": 0.1}))

    # -- straightening (only for small, believable tilts)
    tilt = f.get("tilt")
    if tilt is not None and 0.3 <= abs(tilt) <= 3 and (landscape or arch or f["lines_h"] >= 3):
        sure = f.get("tilt_sources", 0) >= 2
        # Tested on real photos: slanted façades/pyramids can look like a tilt,
        # so a tilt seen in only one line direction is offered, not applied.
        recs.append(Recommendation("angle", "Begradigen" if sure else "Begradigen (bitte prüfen)",
                                   f"Horizont und Senkrechte um {tilt:+.1f}° geneigt" if sure else
                                   f"Linien um {tilt:+.1f}° geneigt – Häkchen setzen, falls gewünscht",
                                   {"angle": float(tilt)}, enabled=sure))

    # -- lens
    if has_lens:
        recs.append(Recommendation("lens", "Objektivkorrektur", "Profil gefunden: Verzeichnung, Vignettierung, "
                                   "Farbsäume korrigieren", {"lens_enabled": True, "lens_distortion": 1.0,
                                                             "lens_vignetting": 1.0, "lens_ca": True}))
    return recs


def _tone_rec(pre: np.ndarray) -> Recommendation | None:
    pts, pin, pout = autotone(pre)
    if len(pts) <= 2 or max(abs(y - x) for x, y in pts) < 0.01:
        return None
    shadows, mid, lights = pout[2] - pin[2], pout[4] - pin[4], pout[7] - pin[7]
    why = []
    if shadows > 1.5:
        why.append("Tiefen aufgehellt")
    elif shadows < -1.5:
        why.append("Tiefen kräftiger")
    if abs(mid) > 1.5:
        why.append("Mitteltöne " + ("heller" if mid > 0 else "dunkler"))
    if lights < -1.5:
        why.append("Lichter geschützt")
    elif lights > 1.5:
        why.append("Lichter heller")
    text = ", ".join(why) or "Tonwerte feinjustiert"
    return Recommendation("curve", "Auto-Tonwerte", f"{text} (wie Lightroom-Auto)", {"curve": pts})


def analyze(img: np.ndarray, info: PhotoInfo | None = None, sky=None, subject=None, faces=None,
            has_lens: bool = False, corrected: np.ndarray | None = None,
            camera_preview: np.ndarray | None = None, render=None,
            lens_corrected: np.ndarray | None = None) -> Analysis:
    """``img``: sRGB preview (e.g. 1600 px, as developed), masks with the same size.
    ``corrected``: lens-corrected version for line analysis (optional).
    ``lens_corrected``: ``img`` with vignetting + distortion corrected; the
    camera-JPEG brightness is compared with it when the camera profile says so.
    ``render(settings) -> image``: renders ``img`` with settings (used to fit the
    tone curve on the final look); without it only exposure/WB are simulated."""
    faces = faces or []
    f = _features(img, info, sky, subject, faces)
    f["profile"] = prof = camera_profile(info)
    if corrected is not None:
        f["tilt"], f["tilt_sources"] = detect_angle_ex(corrected)
    if camera_preview is not None:
        # The JPEG embedded in the RAW shows how bright the camera itself
        # wanted the photo (metering, scene mode, DRO).
        cam = camera_preview.astype(np.float32) / (255.0 if camera_preview.dtype == np.uint8 else 1.0)
        cam_l = float(np.median(srgb_to_linear(cam).mean(axis=2)))
        own = lens_corrected if (prof["camera_ref"] == "lens_corrected" and lens_corrected is not None) else img
        own_l = float(np.median(srgb_to_linear(own).mean(axis=2)))
        if cam_l > 1e-4 and own_l > 1e-4:
            f["camera_ev"] = math.log2(cam_l / own_l)
    scenes = _classify(f)
    a = Analysis(scenes, f, _recommend(f, scenes, has_lens))
    try:
        s = a.apply(Settings())
        s.curve = None
        if render is not None:
            pre = render(s)
        else:
            from .color import linear_to_srgb, wb_gains

            pre = linear_to_srgb(np.clip(srgb_to_linear(img) * (wb_gains(s.wb_temp, s.wb_tint)
                                                               * np.float32(2.0 ** s.exposure)), 0, 1))
        rec = _tone_rec(pre)
        if rec is not None:
            a.recommendations.append(rec)
    except Exception as e:  # never let the curve break the one-click optimisation
        log.warning("Auto-Tonwerte fehlgeschlagen: %s", e)
    return a
