"""Per-photo edit settings, export options, presets and sidecar files."""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

from .appdirs import data_dir

log = logging.getLogger(__name__)
SIDECAR_SUFFIX = ".rawki.json"

# Groups of settings (used for "paste settings" and presets)
GROUPS = {
    "denoise": ("KI-Entrauschen", ["denoise", "denoise_strength", "denoise_color", "denoise_detail",
                                   "denoise_masked", "raw_denoise"]),
    "detail": ("Schärfen & Korn", ["sharpen", "grain"]),
    "look": ("KI-Look & Licht", ["enhance", "enhance_strength", "exposure", "local_contrast", "vibrance", "saturation"]),
    "wb": ("Weißabgleich", ["wb_temp", "wb_tint"]),
    "lens": ("Objektivkorrektur", ["lens_enabled", "lens_distortion", "lens_vignetting", "lens_ca", "lens_autoscale"]),
    "curve": ("Gradationskurve", ["curve"]),
    "masks": ("KI-Masken (Himmel & Motiv)", ["sky_exposure", "sky_saturation", "sky_temp",
                                            "subject_exposure", "subject_clarity", "subject_saturation"]),
    "geometry": ("Drehen & Zuschnitt", ["rotate90", "angle", "crop", "crop_aspect"]),
}


@dataclass
class Settings:
    """Everything that changes how one photo looks (stored per photo)."""
    denoise: bool = False              # only on request ("KI-Entrauschen" button), it is slow
    denoise_strength: float = 1.0      # 0..1, luminance noise
    denoise_color: float = 1.0         # 0..1, colour noise
    denoise_detail: float = 0.2        # 0..1, texture brought back where the photo has structure
    denoise_masked: float = 0.0        # 0..1, sky/background stronger, subject gentler
    raw_denoise: float = 0.0           # 0..1, on the sensor data before demosaicing
    sharpen: float = 0.0               # 0..1, edge-aware sharpening
    grain: float = 0.0                 # 0..1, film grain
    enhance: bool = True
    enhance_strength: float = 0.6      # 0..1
    exposure: float = 0.0              # EV -3..3
    local_contrast: float = 0.2        # 0..1
    vibrance: float = 0.15             # -1..1
    saturation: float = 0.0            # -1 (B&W) .. 1
    wb_temp: float = 0.0               # -100 (cooler) .. 100 (warmer)
    wb_tint: float = 0.0               # -100 (green) .. 100 (magenta)
    lens_enabled: bool = True
    lens_distortion: float = 1.0       # 0..1.5
    lens_vignetting: float = 1.0       # 0..1.5
    lens_ca: bool = True
    lens_autoscale: bool = True
    rotate90: int = 0                  # quarter turns clockwise
    angle: float = 0.0                 # straighten, degrees -45..45
    crop: tuple | None = None          # (x, y, w, h) normalised, after rotation
    crop_aspect: str = "Frei"
    curve: tuple | None = None         # ((x, y), ...) control points, None = linear
    sky_exposure: float = 0.0          # EV
    sky_saturation: float = 0.0
    sky_temp: float = 0.0
    subject_exposure: float = 0.0      # EV
    subject_clarity: float = 0.0
    subject_saturation: float = 0.0

    _RANGES = {
        "denoise_strength": (0, 1), "denoise_color": (0, 1), "denoise_detail": (0, 1),
        "denoise_masked": (0, 1), "raw_denoise": (0, 1), "sharpen": (0, 1), "grain": (0, 1),
        "enhance_strength": (0, 1), "exposure": (-3, 3),
        "local_contrast": (0, 1), "vibrance": (-1, 1), "saturation": (-1, 1),
        "wb_temp": (-100, 100), "wb_tint": (-100, 100), "lens_distortion": (0, 1.5),
        "lens_vignetting": (0, 1.5), "angle": (-45, 45),
        "sky_exposure": (-2, 2), "sky_saturation": (-1, 1), "sky_temp": (-100, 100),
        "subject_exposure": (-2, 2), "subject_clarity": (0, 1), "subject_saturation": (-1, 1),
    }

    def to_dict(self) -> dict:
        d = asdict(self)
        d["crop"] = list(self.crop) if self.crop else None
        d["curve"] = [list(p) for p in self.curve] if self.curve else None
        return d

    @classmethod
    def from_dict(cls, d: dict | None, base: "Settings | None" = None) -> "Settings":
        """Tolerant loader: unknown keys are ignored, bad values keep the default."""
        s = replace(base) if base else cls()
        if not isinstance(d, dict):
            return s
        for f in fields(cls):
            if f.name not in d or f.name.startswith("_"):
                continue
            v = d[f.name]
            cur = getattr(s, f.name)
            try:
                if f.name == "crop":
                    v = _valid_crop(v)
                elif f.name == "curve":
                    v = valid_curve(v)
                elif isinstance(cur, bool):
                    v = v if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes")
                elif isinstance(cur, int):
                    v = int(v) % 4 if f.name == "rotate90" else int(v)
                elif isinstance(cur, float):
                    v = float(v)
                    if not math.isfinite(v):
                        continue
                    lo, hi = cls._RANGES.get(f.name, (-math.inf, math.inf))
                    v = min(max(v, lo), hi)
                elif isinstance(cur, str):
                    v = str(v)
                setattr(s, f.name, v)
            except (TypeError, ValueError):
                log.debug("Ignoriere ungültigen Wert %s=%r", f.name, v)
        return s

    def copy(self) -> "Settings":
        return replace(self)

    def merged(self, other: "Settings", groups: list[str]) -> "Settings":
        """Return a copy with the given setting groups taken from ``other``."""
        s = self.copy()
        for g in groups:
            for name in GROUPS[g][1]:
                setattr(s, name, getattr(other, name))
        return s

    def is_default(self) -> bool:
        return self.to_dict() == Settings().to_dict()


def valid_curve(v):
    """Sorted control points in [0, 1]; None for a missing/linear curve."""
    if not v:
        return None
    pts = []
    for p in v:
        x, y = float(p[0]), float(p[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        pts.append((min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)))
    pts.sort()
    out = []
    for p in pts:  # unique x
        if not out or p[0] - out[-1][0] > 1e-3:
            out.append(p)
    if len(out) < 2 or out == [(0.0, 0.0), (1.0, 1.0)]:
        return None
    return tuple(out)


def _valid_crop(v):
    if not v:
        return None
    x, y, w, h = (float(a) for a in v)
    if not all(math.isfinite(a) for a in (x, y, w, h)) or w < 0.01 or h < 0.01:
        return None
    x, y = min(max(x, 0.0), 0.99), min(max(y, 0.0), 0.99)
    return (x, y, min(w, 1 - x), min(h, 1 - y))


@dataclass
class ExportOptions:
    """Global export options (not per photo)."""
    out_dir: str = ""                  # "" = subfolder next to the RAWs
    subfolder: str = "KI_Export"
    name_template: str = "{name}_ki"
    formats: list = field(default_factory=lambda: ["JPG"])   # keys of export_formats.FORMATS
    quality: int = 92                  # for lossy formats
    max_size: int = 0                  # longest side, 0 = full resolution
    web_copy: bool = False             # additional small JPG in subfolder "Web"
    web_size: int = 2048
    xmp_sidecar: bool = False          # also write <photo>.xmp for Lightroom
    min_rating: int = 0                # only export photos with >= stars
    skip_rejected: bool = True
    use_gpu: bool = True
    watermark_text: str = ""
    watermark_pos: str = "unten rechts"
    watermark_size: float = 3.0        # % of the short side
    watermark_opacity: float = 0.6

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        o = cls()
        if not isinstance(d, dict):
            return o
        d = dict(d)
        if "jpeg_quality" in d and "quality" not in d:   # settings of version 2.0
            d["quality"] = d["jpeg_quality"]
        if "format" in d and "formats" not in d:
            from .export_formats import LEGACY

            d["formats"] = LEGACY.get(str(d["format"]), ["JPG"])
        for f in fields(cls):
            if f.name not in d:
                continue
            try:
                cur = getattr(o, f.name)
                v = d[f.name]
                if isinstance(cur, bool):
                    v = v if isinstance(v, bool) else str(v).lower() in ("1", "true")
                elif isinstance(cur, list):
                    v = [str(x) for x in (v if isinstance(v, (list, tuple)) else str(v).split(","))]
                else:
                    v = type(cur)(v)
                setattr(o, f.name, v)
            except (TypeError, ValueError):
                pass
        from .export_formats import FORMATS

        o.formats = [k for k in dict.fromkeys(o.formats) if k in FORMATS] or ["JPG"]
        o.quality = min(max(o.quality, 30), 100)
        o.max_size = max(0, o.max_size)
        o.watermark_size = min(max(o.watermark_size, 0.5), 20.0)
        o.watermark_opacity = min(max(o.watermark_opacity, 0.05), 1.0)
        return o


# --------------------------------------------------------------------------
# Presets
# --------------------------------------------------------------------------
BUILTIN_PRESETS: dict[str, dict] = {
    "Ausgewogen (Standard)": {},
    "Natürlich": {"denoise_strength": 0.8, "enhance_strength": 0.5, "local_contrast": 0.1, "vibrance": 0.05},
    "Kräftig": {"enhance_strength": 1.0, "local_contrast": 0.35, "vibrance": 0.3, "saturation": 0.05},
    "High-ISO / Nacht": {"denoise": True, "denoise_strength": 1.0, "enhance_strength": 0.6, "exposure": 0.3,
                         "local_contrast": 0.1, "vibrance": 0.1},
    "Landschaft": {"enhance_strength": 0.9, "local_contrast": 0.4, "vibrance": 0.35},
    "Porträt": {"denoise_strength": 0.9, "enhance_strength": 0.6, "local_contrast": 0.05, "vibrance": 0.0,
                "wb_temp": 5.0},
    "Kontrastreich (S-Kurve)": {"enhance_strength": 0.7, "local_contrast": 0.3,
                                "curve": [[0, 0], [0.25, 0.2], [0.75, 0.82], [1, 1]]},
    "Matt / Film": {"enhance_strength": 0.5, "vibrance": -0.1, "saturation": -0.15,
                    "curve": [[0, 0.08], [0.3, 0.3], [0.75, 0.76], [1, 0.95]]},
    "Schwarzweiß": {"enhance_strength": 0.7, "local_contrast": 0.35, "saturation": -1.0, "vibrance": 0.0},
}
PRESET_KEYS = GROUPS["denoise"][1] + GROUPS["detail"][1] + GROUPS["look"][1] + GROUPS["wb"][1] + GROUPS["curve"][1]


def preset_settings(values: dict, base: Settings | None = None) -> Settings:
    """Apply a preset (only look-related keys) on top of ``base``."""
    base = base.copy() if base else Settings()
    full = Settings().to_dict()
    full.update({k: v for k, v in values.items() if k in PRESET_KEYS})
    # Denoising is switched on separately; a preset only changes it when it says so.
    keys = [k for k in PRESET_KEYS if k not in GROUPS["denoise"][1] or k in values]
    return Settings.from_dict({k: full[k] for k in keys}, base)


class PresetStore:
    def __init__(self, path: Path | None = None):
        self.path = path or data_dir() / "presets.json"
        self.user: dict[str, dict] = {}
        try:
            if self.path.exists():
                d = json.loads(self.path.read_text("utf-8"))
                if isinstance(d, dict):
                    self.user = {str(k): v for k, v in d.items() if isinstance(v, dict)}
        except Exception as e:
            log.warning("Presets konnten nicht gelesen werden: %s", e)

    def names(self) -> list[str]:
        return list(BUILTIN_PRESETS) + sorted(self.user)

    def get(self, name: str) -> dict | None:
        return self.user.get(name, BUILTIN_PRESETS.get(name))

    def is_builtin(self, name: str) -> bool:
        return name in BUILTIN_PRESETS

    def save(self, name: str, s: Settings):
        d = s.to_dict()
        self.user[name] = {k: d[k] for k in PRESET_KEYS}
        self._write()

    def delete(self, name: str):
        if self.user.pop(name, None) is not None:
            self._write()

    def _write(self):
        atomic_write_text(self.path, json.dumps(self.user, indent=2, ensure_ascii=False))


# --------------------------------------------------------------------------
# Sidecar files: "<photo>.rawki.json" next to the RAW, or in the app data
# folder if the RAW folder is read-only (e.g. a write-protected SD card).
# --------------------------------------------------------------------------
@dataclass
class PhotoState:
    settings: Settings = field(default_factory=Settings)
    rating: int = 0           # 0..5, -1 = rejected
    exported: str = ""        # path of the last export
    edited: bool = False
    history: dict | None = None   # history.History.to_list()
    snapshots: list = field(default_factory=list)   # [[name, settings dict]]


class SidecarStore:
    def __init__(self, fallback_dir: Path | None = None):
        self.fallback_dir = fallback_dir or data_dir() / "sidecars"

    def _paths(self, photo: Path) -> list[Path]:
        h = hashlib.sha1(str(photo.resolve()).lower().encode("utf-8")).hexdigest()[:20]
        return [photo.with_name(photo.name + SIDECAR_SUFFIX), self.fallback_dir / f"{h}.json"]

    def load(self, photo: Path, default: Settings | None = None) -> PhotoState:
        for p in self._paths(Path(photo)):
            try:
                if p.is_file():
                    d = json.loads(p.read_text("utf-8"))
                    st = PhotoState(Settings.from_dict(d.get("settings"), default))
                    st.rating = max(-1, min(5, int(d.get("rating", 0))))
                    st.exported = str(d.get("exported", ""))
                    st.edited = bool(d.get("edited", True))
                    if isinstance(d.get("history"), dict):
                        st.history = d["history"]
                    if isinstance(d.get("snapshots"), list):
                        from .history import snapshots_from

                        st.snapshots = snapshots_from(d["snapshots"])
                    return st
            except Exception as e:
                log.warning("Sidecar %s defekt, wird ignoriert: %s", p, e)
        return PhotoState(default.copy() if default else Settings())

    def save(self, photo: Path, state: PhotoState) -> bool:
        d = {"version": 1, "settings": state.settings.to_dict(), "rating": state.rating,
             "exported": state.exported, "edited": state.edited}
        if state.history:
            d["history"] = state.history
        if state.snapshots:
            d["snapshots"] = state.snapshots
        payload = json.dumps(d, indent=None if state.history else 1, ensure_ascii=False)
        for p in self._paths(Path(photo)):
            try:
                atomic_write_text(p, payload)
                return True
            except OSError:
                continue
        log.error("Einstellungen für %s konnten nicht gespeichert werden", photo)
        return False


def atomic_write_text(path: Path, text: str):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)
