"""Edit history (like Lightroom's "Verlauf") and named snapshots per photo.

The history is a list of (label, settings) steps with a current position:
undo/redo move the position, clicking a step jumps to it, and a new edit
after stepping back discards the later steps. History and snapshots are
stored in the photo's sidecar file, so they survive a restart.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .settings import Settings

MAX_STEPS = 100

LABELS = {
    "denoise": "KI-Entrauschen", "denoise_strength": "Rauschred. Luminanz", "denoise_color": "Rauschred. Farbe",
    "denoise_detail": "Rauschred. Details", "denoise_masked": "Rauschred. Himmel/Motiv",
    "raw_denoise": "RAW-Vorentrauschen", "sharpen": "Schärfen", "grain": "Korn",
    "enhance": "KI-Farben & Kontrast", "enhance_strength": "KI-Stärke", "exposure": "Belichtung",
    "local_contrast": "Klarheit", "vibrance": "Dynamik", "saturation": "Sättigung", "wb_temp": "Temperatur",
    "wb_tint": "Tönung", "lens_enabled": "Objektivkorrektur", "lens_distortion": "Verzeichnung",
    "lens_vignetting": "Vignettierung", "lens_ca": "Farbsäume", "lens_autoscale": "Ränder beschneiden",
    "rotate90": "Drehen", "angle": "Begradigen", "crop": "Zuschneiden", "crop_aspect": "Seitenverhältnis",
    "curve": "Gradationskurve", "sky_exposure": "Himmel Belichtung", "sky_saturation": "Himmel Sättigung",
    "sky_temp": "Himmel Temperatur", "subject_exposure": "Motiv Belichtung", "subject_clarity": "Motiv Klarheit",
    "subject_saturation": "Motiv Sättigung",
}
_PERCENT = {"denoise_strength", "denoise_color", "denoise_detail", "denoise_masked", "raw_denoise", "sharpen",
            "grain", "enhance_strength", "local_contrast", "lens_distortion", "lens_vignetting", "subject_clarity"}
_SIGNED100 = {"vibrance", "saturation", "sky_saturation", "subject_saturation"}


def _value(key: str, v) -> str:
    if isinstance(v, bool):
        return "ein" if v else "aus"
    if key in ("exposure", "sky_exposure", "subject_exposure"):
        return f"{v:+.2f} EV"
    if key in _PERCENT:
        return f"{v * 100:.0f} %"
    if key in _SIGNED100:
        return f"{v * 100:+.0f}"
    if key == "angle":
        return f"{v:+.1f}°"
    if key in ("wb_temp", "wb_tint", "sky_temp"):
        return f"{v:+.0f}"
    if key == "rotate90":
        return f"{(v % 4) * 90}°"
    if key in ("crop", "curve"):
        return "geändert" if v else "zurückgesetzt"
    return str(v)


def describe_change(old: Settings | None, new: Settings) -> str:
    """Short German text for the history list, e.g. "Belichtung +0.50 EV"."""
    if old is None:
        return "Bearbeitet"
    a, b = old.to_dict(), new.to_dict()
    changed = [k for k in b if a.get(k) != b.get(k)]
    if not changed:
        return "Keine Änderung"
    if len(changed) == 1:
        k = changed[0]
        return f"{LABELS.get(k, k)}: {_value(k, getattr(new, k))}"
    names = [LABELS.get(k, k) for k in changed]
    if len(names) <= 3:
        return ", ".join(names)
    return f"{', '.join(names[:2])} und {len(names) - 2} weitere"


@dataclass
class History:
    steps: list = field(default_factory=list)      # [(label, settings dict)]
    pos: int = -1

    def reset(self, s: Settings, label: str = "Geöffnet"):
        self.steps = [(label, s.to_dict())]
        self.pos = 0

    def current(self) -> Settings | None:
        return Settings.from_dict(self.steps[self.pos][1]) if 0 <= self.pos < len(self.steps) else None

    def push(self, s: Settings, label: str | None = None) -> bool:
        """Record ``s`` as a new step (after the current position)."""
        cur = self.current()
        if cur is not None and cur.to_dict() == s.to_dict():
            return False
        if label is None:
            label = describe_change(cur, s)
        del self.steps[self.pos + 1:]
        self.steps.append((label, s.to_dict()))
        if len(self.steps) > MAX_STEPS:
            del self.steps[:len(self.steps) - MAX_STEPS]
        self.pos = len(self.steps) - 1
        return True

    def can_undo(self) -> bool:
        return self.pos > 0

    def can_redo(self) -> bool:
        return self.pos < len(self.steps) - 1

    def undo(self) -> Settings | None:
        if not self.can_undo():
            return None
        self.pos -= 1
        return self.current()

    def redo(self) -> Settings | None:
        if not self.can_redo():
            return None
        self.pos += 1
        return self.current()

    def goto(self, i: int) -> Settings | None:
        if 0 <= i < len(self.steps):
            self.pos = i
            return self.current()
        return None

    def to_list(self) -> dict:
        return {"pos": self.pos, "steps": [[lbl, d] for lbl, d in self.steps]}

    @classmethod
    def from_list(cls, d) -> "History":
        h = cls()
        if isinstance(d, dict) and isinstance(d.get("steps"), list):
            for st in d["steps"][-MAX_STEPS:]:
                if isinstance(st, (list, tuple)) and len(st) == 2 and isinstance(st[1], dict):
                    h.steps.append((str(st[0]), st[1]))
            try:
                h.pos = min(max(int(d.get("pos", len(h.steps) - 1)), -1), len(h.steps) - 1)
            except (TypeError, ValueError):
                h.pos = len(h.steps) - 1
        return h


def snapshots_from(d) -> list:
    """Validated list of [name, settings dict] from a sidecar."""
    out = []
    if isinstance(d, list):
        for sn in d:
            if isinstance(sn, (list, tuple)) and len(sn) == 2 and isinstance(sn[1], dict):
                out.append([str(sn[0]), sn[1]])
    return out
