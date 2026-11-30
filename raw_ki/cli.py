"""Command line batch mode:  RawKI-cli.exe FOTOS/ORDNER ... [-o AUSGABE]

Each photo uses its own settings from the GUI (sidecar file) if present,
otherwise the chosen preset. Several instances (e.g. from the Explorer
context menu) are processed one after another, not in parallel.
"""
from __future__ import annotations

import argparse
import contextlib
import sys
import time
from pathlib import Path

from .appdirs import data_dir, setup_logging
from .export_formats import FORMATS, LEGACY
from .pipeline import Processor
from .raw_io import ImageLoadError, is_supported
from .settings import BUILTIN_PRESETS, ExportOptions, PresetStore, SidecarStore, preset_settings


def collect(inputs: list[str], recursive: bool = False) -> list[Path]:
    files: list[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            it = p.rglob("*") if recursive else p.iterdir()
            files += sorted((f for f in it if f.is_file() and is_supported(f) and "KI_JPG" not in f.parts),
                            key=lambda f: str(f).lower())
        elif p.is_file() and is_supported(p):
            files.append(p)
        else:
            print(f"Übersprungen (nicht gefunden oder kein Foto): {p}", file=sys.stderr)
    seen, out = set(), []
    for f in files:
        if f.resolve() not in seen:
            seen.add(f.resolve())
            out.append(f)
    return out


@contextlib.contextmanager
def exclusive():
    """Inter-process lock so parallel invocations run one after another."""
    path = data_dir() / "cli.lock"
    f = open(path, "a+")
    try:
        if sys.platform == "win32":
            import msvcrt

            while True:
                try:
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
                    break
                except OSError:
                    time.sleep(0.5)
        else:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX)
        yield
    finally:
        try:
            if sys.platform == "win32":
                import msvcrt

                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        f.close()


SLIDER_KEYS = ("denoise_strength", "denoise_color", "denoise_detail", "denoise_masked", "raw_denoise",
               "sharpen", "grain")


def main(argv: list[str] | None = None) -> int:
    setup_logging()
    presets = PresetStore()
    o = ExportOptions()
    ap = argparse.ArgumentParser(prog="RawKI-cli", description="RAW-Fotos mit lokaler KI entrauschen und verbessern.")
    ap.add_argument("inputs", nargs="*", help="RAW-Dateien (.ARW, .CR3 …) oder Ordner")
    ap.add_argument("-o", "--output", default="", help="Ausgabeordner (Standard: Unterordner 'KI_JPG')")
    ap.add_argument("-r", "--recursive", action="store_true", help="Unterordner einbeziehen")
    ap.add_argument("-p", "--preset", default="Ausgewogen (Standard)",
                    help="Preset für Fotos ohne eigene Einstellungen: " + ", ".join(presets.names()))
    ap.add_argument("--ignore-sidecar", action="store_true", help="Einstellungen aus der App ignorieren")
    ap.add_argument("--auto", action="store_true",
                    help="Fotos ohne eigene Einstellungen automatisch optimieren (Szene erkennen, empfohlene "
                         "Korrekturen anwenden)")
    ap.add_argument("--auto-staerke", type=float, default=100.0, metavar="PROZENT",
                    help="Stärke der Auto-Optimierung 0–100 %% (Standard 100)")
    ap.add_argument("--denoise", action="store_true",
                    help="KI-Entrauschen einschalten (Stärke nach gemessenem Rauschen)")
    ap.add_argument("--no-denoise", action="store_true", help="nicht entrauschen (auch wenn in der App eingestellt)")
    for opt, key, text in (("--luminanz", "denoise_strength", "Entrauschen Helligkeitsrauschen"),
                           ("--farbrauschen", "denoise_color", "Entrauschen Farbrauschen"),
                           ("--details", "denoise_detail", "Details nach dem Entrauschen erhalten"),
                           ("--maskiert", "denoise_masked", "Himmel/Hintergrund stärker entrauschen als das Motiv"),
                           ("--raw-entrauschen", "raw_denoise", "Vorentrauschen der Sensordaten vor dem Demosaicing"),
                           ("--schaerfen", "sharpen", "Nachschärfen"), ("--korn", "grain", "Filmkorn")):
        ap.add_argument(opt, type=float, default=None, metavar="PROZENT", dest=key, help=f"{text} 0–100 %%")
    ap.add_argument("--xmp", action="store_true",
                    help="zusätzlich eine Lightroom-kompatible XMP-Datei neben jedes Foto schreiben")
    ap.add_argument("--no-lens", action="store_true", help="keine Objektivkorrektur")
    ap.add_argument("-f", "--format", default="JPG",
                    help="Format(e), mit Komma getrennt: " + ", ".join(FORMATS) + " (z. B. JPG,TIFF16)")
    ap.add_argument("-q", "--quality", type=int, default=o.quality, help="Qualität 30–100 (verlustbehaftete Formate)")
    ap.add_argument("--watermark", default="", help="Text-Wasserzeichen, z. B. \"© Max Muster\"")
    ap.add_argument("--list-formats", action="store_true", help="Formate mit Qualitätshinweisen anzeigen")
    ap.add_argument("--max-size", type=int, default=0, help="längste Seite in Pixel (0 = Original)")
    ap.add_argument("--name", default=o.name_template,
                    help="Dateiname, Platzhalter {name} {date} {time} {camera} {lens} {iso} {n}")
    ap.add_argument("--min-rating", type=int, default=0, help="nur Fotos mit mindestens N Sternen")
    ap.add_argument("--cpu", action="store_true", help="Grafikkarte nicht verwenden")
    ap.add_argument("--pause", action="store_true", help="Fenster am Ende offen lassen")
    if argv is None:
        argv = sys.argv[1:]
    if "--list-formats" in argv:
        for f in FORMATS.values():
            mark = "" if f.available() else "  (nicht verfügbar)"
            print(f"{f.key:7s} {f.label} – {f.bits}{mark}\n        {f.info}\n")
        return 0
    a = ap.parse_args(argv)
    if not a.inputs:
        ap.error("Bitte Fotos oder Ordner angeben")
    try:
        return _run(a, presets)
    finally:
        if a.pause:
            with contextlib.suppress(Exception):
                input("\nFertig – Enter drücken zum Schließen …")


def _run(a, presets: PresetStore) -> int:
    values = presets.get(a.preset)
    if values is None:
        print(f"Unbekanntes Preset „{a.preset}“. Verfügbar: {', '.join(presets.names())}", file=sys.stderr)
        values = BUILTIN_PRESETS["Ausgewogen (Standard)"]
    default = preset_settings(values)
    keys = [k.strip().upper() for k in a.format.replace("+", ",").split(",") if k.strip()]
    keys = sum((LEGACY.get(k, [k]) for k in keys), [])
    bad = [k for k in keys if k not in FORMATS]
    if bad:
        print(f"Unbekanntes Format: {', '.join(bad)}. Verfügbar: {', '.join(FORMATS)}", file=sys.stderr)
        return 2
    opts = ExportOptions(out_dir=a.output, name_template=a.name, formats=keys, quality=a.quality,
                         max_size=a.max_size, use_gpu=not a.cpu, min_rating=a.min_rating,
                         watermark_text=a.watermark)
    files = collect(a.inputs, a.recursive)
    if not files:
        print("Keine Fotos gefunden.", file=sys.stderr)
        return 1
    sidecars = SidecarStore()
    with exclusive():
        proc = Processor(use_gpu=opts.use_gpu)
        print(proc.model_status())
        errors = done = 0
        t_all = time.time()
        for i, f in enumerate(files, 1):
            state = sidecars.load(f, default)
            if a.ignore_sidecar:
                state.settings = default.copy()
            s = state.settings
            if a.auto and (not state.edited or a.ignore_sidecar):
                try:
                    s, analysis = proc.auto_settings(f, s, a.auto_staerke / 100.0)
                    print(f"[{i}/{len(files)}] {f.name}: erkannt {analysis.summary()}")
                except Exception as e:
                    print(f"[{i}/{len(files)}] {f.name}: Auto-Optimierung fehlgeschlagen ({e})", file=sys.stderr)
            if a.denoise and not a.no_denoise:
                try:
                    s, why = proc.denoise_settings(f, s)
                    print(f"[{i}/{len(files)}] {f.name}: Entrauschen {s.denoise_strength * 100:.0f} % ({why})")
                except Exception as e:
                    print(f"[{i}/{len(files)}] {f.name}: Rauschmessung fehlgeschlagen ({e})", file=sys.stderr)
                    s.denoise = True
            if a.no_denoise:
                s.denoise = False
            for key in SLIDER_KEYS:
                v = getattr(a, key, None)
                if v is not None:
                    setattr(s, key, min(max(v / 100.0, 0.0), 1.0))
            if a.no_lens:
                s.lens_enabled = False
            if state.rating < 0 or (a.min_rating and state.rating < a.min_rating):
                print(f"[{i}/{len(files)}] {f.name}: übersprungen (Bewertung)")
                continue
            t0 = time.time()
            last = [""]

            def status(msg, frac, _i=i, _f=f):
                line = f"\r[{_i}/{len(files)}] {_f.name}: {msg} {frac * 100:5.1f}%"
                if line != last[0]:
                    print(line.ljust(100), end="", flush=True)
                    last[0] = line

            try:
                out = proc.export_file(f, s, opts, i, status, rating=state.rating)
                state.exported = str(out[0])
                if a.xmp:
                    from .xmp import write_xmp

                    write_xmp(f, s, state.rating)
                sidecars.save(f, state)
                done += 1
                print(f"\r[{i}/{len(files)}] {f.name} -> {out[0]}  ({time.time() - t0:.1f} s)".ljust(100))
            except ImageLoadError as e:
                errors += 1
                print(f"\r[{i}/{len(files)}] FEHLER: {e}".ljust(100), file=sys.stderr)
            except KeyboardInterrupt:
                print("\nAbgebrochen.")
                return 130
            except Exception as e:  # keep going with the next photo
                errors += 1
                print(f"\r[{i}/{len(files)}] {f.name}: FEHLER {type(e).__name__}: {e}".ljust(100), file=sys.stderr)
        print(f"\n{done} exportiert, {errors} Fehler, {time.time() - t_all:.0f} s")
    return 1 if errors else 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
