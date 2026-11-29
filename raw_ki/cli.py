"""Command line batch mode:  RawKI.exe --cli FOTOS... -o AUSGABE"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .pipeline import Processor, Settings
from .raw_io import is_supported


def collect(inputs: list[str]) -> list[Path]:
    files: list[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            files += sorted(f for f in p.iterdir() if f.is_file() and is_supported(f))
        elif p.is_file():
            files.append(p)
        else:
            print(f"Nicht gefunden: {p}", file=sys.stderr)
    return files


def main(argv: list[str] | None = None) -> int:
    d = Settings()
    ap = argparse.ArgumentParser(prog="RawKI --cli", description="RAW-Fotos mit lokaler KI entrauschen und verbessern.")
    ap.add_argument("inputs", nargs="+", help="RAW-Dateien (.ARW) oder Ordner")
    ap.add_argument("-o", "--output", default=None, help="Ausgabeordner (Standard: Unterordner 'KI_JPG')")
    ap.add_argument("--no-denoise", action="store_true", help="nicht entrauschen")
    ap.add_argument("--denoise-strength", type=float, default=d.denoise_strength)
    ap.add_argument("--no-enhance", action="store_true", help="KI-Farbe/Kontrast aus")
    ap.add_argument("--enhance-strength", type=float, default=d.enhance_strength)
    ap.add_argument("--exposure", type=float, default=d.exposure, help="Belichtung in EV")
    ap.add_argument("--local-contrast", type=float, default=d.local_contrast)
    ap.add_argument("--vibrance", type=float, default=d.vibrance)
    ap.add_argument("-q", "--quality", type=int, default=d.jpeg_quality)
    ap.add_argument("--max-size", type=int, default=0, help="längste Seite in Pixel (0 = Original)")
    ap.add_argument("--suffix", default=d.suffix)
    ap.add_argument("--cpu", action="store_true", help="GPU nicht verwenden")
    a = ap.parse_args(argv)

    s = Settings(denoise=not a.no_denoise, denoise_strength=a.denoise_strength,
                 enhance=not a.no_enhance, enhance_strength=a.enhance_strength,
                 exposure=a.exposure, local_contrast=a.local_contrast, vibrance=a.vibrance,
                 jpeg_quality=a.quality, max_size=a.max_size, suffix=a.suffix, use_gpu=not a.cpu)
    files = collect(a.inputs)
    if not files:
        print("Keine Fotos gefunden.", file=sys.stderr)
        return 1

    proc = Processor(use_gpu=s.use_gpu)
    print(proc.model_status())
    if s.denoise:
        print(f"Rechengerät: {proc.denoiser.device}")
    errors = 0
    for i, f in enumerate(files, 1):
        out_dir = Path(a.output) if a.output else f.parent / "KI_JPG"
        t0 = time.time()
        last = [""]

        def status(msg, frac, _i=i):
            line = f"\r[{_i}/{len(files)}] {f.name}: {msg} {frac * 100:5.1f}%"
            if line != last[0]:
                print(line, end="", flush=True)
                last[0] = line

        try:
            dest = proc.process_file(f, out_dir, s, status)
            print(f"\r[{i}/{len(files)}] {f.name} -> {dest}  ({time.time() - t0:.1f} s)" + " " * 20)
        except Exception as e:  # keep going with the next photo
            errors += 1
            print(f"\r[{i}/{len(files)}] {f.name}: FEHLER {e}" + " " * 20, file=sys.stderr)
    return 1 if errors else 0
