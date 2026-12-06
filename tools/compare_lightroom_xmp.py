"""Compare the one-click optimisation with your own Lightroom edits.

Usage:  python tools/compare_lightroom_xmp.py "D:/Fotos 2026" [--limit 50]

Uses RAW files that have a Lightroom XMP sidecar (``DSC00123.ARW`` +
``DSC00123.xmp``). Lightroom's rendering is not stored in the XMP, so the
reference is built from the XMP values: the photo developed neutrally,
brought to the brightness of the camera JPEG (which matched Lightroom's
neutral rendering within ±0.1 EV on α6700 RAWs), then Lightroom's exposure,
vibrance/saturation and tone sliders applied with RAW KI's XMP import model
(``raw_ki.xmp.lightroom_tone_offset``, fitted to real Lightroom exports).

Prints per photo and on average: ΔE (CIE76), brightness difference in EV
and the L* differences at the 2nd/25th/50th/75th/98th percentile.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from raw_ki import enhance  # noqa: E402
from raw_ki.color import apply_curve, linear_to_srgb, saturation, srgb_to_linear  # noqa: E402
from raw_ki.pipeline import Processor, resize_max  # noqa: E402
from raw_ki.raw_io import RAW_EXTENSIONS, load_image  # noqa: E402
from raw_ki.settings import Settings  # noqa: E402
from raw_ki.xmp import _parametric_curve, _parse  # noqa: E402


def lab(im):
    return cv2.cvtColor(np.clip(im, 0, 1).astype(np.float32), cv2.COLOR_RGB2Lab)


def compare(out, ref) -> list[float]:
    lo, lr = lab(cv2.GaussianBlur(out, (0, 0), 2)), lab(cv2.GaussianBlur(ref, (0, 0), 2))
    po = np.percentile(lo[..., 0], [2, 25, 50, 75, 98])
    pr = np.percentile(lr[..., 0], [2, 25, 50, 75, 98])
    yo, yr = (np.median(srgb_to_linear(np.clip(i, 0, 1)).mean(axis=2)) for i in (out, ref))
    return [float(np.linalg.norm(lo - lr, axis=2).mean()), float(np.log2(max(yo, 1e-4) / max(yr, 1e-4)))] + \
        [float(v) for v in po - pr]


def lightroom_reference(neutral: np.ndarray, cam_ev: float, vals: dict, curve) -> np.ndarray:
    def num(k):
        try:
            return float(vals.get("crs:" + k, 0) or 0)
        except ValueError:
            return 0.0

    x = linear_to_srgb(np.clip(srgb_to_linear(neutral) * 2 ** (cam_ev + num("Exposure2012")), 0, None))
    x = enhance.vibrance(np.clip(x, 0, 1), num("Vibrance") / 100)
    x = saturation(x, num("Saturation") / 100)
    c = _parametric_curve(vals, curve)
    return apply_curve(x, c) if c else x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    proc = Processor(use_gpu=False)
    rows = []
    files = [f for f in sorted(args.folder.iterdir()) if f.suffix.lower() in RAW_EXTENSIONS
             and f.with_suffix(".xmp").is_file()]
    for f in files[:args.limit or None]:
        vals, curve, _ = _parse(f.with_suffix(".xmp"))
        if "rawki:Settings" in vals or not any(k.startswith("crs:") for k in vals):
            continue
        small = resize_max(load_image(f, half_size=True), 1600)
        lens = proc.lens_for(f)
        a = proc.analyze(small, f)
        cam_ev = a.features.get("camera_ev")
        if cam_ev is None:
            continue
        s = a.apply(Settings())
        s.denoise = False
        out = resize_max(proc.process_image(small, s, lens), 800)
        neutral = resize_max(proc.process_image(small, Settings(enhance=False, vibrance=0, local_contrast=0), lens), 800)
        d = compare(out, lightroom_reference(neutral, cam_ev, vals, curve))
        rows.append(d)
        print(f"{f.stem}: ΔE {d[0]:5.1f}  EV {d[1]:+.2f}  L* {d[2]:+5.1f} {d[3]:+5.1f} {d[4]:+5.1f} {d[5]:+5.1f} "
              f"{d[6]:+5.1f}  {a.summary()[:50]}", flush=True)
    if rows:
        r = np.array(rows).mean(0)
        print(f"\n{len(rows)} Fotos: ΔE {r[0]:.2f}  EV {r[1]:+.2f}  L* (2/25/50/75/98 %) "
              f"{r[2]:+.1f} {r[3]:+.1f} {r[4]:+.1f} {r[5]:+.1f} {r[6]:+.1f}")


if __name__ == "__main__":
    main()
