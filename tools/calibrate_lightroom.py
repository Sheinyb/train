"""Compare the one-click optimisation with Lightroom-Auto edits.

Usage:  python tools/calibrate_lightroom.py "C:/RAW Testbilder" [--refit]

Reference pairs found in the folder (Lightroom writes its settings as XMP
into exported JPGs): NAME.jpg (unedited Lightroom export of NAME.ARW) +
NAME-Enhanced-NR.jpg (Lightroom export with "Auto"). The app runs on the
unedited export and is compared pixel by pixel with the Auto export.

Prints ΔE (CIE76, mean over the photo), brightness error in EV and the
mean L* differences in shadows/highlights. With --refit the regression
weights for autoopt.AUTOTONE_W are fitted again and printed.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from raw_ki import autoopt  # noqa: E402
from raw_ki.pipeline import Processor, resize_max  # noqa: E402
from raw_ki.settings import Settings  # noqa: E402

TONE = ("Exposure2012", "Contrast2012", "Highlights2012", "Shadows2012", "Whites2012", "Blacks2012")


def xmp(path: Path) -> dict:
    with open(path, "rb") as f:
        m = re.search(rb"<x:xmpmeta.*?</x:xmpmeta>", f.read(3_000_000), re.S)
    if not m:
        return {}
    x = m.group(0).decode("utf8", "replace")
    d = {k: float(v) for k, v in re.findall(r'crs:(\w+2012)="([-+0-9.]+)"', x)}
    raw = re.search(r'crs:RawFileName="([^"]*)"', x)
    d["raw"] = raw.group(1) if raw else ""
    d["auto"] = "AutoToneDigest" in x
    return d


def load(path: Path, size=1600) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)[..., ::-1].astype(np.float32) / 255
    return resize_max(im, size)


def lab(im):
    return cv2.cvtColor(np.clip(im, 0, 1).astype(np.float32), cv2.COLOR_RGB2Lab)


def compare(out, ref) -> dict:
    if out.shape != ref.shape:
        out = cv2.resize(out, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_AREA)
    lo, lr = lab(cv2.GaussianBlur(out, (0, 0), 2)), lab(cv2.GaussianBlur(ref, (0, 0), 2))
    po, pr = np.percentile(lo[..., 0], [2, 50, 98]), np.percentile(lr[..., 0], [2, 50, 98])
    yo, yr = (np.median(autoopt.srgb_to_linear(np.clip(i, 0, 1)).mean(axis=2)) for i in (out, ref))
    return {"dE": float(np.linalg.norm(lo - lr, axis=2).mean()), "ev": float(np.log2(max(yo, 1e-4) / max(yr, 1e-4))),
            "L02": po[0] - pr[0], "L50": po[1] - pr[1], "L98": po[2] - pr[2]}


def jpg_pairs(folder: Path):
    for f in sorted(folder.glob("*.jpg")):
        if "-Enhanced" in f.stem:
            continue
        e = f.with_name(f.stem + "-Enhanced-NR.jpg")
        if not e.exists():
            continue
        a, b = xmp(f), xmp(e)
        if a.get("raw", "").upper().endswith((".ARW", ".CR3", ".CR2")) and not any(a.get(k) for k in TONE) and b.get("auto"):
            yield f, e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--refit", action="store_true", help="fit AUTOTONE_W again")
    args = ap.parse_args()
    proc = Processor(use_gpu=False)
    rows, X, Y = [], [], []
    for neutral, auto in jpg_pairs(args.folder):
        img, ref = load(neutral), load(auto)
        a = proc.analyze(img, None)
        s = a.apply(Settings())
        s.denoise = False
        out = proc.process_image(img, s, None)
        d0, d = compare(img, ref), compare(out, ref)
        rows.append((d0, d))
        print(f"{neutral.stem}: ΔE {d['dE']:5.1f} (unbearbeitet {d0['dE']:5.1f})  EV {d['ev']:+.2f}  "
              f"Tiefen {d['L02']:+5.1f}  Lichter {d['L98']:+5.1f}  {a.summary()}")
        if args.refit:
            s.curve = None
            pre = proc.process_image(img, s, None)
            X.append(np.percentile(lab(pre)[..., 0], autoopt.AUTOTONE_Q))
            Y.append(np.percentile(lab(ref)[..., 0], autoopt.AUTOTONE_Q))
    if not rows:
        sys.exit("Keine Lightroom-Paare (NAME.jpg + NAME-Enhanced-NR.jpg mit Auto) gefunden.")
    m = lambda i, k: np.mean([r[i][k] for r in rows])  # noqa: E731
    print(f"\n{len(rows)} Paare: ΔE {m(1, 'dE'):.2f} (unbearbeitet {m(0, 'dE'):.2f}), "
          f"|EV| {np.mean([abs(r[1]['ev']) for r in rows]):.2f}, Tiefen {m(1, 'L02'):+.1f}, Lichter {m(1, 'L98'):+.1f}")
    if args.refit:
        X, Y = np.array(X), np.array(Y)
        W = []
        for j in range(len(autoopt.AUTOTONE_Q)):
            A = np.c_[X[:, j], X[:, 4], X[:, 1], np.ones(len(X))]
            R = 300 * np.diag([1, 1, 1, 0]) + 1e-6 * np.eye(4)
            W.append(np.linalg.lstsq(A.T @ A + R, A.T @ Y[:, j], rcond=None)[0])
        print("AUTOTONE_W = (")
        for w in W:
            print("    (" + ", ".join(f"{v:.4f}" for v in w) + "),")
        print(")")


if __name__ == "__main__":
    main()
