"""HDR merge (exposure fusion) and panorama stitching."""
from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .color import srgb_to_linear
from .denoise import Cancelled
from .lens import find_correction
from .metadata import read_info
from .pipeline import Processor, make_geometry, resize_max, tone_stage, unique_path
from .raw_io import load_image
from .settings import Settings

log = logging.getLogger(__name__)
Progress = Callable[[str, float], None]


class MergeError(Exception):
    pass


def _develop(proc: Processor, path: Path, s: Settings, max_size: int, denoise: bool,
             cancel: threading.Event | None) -> np.ndarray:
    """Develop without auto brightness (keeps the bracketing), lens-corrected,
    without crop/rotation/look."""
    img = load_image(path, auto_bright=False)
    img = resize_max(img, max_size)
    if denoise:
        img = proc.denoise(img, cancel=cancel)
    lens = find_correction(read_info(path)) if s.lens_enabled else None
    base = Settings(lens_enabled=s.lens_enabled, lens_distortion=s.lens_distortion,
                    lens_vignetting=s.lens_vignetting, lens_ca=s.lens_ca, wb_temp=s.wb_temp, wb_tint=s.wb_tint)
    img = tone_stage(img, base, lens, (img.shape[1], img.shape[0]))
    geo = make_geometry(img.shape[1], img.shape[0], base, lens)
    return geo.apply(img)


def _develop_all(proc, items, max_size, denoise, progress, cancel, label):
    imgs = []
    for i, (path, s) in enumerate(items):
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        progress(f"{label}: entwickle {Path(path).name} ({i + 1}/{len(items)})", i / (len(items) + 2))
        imgs.append(_develop(proc, Path(path), s, max_size, denoise, cancel))
    shapes = {im.shape for im in imgs}
    if len(shapes) > 1:
        h = min(s[0] for s in shapes)
        w = min(s[1] for s in shapes)
        imgs = [cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA) for im in imgs]
    return imgs


def hdr_merge(proc: Processor, items: list[tuple[Path, Settings]], out_dir: Path | None = None,
              max_size: int = 0, denoise: bool = False, progress: Progress | None = None,
              cancel: threading.Event | None = None) -> Path:
    """Merge a bracketed series (e.g. -2/0/+2 EV) by exposure fusion
    (Mertens). Result: 16-bit TIFF next to the first photo."""
    progress = progress or (lambda m, f: None)
    if len(items) < 2:
        raise MergeError("Für HDR mindestens 2 Belichtungen auswählen.")
    imgs = _develop_all(proc, items, max_size, denoise, progress, cancel, "HDR")
    # normalise the brightness of the middle exposure (camera auto-bright is off)
    means = [float(srgb_to_linear(resize_max(i, 400)).mean()) for i in imgs]
    order = np.argsort(means)
    progress("HDR: Bilder ausrichten …", (len(items)) / (len(items) + 2))
    # Hand-held shifts: phase correlation on exposure-independent edges
    # (Laplacian of log luminance), sub-pixel accurate.
    ref = _align_features(imgs[order[len(order) // 2]])
    aligned = []
    for im in imgs:
        (sx, sy), resp = cv2.phaseCorrelate(ref, _align_features(im))
        aligned.append(_shift(im, (-sx, -sy)) if resp > 0.05 and max(abs(sx), abs(sy)) < 0.1 * im.shape[1]
                       else im)
    imgs = aligned
    if cancel is not None and cancel.is_set():
        raise Cancelled()
    progress("HDR: Belichtungen verschmelzen …", (len(items) + 1) / (len(items) + 2))
    fused = cv2.createMergeMertens().process([np.ascontiguousarray(i[..., ::-1]) for i in imgs])[..., ::-1]
    fused = np.clip(fused, 0, None)
    # use the full tonal range (Mertens output is already well exposed)
    out = np.clip(fused / max(float(np.percentile(fused, 99.8)), 1e-3), 0, 1).astype(np.float32)
    first = Path(items[0][0])
    dest = unique_path((out_dir or first.parent) / f"{first.stem}_HDR.tif")
    from .export_formats import write

    write("TIFF16", out, dest)
    progress("HDR fertig", 1.0)
    return dest


def _align_features(img: np.ndarray) -> np.ndarray:
    small = resize_max(img, 2000)
    g = cv2.cvtColor(small.astype(np.float32), cv2.COLOR_RGB2GRAY)
    e = cv2.Laplacian(cv2.GaussianBlur(np.log(g + 1e-3), (0, 0), 1.5), cv2.CV_32F)
    e *= cv2.createHanningWindow((e.shape[1], e.shape[0]), cv2.CV_32F)
    if small.shape[:2] != img.shape[:2]:  # shifts are measured on the reduced image
        e = cv2.resize(e, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    return e


def _shift(img, shift):
    dx, dy = float(shift[0]), float(shift[1])
    if abs(dx) < 0.05 and abs(dy) < 0.05:
        return img
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, m, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)


def panorama(proc: Processor, items: list[tuple[Path, Settings]], out_dir: Path | None = None,
             max_size: int = 3000, denoise: bool = False, progress: Progress | None = None,
             cancel: threading.Event | None = None, notes: list | None = None) -> Path:
    """Stitch overlapping photos into a panorama (OpenCV stitcher)."""
    progress = progress or (lambda m, f: None)
    if len(items) < 2:
        raise MergeError("Für ein Panorama mindestens 2 überlappende Fotos auswählen.")
    imgs = _develop_all(proc, items, max_size, denoise, progress, cancel, "Panorama")
    # same brightness scale for all frames
    ref = float(np.median([np.percentile(i, 99.5) for i in imgs]))
    scale = np.float32(0.95 / max(ref, 1e-3))
    u8 = [np.ascontiguousarray((np.clip(i * scale, 0, 1) * 255).astype(np.uint8)[..., ::-1]) for i in imgs]
    del imgs
    if cancel is not None and cancel.is_set():
        raise Cancelled()
    progress("Panorama: Bilder zusammensetzen (kann dauern) …", len(items) / (len(items) + 2))
    # The stitcher is randomised (RANSAC): several seeded attempts, strict
    # matching first. Best = most photos used, then the largest clean area.
    best = None
    status = cv2.Stitcher_ERR_NEED_MORE_IMGS
    for i, (thresh, seed) in enumerate(((1.0, 0), (0.8, 0), (0.6, 0), (0.6, 1), (0.6, 2), (0.5, 3))):
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        progress(f"Panorama: Versuch {i + 1} …", (len(items) + i / 6) / (len(items) + 2))
        cv2.setRNGSeed(seed)
        stitcher = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
        stitcher.setPanoConfidenceThresh(thresh)
        st, pano = stitcher.stitch(u8)
        if st != cv2.Stitcher_OK:
            status = st
            continue
        used = len(stitcher.component())
        cropped = crop_black_borders(pano)
        score = (used, cropped.shape[0] * cropped.shape[1])
        if best is None or score > best[1]:
            best = (cropped, score)
        if used == len(u8) and i >= 2:
            break  # good enough: all photos used after a few attempts
    if best is None:
        reasons = {cv2.Stitcher_ERR_NEED_MORE_IMGS: "zu wenig Überlappung zwischen den Fotos",
                   cv2.Stitcher_ERR_HOMOGRAPHY_EST_FAIL: "die Fotos passen nicht zusammen",
                   cv2.Stitcher_ERR_CAMERA_PARAMS_ADJUST_FAIL: "Kameraparameter nicht bestimmbar"}
        raise MergeError("Panorama fehlgeschlagen: " + reasons.get(status, f"Fehler {status}") +
                         ". Tipp: 30–50 % Überlappung, gleiche Brennweite.")
    pano, (used, _) = best
    if used < len(u8) and notes is not None:
        notes.append(f"nur {used} von {len(u8)} Fotos passten zusammen")
    out = pano[..., ::-1].astype(np.float32) / 255.0
    first = Path(items[0][0])
    dest = unique_path((out_dir or first.parent) / f"{first.stem}_Panorama.tif")
    from .export_formats import write

    write("TIFF16", out, dest)
    progress("Panorama fertig", 1.0)
    return dest


def crop_black_borders(img: np.ndarray) -> np.ndarray:
    """Largest axis-aligned rectangle that contains no black stitching border
    (maximal rectangle in the valid-pixel mask, histogram method)."""
    # Only black areas connected to the image border are stitching borders
    # (dark shadows inside the photo must not count).
    black = (img.max(axis=2) <= 3).astype(np.uint8)
    n, labels = cv2.connectedComponents(black, connectivity=4)
    edge = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    border = np.isin(labels, edge[edge > 0])
    valid = (~border).astype(np.uint8)
    valid = cv2.erode(valid, np.ones((3, 3), np.uint8))
    h, w = valid.shape
    f = max(1, int(np.ceil(max(h, w) / 600)))          # work on a reduced mask
    small = cv2.resize(valid, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA) if f > 1 else valid
    small = small > 0
    sh, sw = small.shape
    heights = np.zeros(sw, np.int32)
    best = (0, 0, 0, 0, 0)  # area, x0, y0, x1, y1 (inclusive)
    for y in range(sh):
        heights = np.where(small[y], heights + 1, 0)
        stack: list[int] = []
        for x in range(sw + 1):
            cur = heights[x] if x < sw else 0
            while stack and heights[stack[-1]] >= cur:
                top = stack.pop()
                height = heights[top]
                left = stack[-1] + 1 if stack else 0
                area = height * (x - left)
                if area > best[0]:
                    best = (area, left, y - height + 1, x - 1, y)
            stack.append(x)
    if best[0] == 0:
        return img
    _, x0, y0, x1, y1 = best
    # back to full resolution, one reduced pixel inwards for safety
    X0, Y0 = min(w - 1, (x0 + 1) * f), min(h - 1, (y0 + 1) * f)
    X1, Y1 = max(X0 + 1, x1 * f), max(Y0 + 1, y1 * f)
    return img[Y0:Y1, X0:X1]
