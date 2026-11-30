"""Group similar photos (bursts, series) and find the sharpest of each group."""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .metadata import read_info
from .raw_io import load_thumbnail

log = logging.getLogger(__name__)


@dataclass
class PhotoAnalysis:
    path: Path
    date: datetime | None
    dhash: int
    sharpness: float
    exposure_key: float = 0.0   # for HDR brackets (exposure value)


@dataclass
class SeriesInfo:
    group: int          # 1-based group number
    index: int          # position inside the group (1-based)
    size: int
    best: bool          # sharpest photo of the group
    sharpness: float    # relative to the sharpest of the group (0..1)


def dhash(img: np.ndarray, size: int = 8) -> int:
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int(sum(1 << i for i, b in enumerate(bits) if b))


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def sharpness(img: np.ndarray) -> float:
    """Variance of the Laplacian on the most detailed part of the image
    (the subject is usually sharp, the background may be blurred)."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    h, w = lap.shape
    tiles = [lap[y:y + h // 4, x:x + w // 4].var() for y in range(0, h - h // 4 + 1, h // 4)
             for x in range(0, w - w // 4 + 1, w // 4)]
    tiles.sort(reverse=True)
    return float(np.mean(tiles[:3])) if tiles else 0.0


def analyze(path: Path) -> PhotoAnalysis | None:
    info = read_info(path)
    thumb = load_thumbnail(path, 1024, info.orientation)
    if thumb is None:
        return None
    exp = 0.0
    if info.exposure and info.fnumber:
        exp = float(np.log2(info.fnumber ** 2 / info.exposure) - np.log2(max(info.iso, 1) / 100))
    return PhotoAnalysis(path, info.date, dhash(thumb), sharpness(thumb), exp)


def group(analyses: list[PhotoAnalysis], max_gap: float = 3.0, max_hash: int = 14) -> list[list[PhotoAnalysis]]:
    """Consecutive photos (by time) that were taken within ``max_gap``
    seconds of each other and look alike form a series."""
    items = sorted(analyses, key=lambda a: (a.date or datetime.min, a.path.name))
    groups: list[list[PhotoAnalysis]] = []
    for a in items:
        if groups:
            prev = groups[-1][-1]
            close = (a.date and prev.date and abs((a.date - prev.date).total_seconds()) <= max_gap)
            similar = hamming(a.dhash, prev.dhash) <= max_hash
            if close and similar or (not a.date and similar and hamming(a.dhash, prev.dhash) <= 6):
                groups[-1].append(a)
                continue
        groups.append([a])
    return groups


def find_series(paths: list[Path], progress: Callable[[str, float], None] | None = None,
                cancel: threading.Event | None = None) -> dict[Path, SeriesInfo]:
    progress = progress or (lambda m, f: None)
    analyses = []
    for i, p in enumerate(paths):
        if cancel is not None and cancel.is_set():
            break
        progress(f"Serien: analysiere {p.name}", i / max(len(paths), 1))
        try:
            a = analyze(p)
        except Exception as e:
            log.warning("Analyse von %s fehlgeschlagen: %s", p, e)
            a = None
        if a is not None:
            analyses.append(a)
    result: dict[Path, SeriesInfo] = {}
    n = 0
    for g in group(analyses):
        if len(g) < 2:
            continue
        n += 1
        best = max(g, key=lambda a: a.sharpness)
        top = max(best.sharpness, 1e-6)
        for i, a in enumerate(g, 1):
            result[a.path] = SeriesInfo(n, i, len(g), a is best, a.sharpness / top)
    progress(f"{n} Serien gefunden", 1.0)
    return result
