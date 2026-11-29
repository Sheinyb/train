"""Import from memory cards (SD/CFexpress): detection, duplicate check, copy."""
from __future__ import annotations

import json
import logging
import os
import shutil
import string
import sys
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

from .appdirs import data_dir
from .metadata import read_info
from .raw_io import IMAGE_EXTENSIONS, RAW_EXTENSIONS
from .settings import atomic_write_text

log = logging.getLogger(__name__)


@dataclass
class CardFile:
    path: Path
    size: int
    mtime: float

    @property
    def key(self) -> str:
        return f"{self.path.name.lower()}|{self.size}|{int(self.mtime)}"


def card_roots() -> list[Path]:
    """Mounted drives that look like camera cards (contain a DCIM folder)."""
    roots: list[Path] = []
    if sys.platform == "win32":
        try:
            import ctypes

            mask = ctypes.windll.kernel32.GetLogicalDrives()
            for i, letter in enumerate(string.ascii_uppercase):
                if not mask & (1 << i) or letter in "AB":
                    continue
                root = f"{letter}:\\"
                # 2 = removable; fixed card readers sometimes report 3.
                if ctypes.windll.kernel32.GetDriveTypeW(root) in (2, 3) and letter != "C":
                    roots.append(Path(root))
        except Exception as e:  # pragma: no cover
            log.debug("Laufwerke nicht lesbar: %s", e)
    else:
        for base in (Path("/media"), Path("/run/media"), Path("/Volumes"), Path("/mnt")):
            try:
                for p in base.iterdir():
                    roots.append(p)
                    if p.is_dir() and not (p / "DCIM").exists():
                        roots.extend(c for c in p.iterdir() if c.is_dir())
            except OSError:
                pass
    found = []
    for r in roots:
        try:
            if (r / "DCIM").is_dir():
                found.append(r)
        except OSError:  # card reader without card
            pass
    return found


def scan_card(root: Path, include_jpeg: bool = False) -> list[CardFile]:
    exts = set(RAW_EXTENSIONS) | (IMAGE_EXTENSIONS if include_jpeg else set())
    out: list[CardFile] = []
    base = root / "DCIM" if (root / "DCIM").is_dir() else root
    for dirpath, _, files in os.walk(base):
        for f in files:
            if Path(f).suffix.lower() in exts and not f.startswith("."):
                p = Path(dirpath) / f
                try:
                    st = p.stat()
                except OSError:
                    continue
                out.append(CardFile(p, st.st_size, st.st_mtime))
    out.sort(key=lambda c: (c.mtime, c.path.name))
    return out


class ImportHistory:
    """Remembers imported files so a card can stay in the reader."""

    def __init__(self, path: Path | None = None):
        self.path = path or data_dir() / "import_history.json"
        self._keys: set[str] = set()
        try:
            if self.path.exists():
                self._keys = set(json.loads(self.path.read_text("utf-8")))
        except Exception as e:
            log.warning("Import-Historie defekt, wird neu angelegt: %s", e)

    def __contains__(self, f: CardFile) -> bool:
        return f.key in self._keys

    def add(self, files: list[CardFile]):
        self._keys.update(f.key for f in files)
        try:
            atomic_write_text(self.path, json.dumps(sorted(self._keys)))
        except OSError as e:
            log.warning("Import-Historie nicht gespeichert: %s", e)


def new_files(files: list[CardFile], history: ImportHistory) -> list[CardFile]:
    return [f for f in files if f not in history]


def target_folder(base: Path, f: CardFile, pattern: str = "%Y-%m-%d") -> Path:
    date = None
    if f.path.suffix.lower() in RAW_EXTENSIONS:
        date = read_info(f.path).date
    if date is None:
        date = datetime.fromtimestamp(f.mtime)
    return base / date.strftime(pattern) if pattern else base


def import_files(files: list[CardFile], base: Path, history: ImportHistory, pattern: str = "%Y-%m-%d",
                 progress: Callable[[int, int, str], None] | None = None,
                 cancel: threading.Event | None = None) -> tuple[list[Path], list[str]]:
    """Copy files (skipping identical ones already present). Returns
    (destination files, error messages)."""
    copied: list[Path] = []
    errors: list[str] = []
    done: list[CardFile] = []
    for i, f in enumerate(files):
        if cancel is not None and cancel.is_set():
            break
        if progress:
            progress(i, len(files), f.path.name)
        try:
            folder = target_folder(base, f, pattern)
            folder.mkdir(parents=True, exist_ok=True)
            dest = folder / f.path.name
            if dest.exists() and dest.stat().st_size == f.size:
                copied.append(dest)  # already there
                done.append(f)
                continue
            n = 2
            while dest.exists():
                dest = folder / f"{f.path.stem}_{n}{f.path.suffix}"
                n += 1
            tmp = dest.with_name("." + dest.name + ".part")
            shutil.copy2(f.path, tmp)
            if tmp.stat().st_size != f.size:
                raise OSError("Kopie unvollständig")
            os.replace(tmp, dest)
            copied.append(dest)
            done.append(f)
        except OSError as e:
            errors.append(f"{f.path.name}: {e}")
            log.error("Import von %s fehlgeschlagen: %s", f.path, e)
    history.add(done)
    if progress:
        progress(len(files), len(files), "")
    return copied, errors


def default_import_base() -> Path:
    pics = Path.home() / "Pictures"
    if sys.platform == "win32":
        try:
            import ctypes.wintypes

            buf = ctypes.create_unicode_buffer(260)
            if ctypes.windll.shell32.SHGetFolderPathW(None, 39, None, 0, buf) == 0:  # CSIDL_MYPICTURES
                pics = Path(buf.value)
        except Exception:
            pass
    return pics / "RAW KI"
