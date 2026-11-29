"""Application folders and logging."""
from __future__ import annotations

import logging
import logging.handlers
import os
import sys
from pathlib import Path

APP_NAME = "RawKI"


def data_dir() -> Path:
    if os.environ.get("RAW_KI_DATA"):
        base = Path(os.environ["RAW_KI_DATA"])
    elif sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / APP_NAME
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support" / APP_NAME
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / APP_NAME
    try:
        base.mkdir(parents=True, exist_ok=True)
    except OSError:
        import tempfile

        base = Path(tempfile.gettempdir()) / APP_NAME
        base.mkdir(parents=True, exist_ok=True)
    return base


def log_file() -> Path:
    return data_dir() / "rawki.log"


def resource_dir() -> Path:
    """Folder with bundled data (models, assets, lens database)."""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return Path(__file__).resolve().parent.parent


def setup_logging(verbose: bool = False):
    root = logging.getLogger()
    if any(getattr(h, "_rawki", False) for h in root.handlers):
        return
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(threadName)s %(name)s: %(message)s")
    try:
        fh = logging.handlers.RotatingFileHandler(log_file(), maxBytes=2_000_000, backupCount=2, encoding="utf-8")
        fh.setFormatter(fmt)
        fh._rawki = True
        root.addHandler(fh)
    except OSError:
        pass
    if sys.stderr is not None:  # windowed exe has no console
        sh = logging.StreamHandler()
        sh.setLevel(logging.WARNING)
        sh.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
        sh._rawki = True
        root.addHandler(sh)
