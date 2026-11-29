"""Windows Explorer context menu (per user, no admin rights needed)."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

from .raw_io import RAW_EXTENSIONS

log = logging.getLogger(__name__)
KEY = "RawKI"


def available() -> bool:
    return sys.platform == "win32" and getattr(sys, "frozen", False)


def exe_paths() -> tuple[Path, Path]:
    d = Path(sys.executable).parent
    return d / "RawKI.exe", d / "RawKI-cli.exe"


def _entries():
    gui, cli = exe_paths()
    open_cmd = f'"{gui}" "%1"'
    quick_cmd = f'"{cli}" --pause "%1"'
    for ext in sorted(RAW_EXTENSIONS):
        base = rf"Software\Classes\SystemFileAssociations\{ext}\shell"
        yield base + rf"\{KEY}", "In RAW KI öffnen", open_cmd, gui
        yield base + rf"\{KEY}Export", "Mit RAW KI als JPG exportieren", quick_cmd, gui
    yield r"Software\Classes\Directory\shell" + rf"\{KEY}", "Ordner in RAW KI öffnen", open_cmd, gui
    yield r"Software\Classes\Directory\shell" + rf"\{KEY}Export", "Alle RAWs mit RAW KI exportieren", quick_cmd, gui


def register() -> bool:
    if sys.platform != "win32":
        return False
    import winreg

    try:
        for key, label, cmd, icon in _entries():
            with winreg.CreateKey(winreg.HKEY_CURRENT_USER, key) as k:
                winreg.SetValueEx(k, "MUIVerb", 0, winreg.REG_SZ, label)
                winreg.SetValueEx(k, "Icon", 0, winreg.REG_SZ, str(icon))
                winreg.SetValueEx(k, "MultiSelectModel", 0, winreg.REG_SZ, "Player")
            with winreg.CreateKey(winreg.HKEY_CURRENT_USER, key + r"\command") as k:
                winreg.SetValueEx(k, "", 0, winreg.REG_SZ, cmd)
        _notify_shell()
        return True
    except OSError as e:
        log.error("Kontextmenü konnte nicht eingetragen werden: %s", e)
        return False


def unregister() -> bool:
    if sys.platform != "win32":
        return False
    import winreg

    ok = True
    for key, *_ in _entries():
        for sub in (key + r"\command", key):
            try:
                winreg.DeleteKey(winreg.HKEY_CURRENT_USER, sub)
            except FileNotFoundError:
                pass
            except OSError as e:
                ok = False
                log.error("Registry-Eintrag %s nicht entfernt: %s", sub, e)
    _notify_shell()
    return ok


def is_registered() -> bool:
    if sys.platform != "win32":
        return False
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Classes\SystemFileAssociations\.arw\shell" + rf"\{KEY}"):
            return True
    except OSError:
        return False


def _notify_shell():
    try:
        import ctypes

        ctypes.windll.shell32.SHChangeNotify(0x08000000, 0, None, None)  # SHCNE_ASSOCCHANGED
    except Exception:
        pass
