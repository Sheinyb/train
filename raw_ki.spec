# PyInstaller spec – builds  dist/RawKI/RawKI.exe (GUI) and RawKI-cli.exe (console)
#   pyinstaller raw_ki.spec --noconfirm
from pathlib import Path

from PyInstaller.utils.hooks import collect_dynamic_libs

root = Path(SPECPATH)
models = [(str(p), "models") for p in (root / "models").glob("*.onnx")]
assets = [(str(root / "assets" / "icon.png"), "assets")]
if len(models) < 2:
    raise SystemExit("KI-Modelle fehlen – zuerst  python tools/export_models.py  ausführen.")

binaries = collect_dynamic_libs("onnxruntime") + collect_dynamic_libs("rawpy")

a = Analysis(
    [str(root / "run_raw_ki.py")],
    pathex=[str(root)],
    binaries=binaries,
    datas=models + assets,
    hiddenimports=["rawpy._rawpy"],
    excludes=["torch", "torchvision", "einops", "onnx", "tkinter", "matplotlib", "scipy", "pandas",
              "PySide6.QtWebEngineCore", "PySide6.QtQml", "PySide6.QtQuick", "PySide6.Qt3DCore"],
    noarchive=False,
)
pyz = PYZ(a.pure)

gui = EXE(pyz, a.scripts, [], exclude_binaries=True, name="RawKI", console=False,
          icon=str(root / "assets" / "icon.ico") if (root / "assets" / "icon.ico").exists() else None)
cli = EXE(pyz, a.scripts, [], exclude_binaries=True, name="RawKI-cli", console=True)

coll = COLLECT(gui, cli, a.binaries, a.datas, name="RawKI")
