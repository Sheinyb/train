# PyInstaller spec
#   Windows: dist/RawKI/RawKI.exe (+ RawKI-cli.exe)
#   macOS:   dist/RAW KI.app      (+ RawKI-cli inside Contents/MacOS)
#   pyinstaller raw_ki.spec --noconfirm
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_dynamic_libs

sys.path.insert(0, SPECPATH)
from raw_ki import __version__  # noqa: E402

root = Path(SPECPATH)
models = [(str(p), "models") for p in (root / "models").glob("*.onnx")]
if len(models) < 4:
    raise SystemExit("KI-Modelle fehlen – zuerst  python tools/export_models.py  ausführen.")
assets = [(str(root / "assets" / "icon.png"), "assets")]
lensdb = [(str(p), "raw_ki/data/lensfun") for p in (root / "raw_ki" / "data" / "lensfun").glob("*")]

binaries = []
for pkg in ("onnxruntime", "rawpy", "pillow_heif", "pillow_jxl"):
    try:
        binaries += collect_dynamic_libs(pkg)
    except Exception:
        pass

a = Analysis(
    [str(root / "run_raw_ki.py")],
    pathex=[str(root)],
    binaries=binaries,
    datas=models + assets + lensdb,
    hiddenimports=["rawpy._rawpy", "PySide6.QtNetwork", "tifffile", "pillow_heif", "pillow_jxl"],
    excludes=["torch", "torchvision", "einops", "onnx", "tkinter", "matplotlib", "scipy", "pandas",
              "PySide6.QtWebEngineCore", "PySide6.QtQml", "PySide6.QtQuick", "PySide6.Qt3DCore"],
    noarchive=False,
)
pyz = PYZ(a.pure)

icon = str(root / "assets" / ("icon.icns" if sys.platform == "darwin" else "icon.ico"))
gui = EXE(pyz, a.scripts, [], exclude_binaries=True, name="RawKI", console=False, icon=icon)
cli = EXE(pyz, a.scripts, [], exclude_binaries=True, name="RawKI-cli", console=True)
coll = COLLECT(gui, cli, a.binaries, a.datas, name="RawKI")

if sys.platform == "darwin":
    doc_types = [{
        "CFBundleTypeName": "Kamera-RAW / Foto",
        "CFBundleTypeRole": "Editor",
        "LSHandlerRank": "Alternate",
        "LSItemContentTypes": ["com.sony.arw-raw-image", "com.sony.raw-image", "com.canon.cr3-raw-image",
                               "com.canon.cr2-raw-image", "com.adobe.raw-image",
                               "public.camera-raw-image", "public.jpeg", "public.tiff", "public.png",
                               "public.heic", "public.avif", "org.webmproject.webp", "public.jpeg-xl"],
    }, {
        "CFBundleTypeName": "Ordner",
        "CFBundleTypeRole": "Viewer",
        "LSHandlerRank": "Alternate",
        "LSItemContentTypes": ["public.folder"],
    }]
    app = BUNDLE(
        coll,
        name="RAW KI.app",
        icon=icon,
        bundle_identifier="app.rawki.desktop",
        version=__version__,
        info_plist={
            "CFBundleName": "RAW KI",
            "CFBundleDisplayName": "RAW KI",
            "CFBundleShortVersionString": __version__,
            "CFBundleVersion": __version__,
            "CFBundleDocumentTypes": doc_types,
            "LSApplicationCategoryType": "public.app-category.photography",
            "LSMinimumSystemVersion": "12.0",
            "NSHighResolutionCapable": True,
            "NSRequiresAquaSystemAppearance": False,   # follow light/dark mode
            "NSRemovableVolumesUsageDescription": "RAW KI importiert Fotos von Speicherkarten.",
        },
    )
