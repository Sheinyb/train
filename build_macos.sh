#!/bin/bash
# Baut "RAW KI.app" und ein DMG unter macOS (Apple Silicon oder Intel).
# Voraussetzung: Python 3.11/3.12 (python.org oder Homebrew).
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
[ -d .venv ] || $PY -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
if [ ! -f models/subject_isnet.onnx ] || [ ! -f models/denoise_scunet.onnx ]; then
  pip install torch -r requirements-build.txt
  python tools/export_models.py
fi
pip install -r requirements-macos.txt pyinstaller pytest
pyinstaller raw_ki.spec --noconfirm
VERSION=$(python -c "import raw_ki; print(raw_ki.__version__)")
rm -rf dist/dmg && mkdir -p dist/dmg
cp -R "dist/RAW KI.app" dist/dmg/
ln -s /Applications dist/dmg/Programme
hdiutil create -volname "RAW KI" -srcfolder dist/dmg -ov -format UDZO "dist/RAW-KI-$VERSION.dmg"
echo "Fertig: dist/RAW KI.app und dist/RAW-KI-$VERSION.dmg"
