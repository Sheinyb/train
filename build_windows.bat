@echo off
REM Baut RawKI unter Windows: dist\RawKI\RawKI.exe
REM Voraussetzung: Python 3.11 oder 3.12 von python.org (mit "Add to PATH")
setlocal
cd /d "%~dp0"

if not exist .venv (
    py -3 -m venv .venv || python -m venv .venv || goto :error
)
call .venv\Scripts\activate.bat || goto :error
python -m pip install --upgrade pip || goto :error

echo === KI-Modelle herunterladen und nach ONNX konvertieren ===
if not exist models\denoise_scunet.onnx (
    pip install torch --index-url https://download.pytorch.org/whl/cpu || goto :error
    pip install -r requirements-build.txt || goto :error
    python tools\export_models.py || goto :error
)

echo === Abhaengigkeiten installieren ===
pip uninstall -y onnxruntime >nul 2>&1
pip install -r requirements-windows.txt pyinstaller pytest || goto :error

echo === Programm bauen ===
pyinstaller raw_ki.spec --noconfirm || goto :error

echo.
echo Fertig:  dist\RawKI\RawKI.exe
exit /b 0

:error
echo.
echo FEHLER beim Bauen (siehe Meldungen oben).
exit /b 1
