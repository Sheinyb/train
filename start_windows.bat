@echo off
REM Startet RawKI direkt aus dem Quellcode (ohne .exe zu bauen)
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    echo Bitte zuerst build_windows.bat ausfuehren.
    pause
    exit /b 1
)
.venv\Scripts\python.exe run_raw_ki.py %*
