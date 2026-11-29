"""Start script (also the PyInstaller entry point).

    python run_raw_ki.py                 -> Programmfenster
    python run_raw_ki.py --cli ORDNER    -> Stapelverarbeitung in der Konsole
"""
import multiprocessing
import os
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()
    # RawKI-cli.exe always runs the console mode.
    if os.path.basename(sys.executable).lower().startswith("rawki-cli") and "--cli" not in sys.argv:
        sys.argv.insert(1, "--cli")
    from raw_ki.__main__ import main

    sys.exit(main())
