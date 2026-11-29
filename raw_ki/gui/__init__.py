"""GUI entry point: single instance, crash handler, theme."""
from __future__ import annotations

import getpass
import json
import logging
import os
import sys
import traceback
from pathlib import Path

log = logging.getLogger(__name__)


def _server_name() -> str:
    try:
        user = getpass.getuser()
    except Exception:
        user = "user"
    return f"RawKI-{user}"


def _send_to_running(paths: list[str]) -> bool:
    from PySide6.QtNetwork import QLocalSocket

    sock = QLocalSocket()
    sock.connectToServer(_server_name())
    if not sock.waitForConnected(400):
        return False
    sock.write(json.dumps(paths).encode("utf-8"))
    sock.flush()
    sock.waitForBytesWritten(1000)
    sock.disconnectFromServer()
    return True


def _start_server(window):
    from PySide6.QtNetwork import QLocalServer

    QLocalServer.removeServer(_server_name())  # stale server after a crash
    server = QLocalServer(window)
    if not server.listen(_server_name()):
        log.info("Einzelinstanz-Server nicht gestartet: %s", server.errorString())
        return None

    def on_conn():
        sock = server.nextPendingConnection()
        if sock is None:
            return

        def read():
            data = bytes(sock.readAll())
            buf = getattr(sock, "_buf", b"") + data
            sock._buf = buf
            try:
                paths = json.loads(buf.decode("utf-8"))
            except ValueError:
                return  # wait for more data
            window.externalPaths.emit([p for p in paths if isinstance(p, str)])
        sock.readyRead.connect(read)
    server.newConnection.connect(on_conn)
    return server


def main() -> int:
    from ..appdirs import log_file, resource_dir, setup_logging

    setup_logging()
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("RawKI.App")
        except Exception:
            pass
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication, QMessageBox

    from . import theme
    from .mainwindow import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("RAW KI")
    app.setOrganizationName("RawKI")
    paths = [str(Path(a).resolve()) for a in sys.argv[1:] if not a.startswith("-") and os.path.exists(a)]
    if _send_to_running(paths):
        return 0
    theme.apply(app)
    icon = resource_dir() / "assets" / "icon.png"
    if icon.exists():
        app.setWindowIcon(QIcon(str(icon)))

    def excepthook(etype, value, tb):
        text = "".join(traceback.format_exception(etype, value, tb))
        log.error("Unbehandelter Fehler:\n%s", text)
        try:
            QMessageBox.critical(None, "Unerwarteter Fehler",
                                 f"{value}\n\nDas Programm läuft weiter. Details im Protokoll:\n{log_file()}")
        except Exception:
            pass
    sys.excepthook = excepthook

    w = MainWindow()
    w._server = _start_server(w)
    w.show()
    if paths:
        w.externalPaths.emit(paths)
    log.info("RAW KI gestartet")
    return app.exec()
