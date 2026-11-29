"""Background jobs (export, import) with progress in the status bar."""
from __future__ import annotations

import logging
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor

from PySide6.QtCore import QObject, Signal

log = logging.getLogger(__name__)


class JobRunner(QObject):
    """Runs jobs one after another in a worker thread.

    A job is ``fn(progress, cancel)``; ``progress(text, fraction)`` may be
    called from the worker. ``fn`` returns a short result text.
    """
    progress = Signal(str, float)
    started = Signal(str)
    finished = Signal(str, bool, str)      # title, ok, message
    idle = Signal()

    def __init__(self):
        super().__init__()
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="jobs")
        self._pending = 0
        self._cancel = threading.Event()
        self._lock = threading.Lock()

    @property
    def busy(self) -> bool:
        return self._pending > 0

    def submit(self, title: str, fn):
        with self._lock:
            self._pending += 1
        self._pool.submit(self._run, title, fn)

    def cancel_all(self):
        self._cancel.set()

    def _run(self, title, fn):
        if self._pending == 1:
            self._cancel = threading.Event()
        cancel = self._cancel
        self.started.emit(title)
        try:
            msg = fn(lambda t, f: self.progress.emit(t, float(f)), cancel)
            self.finished.emit(title, not cancel.is_set(), msg or "")
        except Exception as e:
            log.error("Job %s fehlgeschlagen:\n%s", title, traceback.format_exc())
            self.finished.emit(title, False, str(e))
        finally:
            with self._lock:
                self._pending -= 1
                left = self._pending
            if left == 0:
                self.idle.emit()

    def shutdown(self):
        self._cancel.set()
        self._pool.shutdown(wait=False, cancel_futures=True)
