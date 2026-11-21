"""Machine-level mutexes: the single-dashboard-instance rule.

The OS releases the mutex when the owning process dies — no pidfiles, no sweeps.
"""
from __future__ import annotations

import ctypes

SERVER_MUTEX_NAME = "xvision.server.instance"

_WAIT_OBJECT_0 = 0x00000000
_WAIT_ABANDONED = 0x00000080  # previous owner died; safe to take over


class MutexBusyError(Exception):
    """Raised by the context manager when the mutex is already owned elsewhere."""


class NamedMutex:
    """One machine-global Windows named mutex, non-blocking acquire, thread-owned.

    Same-thread re-acquisition succeeds (Windows mutexes are recursive per
    thread), so distinct ownership checks must come from other threads/processes.
    """

    def __init__(self, name: str = SERVER_MUTEX_NAME) -> None:
        self._name = name
        self._handle: int | None = None

    @property
    def name(self) -> str:
        return self._name

    def acquire(self) -> bool:
        """Non-blocking acquire. True when this thread now owns the mutex."""
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.CreateMutexW(None, False, self._name)
        if not handle:
            raise OSError(
                f"CreateMutexW failed for '{self._name}' (error {kernel32.GetLastError()})"
            )
        result = kernel32.WaitForSingleObject(handle, 0)
        if result in (_WAIT_OBJECT_0, _WAIT_ABANDONED):
            self._handle = handle
            return True
        kernel32.CloseHandle(handle)
        return False

    def release(self) -> None:
        if self._handle is None:
            return
        kernel32 = ctypes.windll.kernel32
        kernel32.ReleaseMutex(self._handle)
        kernel32.CloseHandle(self._handle)
        self._handle = None

    def __enter__(self) -> "NamedMutex":
        if not self.acquire():
            raise MutexBusyError(f"Mutex '{self._name}' is busy")
        return self

    def __exit__(self, *exc) -> None:
        self.release()
