from __future__ import annotations

import inspect
import threading
import weakref
from typing import Callable, Generic, Optional, TypeVar

T = TypeVar("T")


class OperationCancelledException(Exception, Generic[T]):
    """Raised when an operation is cancelled via a CancellationToken."""

    def __init__(self, payload: Optional[T] = None, message: str = "The operation was canceled.") -> None:
        super().__init__(message)
        self.payload = payload


class _CancelSubscriber(Generic[T]):
    """Stores a cancellation callback with weak reference to bound methods."""

    def __init__(self, callback: Callable[[T], None]) -> None:
        if inspect.ismethod(callback):
            self._is_method = True
            self._ref = weakref.WeakMethod(callback)
            self._func = callback.__func__
            self._self_ref = weakref.ref(callback.__self__)
        else:
            self._is_method = False
            self._func = callback
            self._self_ref = None
            try:
                self._ref = weakref.ref(callback)
            except TypeError:
                self._ref = None

    def get(self) -> Optional[Callable[[T], None]]:
        if self._ref is None:
            return self._func
        return self._ref()

    def matches(self, callback: Callable[[T], None]) -> bool:
        if inspect.ismethod(callback):
            if not self._is_method or self._self_ref is None:
                return False
            self_obj = self._self_ref()
            return self_obj is callback.__self__ and self._func == callback.__func__
        else:
            if self._is_method:
                return False
            target = self.get()
            return target is callback or self._func == callback


class CancellationToken(Generic[T]):
    """Read-only cancellation token that inspects status and registers on_cancel callbacks."""

    def __init__(self, source: Optional[CancellationTokenSource[T]] = None) -> None:
        self._source = source

    @property
    def is_cancellation_requested(self) -> bool:
        return self._source.is_cancellation_requested if self._source else False

    @property
    def payload(self) -> Optional[T]:
        """Returns the cancellation payload passed to cancel(), or None if not cancelled."""
        return self._source.payload if self._source else None

    def throw_if_cancellation_requested(self) -> None:
        """Raises OperationCancelledException if cancellation has been requested."""
        if self.is_cancellation_requested:
            raise OperationCancelledException(self.payload)

    def on_cancel(self, callback: Callable[[T], None]) -> Callable[[], None]:
        """Registers a callback executed with the typed payload when cancellation is requested.

        Returns an unregister callable. If already cancelled, invokes callback immediately.
        """
        if self._source is None:
            return lambda: None
        return self._source._register(callback)

    @classmethod
    def none(cls) -> CancellationToken[T]:
        """Returns a non-cancellable token instance."""
        return cls(None)


class CancellationTokenSource(Generic[T]):
    """Controller that signals cancellation and delivers a typed payload to linked tokens."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._is_cancelled = False
        self._payload: Optional[T] = None
        self._callbacks: list[_CancelSubscriber[T]] = []

    @property
    def token(self) -> CancellationToken[T]:
        return CancellationToken(self)

    @property
    def is_cancellation_requested(self) -> bool:
        with self._lock:
            return self._is_cancelled

    @property
    def payload(self) -> Optional[T]:
        with self._lock:
            return self._payload

    def cancel(self, payload: T) -> None:
        """Triggers cancellation with the given payload and executes all registered callbacks."""
        callbacks_to_fire: list[Callable[[T], None]] = []

        with self._lock:
            if self._is_cancelled:
                return
            self._is_cancelled = True
            self._payload = payload

            for sub in self._callbacks:
                fn = sub.get()
                if fn is not None:
                    callbacks_to_fire.append(fn)
            self._callbacks.clear()

        errors: list[Exception] = []
        for callback in callbacks_to_fire:
            try:
                callback(payload)
            except Exception as err:
                errors.append(err)

        if errors:
            if len(errors) == 1:
                raise errors[0]
            raise ExceptionGroup("Multiple exceptions occurred during cancellation callbacks", errors)

    def _register(self, callback: Callable[[T], None]) -> Callable[[], None]:
        with self._lock:
            if self._is_cancelled:
                assert self._payload is not None
                callback(self._payload)
                return lambda: None

            subscriber = _CancelSubscriber(callback)
            self._callbacks.append(subscriber)

        def unregister() -> None:
            with self._lock:
                self._callbacks = [s for s in self._callbacks if not s.matches(callback)]

        return unregister
