from __future__ import annotations

import inspect
import threading
import weakref
from typing import Callable, Generic, Optional, TypeVar

T = TypeVar("T")


class _Subscriber(Generic[T]):
    """Holds a subscriber reference without keeping the target instance alive."""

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
                # Builtins, C-extensions, or custom callables without weakref support
                self._ref = None

    def get(self) -> Optional[Callable[[T], None]]:
        """Returns the callable if still alive, else None."""
        if self._ref is None:
            return self._func
        return self._ref()

    def matches(self, callback: Callable[[T], None]) -> bool:
        """Determines if this subscriber corresponds to the given callback."""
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


class Event(Generic[T]):
    """Multicast event channel supporting += and -= with automatic weakref cleanup."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._subscribers: list[_Subscriber[T]] = []

    def subscribe(self, callback: Callable[[T], None]) -> Event[T]:
        with self._lock:
            for sub in self._subscribers:
                if sub.matches(callback):
                    return self
            self._subscribers.append(_Subscriber(callback))
        return self

    def unsubscribe(self, callback: Callable[[T], None]) -> Event[T]:
        with self._lock:
            self._subscribers = [sub for sub in self._subscribers if not sub.matches(callback)]
        return self

    def __iadd__(self, callback: Callable[[T], None]) -> Event[T]:
        return self.subscribe(callback)

    def __isub__(self, callback: Callable[[T], None]) -> Event[T]:
        return self.unsubscribe(callback)

    def emit(self, event: T) -> None:
        """Invokes all live subscribers in registration order and prunes collected weakrefs."""
        with self._lock:
            active_callables: list[Callable[[T], None]] = []
            alive_subscribers: list[_Subscriber[T]] = []

            for sub in self._subscribers:
                target = sub.get()
                if target is not None:
                    alive_subscribers.append(sub)
                    active_callables.append(target)

            if len(alive_subscribers) != len(self._subscribers):
                self._subscribers = alive_subscribers

        errors: list[Exception] = []
        for callback in active_callables:
            try:
                callback(event)
            except Exception as err:
                errors.append(err)

        if errors:
            if len(errors) == 1:
                raise errors[0]
            raise ExceptionGroup("Multiple exceptions occurred during event dispatch", errors)

    def __call__(self, event: T) -> None:
        self.emit(event)

    def clear(self) -> None:
        """Removes all subscribed callbacks."""
        with self._lock:
            self._subscribers.clear()

    def __len__(self) -> int:
        with self._lock:
            return sum(1 for sub in self._subscribers if sub.get() is not None)
