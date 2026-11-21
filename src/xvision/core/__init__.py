from .cancellation import (
    CancellationToken,
    CancellationTokenSource,
    OperationCancelledException,
)
from .events import Event
from .codec import AppEvent, EventCodec

__all__ = [
    "CancellationToken",
    "CancellationTokenSource",
    "OperationCancelledException",
    "Event",
    "AppEvent",
    "EventCodec",
]


def __getattr__(name: str):
    # device.py pulls torch at import time; keep it lazy so core stays importable
    # in lightweight contexts (tests, tooling).
    if name == "DeviceProvider":
        from .device import DeviceProvider

        return DeviceProvider
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
