import gc

from xvision.core.events import Event
from xvision.core.cancellation import (
    CancellationTokenSource,
)


def test_event_multicast_subscription():
    event = Event[int]()
    calls_a = []
    calls_b = []

    def handler_a(val: int):
        calls_a.append(val)

    def handler_b(val: int):
        calls_b.append(val)

    event += handler_a
    event += handler_b
    assert len(event) == 2

    event(42)
    assert calls_a == [42]
    assert calls_b == [42]

    event -= handler_a
    assert len(event) == 1

    event(99)
    assert calls_a == [42]
    assert calls_b == [42, 99]


def test_event_dedup():
    event = Event[int]()
    calls = []

    handler = calls.append
    event += handler
    event += handler
    assert len(event) == 1

    event(1)
    assert calls == [1]


def test_event_weakref_no_memory_leak():
    event = Event[str]()

    class Subscriber:
        def __init__(self):
            self.received = []

        def on_event(self, val: str):
            self.received.append(val)

    sub = Subscriber()
    event += sub.on_event
    assert len(event) == 1

    event("first")
    assert sub.received == ["first"]

    # Delete subscriber instance and force garbage collection
    del sub
    gc.collect()

    # Event invocation automatically cleans up dead weakref
    event("second")
    assert len(event) == 0


def test_event_exception_aggregation():
    event = Event[int]()

    def bad(_):
        raise ValueError("boom-a")

    def worse(_):
        raise KeyError("boom-b")

    event += bad
    event += worse

    import pytest

    with pytest.raises(ExceptionGroup) as info:
        event(1)
    assert len(info.value.exceptions) == 2


def test_cancellation_token_source_typed_payload():
    cts = CancellationTokenSource[dict]()
    token = cts.token
    assert not token.is_cancellation_requested
    assert token.payload is None

    cancelled_payloads = []
    token.on_cancel(lambda p: cancelled_payloads.append(p))

    payload = {"reason": "user_stop", "code": 130}
    cts.cancel(payload)

    assert token.is_cancellation_requested
    assert token.payload == payload
    assert cancelled_payloads == [payload]


def test_cancellation_idempotent_and_already_cancelled_register():
    cts = CancellationTokenSource[str]()
    token = cts.token
    cts.cancel("first")
    cts.cancel("second")  # idempotent: first payload wins

    assert token.payload == "first"

    late_payloads = []
    # Registering after cancellation invokes the callback immediately
    token.on_cancel(lambda p: late_payloads.append(p))
    assert late_payloads == ["first"]


def test_cancellation_none_token():
    from xvision.core.cancellation import CancellationToken

    token = CancellationToken.none()
    assert not token.is_cancellation_requested
    assert token.throw_if_cancellation_requested() is None
