import asyncio

from xvision.inference.service import LiveService


class SlowSocket:
    async def send_bytes(self, _payload):
        await asyncio.Future()


def test_slow_subscriber_is_removed_without_blocking_broadcast():
    async def run():
        service = LiveService()
        socket = SlowSocket()
        service._subscribers.add(socket)
        await asyncio.wait_for(service._broadcast_frame(b"frame", None), timeout=3)
        assert socket not in service._subscribers

    asyncio.run(run())


def test_stop_stream_is_idempotent():
    async def run():
        service = LiveService()
        await service.stop_stream()
        await service.stop_stream()
        assert not service.is_running()
        assert service.current_stage == "STOPPED"

    asyncio.run(run())
