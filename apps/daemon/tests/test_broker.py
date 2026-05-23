"""Event broker — publish/subscribe semantics."""

from __future__ import annotations

import asyncio

import pytest

from astra.api.events import Broker


async def test_publish_with_no_subscribers_is_noop() -> None:
    broker = Broker()
    await broker.publish({"type": "lonely"})  # no error


async def test_single_subscriber_receives_event() -> None:
    broker = Broker()
    async with broker.subscribe() as q:
        await broker.publish({"type": "hi", "n": 1})
        event = await asyncio.wait_for(q.get(), timeout=1.0)
        assert event == {"type": "hi", "n": 1}


async def test_fan_out_to_multiple_subscribers() -> None:
    broker = Broker()
    async with broker.subscribe() as q1, broker.subscribe() as q2:
        await broker.publish({"type": "broadcast"})
        e1 = await asyncio.wait_for(q1.get(), timeout=1.0)
        e2 = await asyncio.wait_for(q2.get(), timeout=1.0)
        assert e1 == e2 == {"type": "broadcast"}


async def test_subscriber_count_tracks_context() -> None:
    broker = Broker()
    assert broker.subscriber_count == 0
    async with broker.subscribe():
        assert broker.subscriber_count == 1
        async with broker.subscribe():
            assert broker.subscriber_count == 2
        assert broker.subscriber_count == 1
    assert broker.subscriber_count == 0


async def test_slow_subscriber_dropped_when_queue_full() -> None:
    broker = Broker(queue_max=2)
    async with broker.subscribe() as q:
        await broker.publish({"i": 1})
        await broker.publish({"i": 2})
        # third publish overflows; slow subscriber is dropped
        await broker.publish({"i": 3})
        assert broker.subscriber_count == 0
        # the two events already enqueued are still drainable
        assert (await q.get())["i"] == 1
        assert (await q.get())["i"] == 2
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(q.get(), timeout=0.1)
