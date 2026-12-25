"""A client that leaves while a chunk is being sent must still stop the backend."""

import asyncio

import pytest

from localgate.core.streaming import ClosingStreamingResponse


async def _run(response, receive, send):
    scope = {"type": "http", "asgi": {"version": "3.0"}}
    await asyncio.wait_for(response(scope, receive, send), timeout=5)


async def test_leaving_while_a_chunk_is_sent_closes_the_stream():
    sending = asyncio.Event()
    closed = False

    async def chunks():
        nonlocal closed
        try:
            while True:
                yield "data: x\n\n"
        finally:
            await asyncio.sleep(0)  # closing a real backend connection awaits too
            closed = True

    async def receive():
        await sending.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.body":
            sending.set()
            await asyncio.sleep(60)  # cancelled here, not inside the generator

    # Keeping `response` alive means garbage collection can't close the stream for us.
    response = ClosingStreamingResponse(chunks())
    await _run(response, receive, send)
    assert closed


async def test_a_failed_send_closes_the_stream():
    closed = False

    async def chunks():
        nonlocal closed
        try:
            yield "data: x\n\n"
            yield "data: y\n\n"
        finally:
            closed = True

    async def receive():
        await asyncio.sleep(60)

    async def send(message):
        if message["type"] == "http.response.body":
            raise RuntimeError("connection lost")

    response = ClosingStreamingResponse(chunks())
    with pytest.raises(RuntimeError, match="connection lost"):
        await _run(response, receive, send)
    assert closed
