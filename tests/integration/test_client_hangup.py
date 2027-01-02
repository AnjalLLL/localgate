"""A client that hangs up on a non-streamed reply must stop the backend call.

This needs a real server: the in-process test client never reports a disconnect, so it
could not show the bug. Behind a `BaseHTTPMiddleware`, `request.is_disconnected()` stayed
false, and the backend kept generating (and the request kept its slot) until it finished.
"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
import uvicorn

from localgate.backends.fake import FakeBackend
from tests.conftest import TEST_ADMIN_KEY

ROUTES = [
    (
        "/v1/chat/completions",
        {"model": "m", "messages": [{"role": "user", "content": "hi"}]},
        "chat",
    ),
    ("/v1/completions", {"model": "m", "prompt": "hi"}, "chat"),
    ("/v1/responses", {"model": "m", "input": "hi"}, "chat"),
    ("/v1/messages", {"model": "m", "messages": [{"role": "user", "content": "hi"}]}, "chat"),
    ("/v1/embeddings", {"model": "m", "input": ["one", "two"]}, "embed_many"),
]


@pytest.fixture
async def server(app):
    config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning", lifespan="on")
    uv = uvicorn.Server(config)
    task = asyncio.create_task(uv.serve())
    while not uv.started:
        assert not task.done(), "the server did not start"
        await asyncio.sleep(0.01)
    port = uv.servers[0].sockets[0].getsockname()[1]
    yield port
    uv.should_exit = True
    await task


@pytest.mark.parametrize(("path", "payload", "method"), ROUTES)
async def test_hanging_up_cancels_the_backend_call(server, app, monkeypatch, path, payload, method):
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def never_finishes(self, *args, **kwargs):
        started.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    monkeypatch.setattr(FakeBackend, method, never_finishes)

    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{server}") as http:
        created = await http.post(
            "/admin/keys", headers={"X-Admin-Key": TEST_ADMIN_KEY}, json={"name": "hangup"}
        )
        assert created.status_code == 201, created.text
        raw_key = created.json()["api_key"]

    body = json.dumps(payload).encode()
    reader, writer = await asyncio.open_connection("127.0.0.1", server)
    writer.write(
        (
            f"POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
            f"Authorization: Bearer {raw_key}\r\nContent-Length: {len(body)}\r\n\r\n"
        ).encode()
        + body
    )
    await writer.drain()

    await asyncio.wait_for(started.wait(), timeout=10)
    scheduler = app.state.pool.primary.scheduler
    assert scheduler.active == 1
    writer.close()  # the client gives up while the backend is still working
    await writer.wait_closed()
    del reader

    await asyncio.wait_for(cancelled.wait(), timeout=10)
    assert scheduler.active == 0
