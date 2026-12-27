"""Time to the first text chunk on both streaming routes."""

import time
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from httpx import AsyncClient

from localgate.api import chat, completions
from localgate.core.metrics import REGISTRY
from localgate.core.scheduler import Lease

CHAT = {"messages": [{"role": "user", "content": "hello"}]}
METRIC = "localgate_time_to_first_token_seconds"


def _sample(suffix: str) -> float:
    # The registry is shared by apps in the same process. Compare deltas.
    return REGISTRY.get_sample_value(f"{METRIC}_{suffix}", {"model": "fake-model"}) or 0


@pytest.mark.parametrize(
    ("path", "prompt"),
    [("/v1/chat/completions", CHAT), ("/v1/completions", {"prompt": "hello"})],
)
async def test_first_text_includes_queue_time_once(
    app: FastAPI,
    client: AsyncClient,
    auth_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    prompt: dict[str, Any],
) -> None:
    app.state.settings.model_aliases = {"alias": "fake-model"}
    app.state.settings.memory_enabled = False
    app.state.settings.cache_enabled = True
    now = 10.0
    clock = SimpleNamespace(perf_counter=lambda: now, time=time.time)
    monkeypatch.setattr(chat, "time", clock)
    monkeypatch.setattr(completions, "time", clock)
    acquire = app.state.scheduler.acquire

    async def wait_for_slot(key_id: str, per_key_limit: int | None = None) -> Lease:
        nonlocal now
        now += 2.0
        return await acquire(key_id, per_key_limit)

    async def stream(_request: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        nonlocal now
        yield {"choices": [{"delta": {"role": "assistant"}}]}
        yield {"choices": [{"delta": {"content": ""}}]}
        now += 0.5
        yield {"choices": [{"delta": {"content": "first"}}]}
        now += 3.0
        yield {"choices": [{"delta": {"content": " second"}}]}

    monkeypatch.setattr(app.state.scheduler, "acquire", wait_for_slot)
    monkeypatch.setattr(app.state.backend, "chat_stream", stream)
    body = {"model": "alias", "stream": True, **prompt}
    count, total = _sample("count"), _sample("sum")
    response = await client.post(path, headers=auth_headers, json=body)
    assert response.status_code == 200
    assert _sample("count") - count == 1
    assert _sample("sum") - total == pytest.approx(2.5)

    if path == "/v1/chat/completions":
        replay = await client.post(path, headers=auth_headers, json=body)
        assert "first second" in replay.text
        assert _sample("count") - count == 1


async def test_stream_without_text_has_no_first_token(
    app: FastAPI, client: AsyncClient, auth_headers: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def stream(_request: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        yield {"choices": [{"delta": {"role": "assistant"}}]}
        yield {"choices": [{"delta": {}, "finish_reason": "stop"}]}

    monkeypatch.setattr(app.state.backend, "chat_stream", stream)
    count = _sample("count")
    response = await client.post(
        "/v1/chat/completions",
        headers=auth_headers,
        json={"model": "fake-model", "stream": True, **CHAT},
    )
    assert response.status_code == 200
    assert _sample("count") == count
