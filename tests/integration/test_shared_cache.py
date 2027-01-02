"""The prompt cache shared across worker processes via Redis. The tests that take `redis_url`
run only when a Redis is reachable, see test_shared_limits.py."""

import asyncio
import uuid
from contextlib import asynccontextmanager

import pytest
from httpx import ASGITransport, AsyncClient

from localgate.app import create_app
from localgate.core.cache import RedisPromptCache

pytest.importorskip("redis.asyncio")

REPLY = {"choices": [{"message": {"content": "grüezi"}}], "usage": {"prompt_tokens": 3}}


@asynccontextmanager
async def _cache(url, **options):
    cache = RedisPromptCache(url, prefix=f"localgate:test:{uuid.uuid4().hex}:", **options)
    try:
        yield cache
    finally:
        await cache.aclose()


async def test_a_reply_is_found_by_another_worker(redis_url):
    async with _cache(redis_url) as worker_a, _cache(redis_url) as worker_b:
        worker_b.prefix = worker_a.prefix
        assert await worker_b.get("k") is None
        await worker_a.set("k", REPLY)
        assert await worker_b.get("k") == REPLY
        assert worker_b.stats() == {
            "shared": True,
            "ttl_seconds": 300,
            "hits": 1,
            "misses": 1,
            "hit_rate": 0.5,
        }


async def test_entries_expire_after_the_ttl(redis_url):
    async with _cache(redis_url, ttl_seconds=1) as cache:
        await cache.set("k", REPLY)
        assert await cache.get("k") == REPLY
        await asyncio.sleep(1.1)
        assert await cache.get("k") is None


async def test_ttl_of_zero_means_entries_never_expire(redis_url):
    async with _cache(redis_url, ttl_seconds=0) as cache:
        await cache.set("k", REPLY)
        assert await cache.redis.ttl(cache.prefix + "k") == -1
        await cache.redis.delete(cache.prefix + "k")


async def test_an_entry_that_cannot_be_read_is_a_miss(redis_url):
    async with _cache(redis_url) as cache:
        await cache.redis.set(cache.prefix + "k", "{", ex=5)
        assert await cache.get("k") is None


async def test_a_redis_that_is_down_is_a_miss():
    async with _cache("redis://127.0.0.1:1") as cache:
        await cache.set("k", REPLY)
        assert await cache.get("k") is None
        assert cache.stats()["misses"] == 1


async def test_a_redis_that_does_not_answer_is_a_miss():
    async def say_nothing(reader, writer):
        await reader.read()
        writer.close()

    server = await asyncio.start_server(say_nothing, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    async with _cache(f"redis://127.0.0.1:{port}") as cache:
        assert await asyncio.wait_for(cache.get("k"), 5) is None
    server.close()


@asynccontextmanager
async def _gateway(settings, tmp_path, redis_url):
    settings.cache_enabled = True
    settings.memory_enabled = False
    settings.redis_url = redis_url
    app = create_app(settings, database_config_path=tmp_path / "cfg.json")
    async with (
        AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
        app.router.lifespan_context(app),
    ):
        yield app, client


async def _key(client, admin_headers, **policy):
    created = await client.post(
        "/admin/keys", headers=admin_headers, json={"name": "cache-key", **policy}
    )
    assert created.status_code < 300, created.text
    return {"Authorization": f"Bearer {created.json()['api_key']}"}


@pytest.mark.parametrize("stream", [False, True])
async def test_chat_replies_are_shared_but_never_between_keys(
    settings, tmp_path, redis_url, admin_headers, stream
):
    question = {"role": "user", "content": f"question {uuid.uuid4().hex}"}
    body = {"model": "fake-model", "messages": [question], "stream": stream}
    async with _gateway(settings, tmp_path, redis_url) as (app, client):
        mine, other = [await _key(client, admin_headers) for _ in range(2)]
        for headers, calls in [(mine, 1), (mine, 1), (other, 2)]:
            reply = await client.post("/v1/chat/completions", headers=headers, json=body)
            assert reply.status_code == 200
            assert len(app.state.backend.calls) == calls
        health = (await client.get("/health", headers=admin_headers)).json()
    assert health["cache"]["shared"] is True
    assert health["cache"]["hits"] == 1


@pytest.mark.parametrize("stream", [False, True])
async def test_a_key_that_stores_no_conversations_leaves_nothing_in_redis(
    settings, tmp_path, redis_url, admin_headers, stream
):
    question = {"role": "user", "content": f"question {uuid.uuid4().hex}"}
    body = {"model": "fake-model", "messages": [question], "stream": stream}
    async with _gateway(settings, tmp_path, redis_url) as (app, client):
        app.state.cache.prefix = f"localgate:test:{uuid.uuid4().hex}:"
        headers = await _key(client, admin_headers, store_conversations=False)
        for _ in range(2):
            await client.post("/v1/chat/completions", headers=headers, json=body)
        assert len(app.state.backend.calls) == 2
        stored = [k async for k in app.state.cache.redis.scan_iter(f"{app.state.cache.prefix}*")]
    assert stored == []
