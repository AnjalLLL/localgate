"""Token counts of streamed replies: the backend's own when it reports them, an
estimate otherwise. The chunk that carries them only reaches clients that asked."""

import json

import pytest
from sqlalchemy import select

from localgate.api import chat as chat_module
from localgate.core.token_counter import count_message_tokens, count_tokens
from localgate.db.models import UsageRecord

MESSAGES = [{"role": "user", "content": "hello there"}]
WORDS = [{"choices": [{"index": 0, "delta": {"content": f"word{i} "}}]} for i in range(3)]
USAGE = {"prompt_tokens": 1234, "completion_tokens": 56, "total_tokens": 1290}
USAGE_CHUNK = {"choices": [], "usage": USAGE}


@pytest.fixture
def backend_streams(app, client):
    """Make the backend stream the given chunks, for any request."""

    def install(chunks):
        async def chat_stream(_request):
            for chunk in chunks:
                yield chunk

        app.state.backend.chat_stream = chat_stream

    return install


async def _stream(client, headers, **extra):
    body = {"model": "fake-model", "messages": MESSAGES, "stream": True, **extra}
    resp = await client.post("/v1/chat/completions", headers=headers, json=body)
    assert resp.status_code == 200
    data = [line[6:] for line in resp.text.splitlines() if line.startswith("data: ")]
    assert data[-1] == "[DONE]"
    return [json.loads(d) for d in data[:-1]]


async def _billed(app):
    async with app.state.session_factory() as session:
        rows = (await session.scalars(select(UsageRecord).order_by(UsageRecord.created_at))).all()
        return [(r.prompt_tokens, r.completion_tokens, r.cached) for r in rows]


async def test_reported_counts_are_billed_and_the_extra_chunk_stays_here(
    app, client, auth_headers, backend_streams
):
    # Some servers add "usage": null to every other chunk once they are asked.
    backend_streams([*({**w, "usage": None} for w in WORDS), USAGE_CHUNK])
    assert await _stream(client, auth_headers) == WORDS
    assert await _billed(app) == [(1234, 56, False)]


async def test_a_repeat_from_the_cache_is_billed_with_the_same_counts(
    app, client, auth_headers, backend_streams
):
    # Without memory, the same request sends the same prompt both times.
    app.state.settings.memory_enabled = False
    app.state.settings.cache_enabled = True
    backend_streams([*WORDS, USAGE_CHUNK])
    await _stream(client, auth_headers)
    await _stream(client, auth_headers)
    assert await _billed(app) == [(1234, 56, False), (1234, 56, True)]


@pytest.mark.parametrize("include_usage", [True, False])
async def test_a_cached_stream_replays_usage_only_when_requested(
    app, client, auth_headers, backend_streams, include_usage
):
    app.state.settings.memory_enabled = False
    app.state.settings.cache_enabled = True
    backend_streams([*WORDS, USAGE_CHUNK])
    options = {"stream_options": {"include_usage": include_usage}}

    first = await _stream(client, auth_headers, **options)
    cached = await _stream(client, auth_headers, **options)

    assert (first[-1] == USAGE_CHUNK) is include_usage
    assert (cached[-1] == USAGE_CHUNK) is include_usage
    assert app.state.cache.stats()["hits"] == 1


async def test_a_client_that_asked_for_usage_gets_the_chunk(
    app, client, auth_headers, backend_streams
):
    backend_streams([*WORDS, USAGE_CHUNK])
    chunks = await _stream(client, auth_headers, stream_options={"include_usage": True})
    assert chunks == [*WORDS, USAGE_CHUNK]
    assert await _billed(app) == [(1234, 56, False)]


@pytest.mark.parametrize(
    "last",
    [
        [],
        [{"choices": [], "usage": {"prompt_tokens": 0, "completion_tokens": 0}}],
    ],
    ids=["no usage", "zeros"],
)
async def test_without_counts_from_the_backend_the_estimate_is_billed(
    app, client, auth_headers, backend_streams, last
):
    backend_streams([*WORDS, *last])
    assert await _stream(client, auth_headers) == WORDS
    estimate = (count_message_tokens(MESSAGES), count_tokens("word0 word1 word2 "), False)
    assert await _billed(app) == [estimate]


async def test_a_dropped_stream_is_billed_by_estimate_even_after_partial_counts(
    app, client, api_key, backend_streams
):
    partial = {"prompt_tokens": 1234, "completion_tokens": 1}
    backend_streams([{**w, "usage": partial} for w in WORDS])
    key_id, _ = api_key
    stream = chat_module._stream_and_record(
        lease=await app.state.scheduler.acquire(key_id),
        targets=app.state.pool.members,
        per_key_limit=None,
        store_conversations=False,
        backend=app.state.backend,
        settings=app.state.settings,
        cache=app.state.cache,
        payload={"model": "fake-model", "messages": MESSAGES},
        key="k",
        api_key_id=key_id,
        session_id="s1",
        model="fake-model",
        user_text="hello there",
        started=0.0,
        session_factory=app.state.session_factory,
    )
    await stream.__anext__()
    await stream.__anext__()
    await stream.aclose()  # what the server does when the client disconnects
    for write in list(chat_module._pending_writes):
        await write

    estimate = (count_message_tokens(MESSAGES), count_tokens("word0 word1 "), False)
    assert await _billed(app) == [estimate]
