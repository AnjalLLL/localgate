"""``"stream": true`` on the legacy ``/v1/completions`` route."""

import asyncio
import json

import httpx
import pytest
from sqlalchemy import select

from localgate.api import chat as chat_module
from localgate.app import create_app
from localgate.config import Settings
from localgate.core.token_counter import count_tokens
from localgate.db.models import ConversationMessage, UsageRecord
from tests.conftest import TEST_ADMIN_KEY

PROMPT = "once upon a time"
ROLE = {"choices": [{"index": 0, "delta": {"role": "assistant"}}]}
WORDS = [{"choices": [{"index": 0, "delta": {"content": f"word{i} "}}]} for i in range(3)]
STOP = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
USAGE = {"prompt_tokens": 1234, "completion_tokens": 56, "total_tokens": 1290}
TEXT = "word0 word1 word2 "


def _streams(backend, chunks, error=None):
    """Make ``backend`` stream ``chunks``, then raise ``error`` if there is one."""

    async def chat_stream(request):
        backend.calls.append(request)
        for chunk in chunks:
            yield chunk
        if error is not None:
            raise error

    backend.chat_stream = chat_stream


async def _stream(client, headers, **extra):
    body = {"model": "fake-model", "prompt": PROMPT, "stream": True, **extra}
    resp = await client.post("/v1/completions", headers=headers, json=body)
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    data = [line[6:] for line in resp.text.splitlines() if line.startswith("data: ")]
    assert data[-1] == "[DONE]"
    return [json.loads(d) for d in data[:-1]]


async def _billed(app):
    async with app.state.session_factory() as session:
        rows = (await session.scalars(select(UsageRecord))).all()
        return [(r.prompt_tokens, r.completion_tokens) for r in rows]


async def test_a_stream_is_text_completion_chunks(app, client, auth_headers):
    _streams(app.state.backend, [ROLE, *WORDS, STOP, {"choices": [], "usage": USAGE}])

    chunks = await _stream(client, auth_headers, max_tokens=50)

    assert [c["choices"] for c in chunks] == [
        [{"index": 0, "text": "word0 ", "finish_reason": None}],
        [{"index": 0, "text": "word1 ", "finish_reason": None}],
        [{"index": 0, "text": "word2 ", "finish_reason": None}],
        [{"index": 0, "text": "", "finish_reason": "stop"}],
    ]
    assert {c["object"] for c in chunks} == {"text_completion"}
    assert {c["model"] for c in chunks} == {"fake-model"}
    assert len({c["id"] for c in chunks}) == 1
    assert not any("usage" in c for c in chunks)  # the client didn't ask for it

    sent = app.state.backend.calls[-1]
    assert sent["messages"] == [{"role": "user", "content": PROMPT}]
    assert sent["stream"] is True
    assert sent["max_tokens"] == 50
    assert "prompt" not in sent


async def test_a_client_that_asked_for_usage_gets_it_last(app, client, auth_headers):
    _streams(app.state.backend, [*WORDS, STOP, {"choices": [], "usage": USAGE}])
    chunks = await _stream(client, auth_headers, stream_options={"include_usage": True})
    assert chunks[-1]["choices"] == []
    assert chunks[-1]["usage"] == USAGE
    assert not any("usage" in c for c in chunks[:-1])


async def test_the_backends_counts_are_recorded_and_no_conversation(app, client, auth_headers):
    _streams(app.state.backend, [*WORDS, {**STOP, "usage": USAGE}])
    await _stream(client, auth_headers)
    assert await _billed(app) == [(1234, 56)]
    async with app.state.session_factory() as session:
        assert (await session.scalars(select(ConversationMessage))).all() == []


async def test_without_counts_the_estimate_is_recorded(app, client, auth_headers):
    _streams(app.state.backend, WORDS)
    await _stream(client, auth_headers)
    assert await _billed(app) == [(count_tokens(PROMPT), count_tokens(TEXT))]


async def test_a_backend_error_midway_is_reported_in_the_stream_and_billed(
    app, client, auth_headers
):
    _streams(app.state.backend, WORDS, error=httpx.ReadError("connection reset"))

    chunks = await _stream(client, auth_headers)

    assert "".join(c["choices"][0]["text"] for c in chunks[:-1]) == TEXT
    assert chunks[-1]["error"]["type"] == "backend_error"
    assert app.state.scheduler.active == 0
    await asyncio.gather(*chat_module._pending_writes)
    assert await _billed(app) == [(count_tokens(PROMPT), count_tokens(TEXT))]


@pytest.mark.parametrize(
    ("path", "asked"),
    [
        ("completions", {"prompt": PROMPT}),
        ("responses", {"input": PROMPT}),
        ("messages", {"messages": [{"role": "user", "content": PROMPT}]}),
    ],
)
async def test_a_disconnect_stops_the_backend_and_bills_what_was_sent(
    app, client, admin_headers, path, asked
):
    """Speaks ASGI directly: httpx's test transport can't hang up midway."""
    # Without a conversation to save: the in-memory database has one connection, and the
    # request that is torn down meanwhile would roll it back.
    created = await client.post(
        "/admin/keys", headers=admin_headers, json={"name": "k", "store_conversations": False}
    )
    closed = asyncio.Event()
    got_two = asyncio.Event()

    async def endless(_request):
        try:
            while True:
                yield WORDS[0]
                await asyncio.sleep(0.001)
        finally:
            closed.set()

    app.state.backend.chat_stream = endless
    body = json.dumps({"model": "fake-model", **asked, "stream": True}).encode()
    incoming = [{"type": "http.request", "body": body, "more_body": False}]
    sent: list[bytes] = []

    async def receive():
        if incoming:
            return incoming.pop()
        await got_two.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.body" and message.get("body"):
            sent.append(message["body"])
            if b"".join(sent).count(b"word0 ") == 2:
                got_two.set()

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": f"/v1/{path}",
        "raw_path": f"/v1/{path}".encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [
            (b"host", b"test"),
            (b"content-type", b"application/json"),
            (b"authorization", f"Bearer {created.json()['api_key']}".encode()),
        ],
        "client": ("127.0.0.1", 1234),
        "server": ("test", 80),
    }
    await asyncio.wait_for(app(scope, receive, send), timeout=10)

    await asyncio.wait_for(closed.wait(), timeout=5)
    assert app.state.scheduler.active == 0
    await asyncio.gather(*chat_module._pending_writes)
    [(prompt_tokens, completion_tokens)] = await _billed(app)
    assert prompt_tokens == count_tokens(PROMPT)
    assert completion_tokens >= count_tokens("word0 word0 ")


async def test_a_client_that_hangs_up_after_the_whole_reply_is_still_billed(app, client):
    """Some clients close the connection at ``[DONE]``, while the reply is being saved."""
    _streams(app.state.backend, WORDS)
    [target] = app.state.pool.members
    saving, may_finish = asyncio.Event(), asyncio.Event()
    saved: list[str] = []

    async def record(reply):
        saving.set()
        await may_finish.wait()
        saved.append(reply.text)

    async def read():
        stream = chat_module.relay_stream(
            started=0.0,
            lease=await target.scheduler.acquire("key", None),
            targets=[target],
            per_key_limit=None,
            api_key_id="key",
            payload={"model": "m", "messages": [{"role": "user", "content": PROMPT}]},
            render=lambda chunk: chunk,
            record=record,
        )
        return [event async for event in stream]

    request = asyncio.create_task(read())
    await asyncio.wait_for(saving.wait(), timeout=5)
    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request
    may_finish.set()
    await asyncio.gather(*chat_module._pending_writes)
    assert saved == [TEXT]


@pytest.fixture
def two_backends(tmp_path):
    names = ({"name": n, "type": "fake", "url": n, "models": ["m"]} for n in ("first", "second"))
    return create_app(
        Settings(
            _env_file=None,
            database_url="sqlite+aiosqlite:///:memory:",
            backend_type="fake",
            backend_url="",
            admin_key=TEST_ADMIN_KEY,
            log_level="WARNING",
            backends=json.dumps(list(names)),
        ),
        database_config_path=tmp_path / "localgate-test-config.json",
    )


@pytest.mark.parametrize("already_sent", [0, 1])
async def test_failover_happens_only_before_the_first_token(two_backends, already_sent):
    transport = httpx.ASGITransport(app=two_backends)
    async with (
        two_backends.router.lifespan_context(two_backends),
        httpx.AsyncClient(transport=transport, base_url="http://test") as client,
    ):
        created = await client.post(
            "/admin/keys", headers={"X-Admin-Key": TEST_ADMIN_KEY}, json={"name": "k"}
        )
        headers = {"Authorization": f"Bearer {created.json()['api_key']}"}
        first, second = two_backends.state.pool.members
        _streams(first.backend, WORDS[:already_sent], error=httpx.ConnectError("refused"))
        _streams(second.backend, WORDS)

        chunks = await _stream(client, headers, model="m")

        if already_sent:
            assert chunks[0]["choices"][0]["text"] == "word0 "
            assert "error" in chunks[1]
            assert second.backend.calls == []
        else:
            assert "".join(c["choices"][0]["text"] for c in chunks) == TEXT
        assert (first.scheduler.active, second.scheduler.active) == (0, 0)
        await asyncio.gather(*chat_module._pending_writes)
