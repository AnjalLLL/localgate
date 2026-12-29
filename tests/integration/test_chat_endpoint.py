"""The /v1/chat/completions pipeline, end to end against the FakeBackend."""

import json

import pytest
from sqlalchemy import select

from localgate.db.models import UsageRecord


async def test_chat_completion_roundtrip(client, auth_headers):
    resp = await client.post(
        "/v1/chat/completions",
        headers={**auth_headers, "X-Session-Id": "session-a"},
        json={"model": "fake-model", "messages": [{"role": "user", "content": "hello there"}]},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["choices"][0]["message"]["content"] == "Echo: hello there"
    assert body["usage"]["total_tokens"] > 0


async def test_same_session_id_is_isolated_between_api_keys(client, admin_headers, auth_headers):
    second = await client.post("/admin/keys", headers=admin_headers, json={"name": "second-key"})
    second_headers = {"Authorization": f"Bearer {second.json()['api_key']}"}
    session = "shared-client-session"
    body_a = {
        "model": "fake-model",
        "messages": [{"role": "user", "content": "secret owned by key A"}],
    }
    body_b = {
        "model": "fake-model",
        "messages": [{"role": "user", "content": "secret owned by key B"}],
    }
    await client.post(
        "/v1/chat/completions",
        headers={**auth_headers, "X-Session-Id": session},
        json=body_a,
    )
    await client.post(
        "/v1/chat/completions",
        headers={**second_headers, "X-Session-Id": session},
        json=body_b,
    )

    history_a = (await client.get(f"/v1/conversations/{session}", headers=auth_headers)).json()
    history_b = (await client.get(f"/v1/conversations/{session}", headers=second_headers)).json()
    text_a = " ".join(message["content"] for message in history_a["messages"])
    text_b = " ".join(message["content"] for message in history_b["messages"])
    assert "key A" in text_a and "key B" not in text_a
    assert "key B" in text_b and "key A" not in text_b


async def test_missing_auth_is_rejected_in_the_openai_error_shape(client):
    """The OpenAI SDK parses failures out of {"error": {...}}. FastAPI's default
    {"detail": ...} envelope would reach those clients as an unreadable error."""
    resp = await client.post(
        "/v1/chat/completions",
        json={"model": "fake-model", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == 401
    error = resp.json()["error"]
    assert error["type"] == "authentication_error"
    assert error["code"] == "missing_api_key"


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        ({"model": "fake-model"}, "messages is required"),
        ({"model": "fake-model", "messages": []}, "messages cannot be empty"),
        (
            {
                "model": "fake-model",
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": 9,
            },
            "temperature is out of range",
        ),
    ],
)
async def test_malformed_bodies_are_422_not_500(client, auth_headers, body, reason):
    """A bad request must be the caller's fault, not a crash: the pre-Pydantic
    handler read body["messages"] directly and turned a missing field into a 500."""
    resp = await client.post("/v1/chat/completions", headers=auth_headers, json=body)
    assert resp.status_code == 422, reason
    assert resp.json()["error"]["type"] == "invalid_request_error"


async def test_usage_is_recorded_after_chat(client, admin_headers, api_key, auth_headers):
    key_id, _ = api_key
    await client.post(
        "/v1/chat/completions",
        headers={**auth_headers, "X-Session-Id": "session-b"},
        json={"model": "fake-model", "messages": [{"role": "user", "content": "count my tokens"}]},
    )
    usage = (await client.get(f"/admin/usage/{key_id}", headers=admin_headers)).json()
    assert usage["request_count"] == 1
    assert usage["total_tokens"] > 0


async def test_streaming_returns_sse_frames_and_terminates_with_done(client, auth_headers):
    async with client.stream(
        "POST",
        "/v1/chat/completions",
        headers={**auth_headers, "X-Session-Id": "stream-1"},
        json={
            "model": "fake-model",
            "messages": [{"role": "user", "content": "stream this"}],
            "stream": True,
        },
    ) as resp:
        assert resp.status_code == 200
        lines = [line async for line in resp.aiter_lines() if line.startswith("data:")]

    assert lines[-1] == "data: [DONE]"
    text = "".join(
        json.loads(line[5:])["choices"][0]["delta"].get("content", "") for line in lines[:-1]
    )
    assert "Echo: stream this" in text


async def test_streaming_still_records_usage_after_the_body_is_sent(client, auth_headers, app):
    """The streaming path persists the turn *after* the response is sent, by which
    point FastAPI has torn down the request's dependencies — so it must open its own
    session rather than reuse the injected one."""
    async with client.stream(
        "POST",
        "/v1/chat/completions",
        headers={**auth_headers, "X-Session-Id": "stream-2"},
        json={
            "model": "fake-model",
            "messages": [{"role": "user", "content": "persist me"}],
            "stream": True,
        },
    ) as resp:
        [line async for line in resp.aiter_lines()]  # drain

    async with app.state.session_factory() as session:
        records = (await session.execute(select(UsageRecord))).scalars().all()

    assert len(records) == 1
    assert records[0].completion_tokens > 0


async def test_model_alias_is_resolved_before_the_backend_sees_it(client, auth_headers, app):
    app.state.settings.model_aliases = {"fast": "phi4-mini"}

    await client.post(
        "/v1/chat/completions",
        headers=auth_headers,
        json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
    )

    assert app.state.backend.calls[-1]["model"] == "phi4-mini"


async def test_unknown_fields_are_forwarded_to_the_backend(client, auth_headers, app):
    """Backends keep adding sampling knobs. A gateway that dropped the ones it does
    not know about would quietly change the caller's results."""
    await client.post(
        "/v1/chat/completions",
        headers=auth_headers,
        json={
            "model": "fake-model",
            "messages": [{"role": "user", "content": "hi"}],
            "top_k": 40,
            "repeat_penalty": 1.1,
        },
    )

    forwarded = app.state.backend.calls[-1]
    assert forwarded["top_k"] == 40
    assert forwarded["repeat_penalty"] == 1.1


async def test_models_listing_carries_context_window_and_capabilities(client, auth_headers, app):
    backend = app.state.backend

    async def context_window(model):
        return 4096

    async def capabilities(model):
        return ["completion", "tools"]

    backend.context_window = context_window
    backend.capabilities = capabilities
    card = (await client.get("/v1/models", headers=auth_headers)).json()["data"][0]
    assert card["context_window"] == 4096
    assert card["capabilities"] == ["completion", "tools"]
    assert "quantization" not in card  # unknown fields are left out, not null


async def test_cached_tool_call_reply_is_replayed_as_stream_with_index_and_finish_reason(
    client, auth_headers, app
):
    app.state.settings.cache_enabled = True
    tool_call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city":"Pune"}'},
    }

    async def fake_chat(payload):
        return {
            "id": "chatcmpl-tool",
            "object": "chat.completion",
            "created": 1,
            "model": payload["model"],
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": None, "tool_calls": [tool_call]},
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 8, "total_tokens": 13},
        }

    app.state.backend.chat = fake_chat
    body = {"model": "fake-model", "messages": [{"role": "user", "content": "weather in Pune"}]}

    first = await client.post("/v1/chat/completions", headers=auth_headers, json=body)
    assert first.status_code == 200
    assert first.json()["choices"][0]["message"]["tool_calls"] == [tool_call]

    async with client.stream(
        "POST",
        "/v1/chat/completions",
        headers=auth_headers,
        json={**body, "stream": True},
    ) as second:
        assert second.status_code == 200
        lines = [line async for line in second.aiter_lines() if line.startswith("data:")]

    assert app.state.cache.stats()["hits"] == 1

    assert lines[-1] == "data: [DONE]"
    frame = json.loads(lines[0][5:])
    choice = frame["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["delta"]["tool_calls"] == [{"index": 0, **tool_call}]
    assert "content" not in choice["delta"]


async def test_streamed_reply_with_tool_calls_is_not_cached(client, auth_headers, app):
    app.state.settings.cache_enabled = True
    stream_calls = 0

    async def fake_stream(payload):
        nonlocal stream_calls
        stream_calls += 1
        yield {
            "id": f"chatcmpl-s{stream_calls}",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": payload["model"],
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": "Checking..."},
                    "finish_reason": None,
                }
            ],
        }
        yield {
            "id": f"chatcmpl-s{stream_calls}",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": payload["model"],
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_s1",
                                "type": "function",
                                "function": {"name": "lookup", "arguments": "{}"},
                            }
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ],
        }

    app.state.backend.chat_stream = fake_stream
    body = {
        "model": "fake-model",
        "messages": [{"role": "user", "content": "lookup now"}],
        "stream": True,
    }

    for _ in range(2):
        async with client.stream(
            "POST", "/v1/chat/completions", headers=auth_headers, json=body
        ) as resp:
            assert resp.status_code == 200
            [line async for line in resp.aiter_lines()]

    assert stream_calls == 2
    assert app.state.cache.stats()["entries"] == 0


@pytest.mark.parametrize(("sent", "cached"), [("length", "length"), (None, "stop")])
async def test_a_cached_stream_keeps_the_finish_reason_of_the_original(
    client, auth_headers, app, sent, cached
):
    """A reply cut off by max_tokens must not look complete when it is repeated."""
    app.state.settings.cache_enabled = True
    stream_calls = 0

    async def fake_stream(payload):
        nonlocal stream_calls
        stream_calls += 1
        yield {"choices": [{"index": 0, "delta": {"content": "Once upon"}, "finish_reason": None}]}
        yield {"choices": [{"index": 0, "delta": {}, "finish_reason": sent}]}
        # The token counts come after the finish reason, in a chunk without choices.
        yield {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2}}

    app.state.backend.chat_stream = fake_stream
    body = {"model": "fake-model", "messages": [{"role": "user", "content": "tell me a story"}]}

    async def streamed_finish_reason():
        resp = await client.post(
            "/v1/chat/completions", headers=auth_headers, json={**body, "stream": True}
        )
        data = [line[6:] for line in resp.text.splitlines() if line.startswith("data: ")]
        assert data[-1] == "[DONE]"
        return json.loads(data[-2])["choices"][0]["finish_reason"]

    assert await streamed_finish_reason() == sent
    assert await streamed_finish_reason() == cached

    # The cached body also answers the same request without streaming.
    whole = await client.post("/v1/chat/completions", headers=auth_headers, json=body)
    assert whole.json()["choices"][0]["finish_reason"] == cached
    assert stream_calls == 1


async def test_cached_stream_preserves_reasoning_for_streamed_and_non_streamed_replies(
    client, auth_headers, app
):
    app.state.settings.memory_enabled = False
    app.state.settings.cache_enabled = True
    stream_calls = 0

    async def fake_stream(_payload):
        nonlocal stream_calls
        stream_calls += 1
        yield {"choices": [{"index": 0, "delta": {"reasoning": "Step 1. "}, "finish_reason": None}]}
        yield {"choices": [{"index": 0, "delta": {"reasoning": "Step 2."}, "finish_reason": None}]}
        yield {"choices": [{"index": 0, "delta": {"content": "42"}, "finish_reason": None}]}
        yield {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}

    app.state.backend.chat_stream = fake_stream
    body = {"model": "fake-model", "messages": [{"role": "user", "content": "think streamed"}]}

    first = await client.post(
        "/v1/chat/completions", headers=auth_headers, json={**body, "stream": True}
    )
    assert first.status_code == 200

    replayed = await client.post(
        "/v1/chat/completions", headers=auth_headers, json={**body, "stream": True}
    )
    assert replayed.status_code == 200
    frames = [
        json.loads(line[6:])
        for line in replayed.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    assert frames[0]["choices"][0]["delta"] == {
        "role": "assistant",
        "reasoning": "Step 1. Step 2.",
        "content": "42",
    }

    whole = await client.post("/v1/chat/completions", headers=auth_headers, json=body)
    assert whole.json()["choices"][0]["message"] == {
        "role": "assistant",
        "content": "42",
        "reasoning": "Step 1. Step 2.",
    }
    assert stream_calls == 1


async def test_cached_non_streamed_reasoning_and_no_empty_field_when_absent(
    client, auth_headers, app
):
    app.state.settings.memory_enabled = False
    app.state.settings.cache_enabled = True
    chat_calls = 0

    async def fake_chat(payload):
        nonlocal chat_calls
        chat_calls += 1
        user_msg = payload["messages"][-1]["content"]
        message = {"role": "assistant", "content": f"Answer: {user_msg}"}
        if user_msg == "with reasoning":
            message["reasoning"] = "Let me check."
        return {
            "id": f"chatcmpl-{chat_calls}",
            "object": "chat.completion",
            "created": 1,
            "model": payload["model"],
            "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        }

    app.state.backend.chat = fake_chat

    with_body = {"model": "fake-model", "messages": [{"role": "user", "content": "with reasoning"}]}
    resp = await client.post("/v1/chat/completions", headers=auth_headers, json=with_body)
    assert resp.status_code == 200
    replayed = await client.post(
        "/v1/chat/completions", headers=auth_headers, json={**with_body, "stream": True}
    )
    frames = [
        json.loads(line[6:])
        for line in replayed.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    assert frames[0]["choices"][0]["delta"] == {
        "role": "assistant",
        "reasoning": "Let me check.",
        "content": "Answer: with reasoning",
    }

    plain_body = {"model": "fake-model", "messages": [{"role": "user", "content": "plain"}]}
    await client.post("/v1/chat/completions", headers=auth_headers, json=plain_body)
    plain_stream = await client.post(
        "/v1/chat/completions", headers=auth_headers, json={**plain_body, "stream": True}
    )
    plain_frames = [
        json.loads(line[6:])
        for line in plain_stream.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    assert "reasoning" not in plain_frames[0]["choices"][0]["delta"]
    assert chat_calls == 2


async def test_developer_role_is_forwarded_as_system_and_unknown_roles_stay_422(
    client, auth_headers, app
):
    forwarded: list[dict] = []
    original_chat = app.state.backend.chat

    async def capture_chat(payload):
        forwarded.append(payload)
        return await original_chat(payload)

    app.state.backend.chat = capture_chat

    resp = await client.post(
        "/v1/chat/completions",
        headers=auth_headers,
        json={
            "model": "fake-model",
            "messages": [
                {"role": "developer", "content": "Answer in one sentence."},
                {"role": "user", "content": "hello"},
            ],
        },
    )
    assert resp.status_code == 200
    assert forwarded[0]["messages"] == [
        {"role": "system", "content": "Answer in one sentence."},
        {"role": "user", "content": "hello"},
    ]

    bad = await client.post(
        "/v1/chat/completions",
        headers=auth_headers,
        json={
            "model": "fake-model",
            "messages": [{"role": "moderator", "content": "hello"}],
        },
    )
    assert bad.status_code == 422
    assert bad.json()["error"]["type"] == "invalid_request_error"
