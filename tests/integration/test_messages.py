"""``/v1/messages``: a request in Anthropic's format, answered through the chat route."""

import json

import httpx
import pytest

from localgate.core.errors import ServiceBusyError

HELLO = {
    "model": "fake-model",
    "max_tokens": 100,
    "messages": [{"role": "user", "content": "Hello"}],
}


@pytest.fixture
def headers(api_key):
    return {"x-api-key": api_key[1], "anthropic-version": "2023-06-01"}


async def _create(client, headers, **body):
    return await client.post("/v1/messages", headers=headers, json={**HELLO, **body})


def _error(resp):
    """The type and the message of an error, which has Anthropic's shape and nothing more."""
    body = resp.json()
    assert body == {
        "type": "error",
        "error": {"type": body["error"]["type"], "message": body["error"]["message"]},
    }
    return body["error"]["type"], body["error"]["message"]


async def test_a_text_reply_in_anthropics_format(client, headers):
    resp = await _create(client, headers)

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body.pop("id").startswith("msg_")
    assert body == {
        "type": "message",
        "role": "assistant",
        "model": "fake-model",
        "content": [{"type": "text", "text": "Echo: Hello"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {
            "input_tokens": 1,
            "output_tokens": 2,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
        },
    }


async def test_the_request_reaches_the_backend_as_a_chat(app, client, headers):
    first = (await _create(client, headers)).json()
    cached = {"type": "text", "text": "Be brief.", "cache_control": {"type": "ephemeral"}}
    resp = await _create(
        client,
        headers,
        system=[cached, {"type": "text", "text": "Answer in French."}],
        messages=[
            *HELLO["messages"],
            # A client keeps the conversation by sending the reply's content back.
            {"role": "assistant", "content": first["content"]},
            {
                "role": "user",
                "content": [{"type": "text", "text": "And"}, {"type": "text", "text": "now?"}],
            },
        ],
        max_tokens=50,
        temperature=0.5,
        top_p=0.9,
        top_k=40,
        stop_sequences=["END", "STOP"],
        metadata={"user_id": "u1"},
    )

    assert resp.status_code == 200, resp.text
    call = app.state.backend.calls[-1]
    assert call["messages"] == [
        {"role": "system", "content": "Be brief.\n\nAnswer in French."},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Echo: Hello"},
        {"role": "user", "content": "And\n\nnow?"},
    ]
    assert (
        call["max_tokens"],
        call["temperature"],
        call["top_p"],
        call["top_k"],
        call["stop"],
    ) == (
        50,
        0.5,
        0.9,
        40,
        ["END", "STOP"],
    )
    assert "metadata" not in call
    assert "stop_sequences" not in call

    # Requests without them stay unchanged.
    assert (await _create(client, headers)).status_code == 200
    plain = app.state.backend.calls[-1]
    assert "top_k" not in plain and "stop" not in plain


@pytest.mark.parametrize(
    ("finish_reason", "stop_reason"),
    [("stop", "end_turn"), (None, "end_turn"), ("length", "max_tokens")],
)
async def test_a_cut_off_reply_says_so(app, client, headers, finish_reason, stop_reason):
    async def chat(_request):  # no usage either: the counts are then localgate's own
        return {"choices": [{"message": {"content": "Once upon"}, "finish_reason": finish_reason}]}

    app.state.backend.chat = chat
    body = (await _create(client, headers)).json()

    assert body["stop_reason"] == stop_reason
    assert body["usage"]["input_tokens"] > 0
    assert body["usage"]["output_tokens"] == 2


@pytest.mark.parametrize(
    ("sent", "named"),
    [
        ({"tools": [{"type": "web_search_20250305", "name": "web_search"}]}, "`tools[0]`"),
        ({"tools": [{"name": "add", "input_schema": {}, "defer_loading": True}]}, "defer_loading`"),
        ({"thinking": {"type": "enabled", "budget_tokens": 1024}}, "`thinking`"),
        ({"messages": [{"role": "user", "content": [{"type": "image", "source": {}}]}]}, "'image'"),
        ({"system": [{"type": "document"}]}, "`system[0]`"),
    ],
)
async def test_what_is_not_supported_is_refused_by_name(app, client, headers, sent, named):
    resp = await _create(client, headers, **sent)

    assert resp.status_code == 400, resp.text
    kind, message = _error(resp)
    assert kind == "invalid_request_error"
    assert named in message
    assert app.state.backend.calls == []


async def test_empty_values_count_as_not_sent(app, client, headers):
    unused = {"stream": False, "tools": [], "stop_sequences": [], "top_k": None, "system": ""}
    resp = await _create(client, headers, thinking={"type": "disabled"}, **unused)

    assert resp.status_code == 200, resp.text
    call = app.state.backend.calls[-1]
    assert "stop" not in call and "top_k" not in call


@pytest.mark.parametrize(
    "bad",
    [
        [{"content": "Hello"}],
        [{"role": "system", "content": "Hello"}],
        [{"role": ["user"], "content": "Hello"}],
        [{"role": "user"}],
        [{"role": "user", "content": [{"type": "text"}]}],
        [{"role": "user", "content": {"type": "text", "text": "Hello"}}],
        [{"role": "user", "content": [{"type": "tool_use", "id": "1", "name": "f", "input": {}}]}],
        [{"role": "assistant", "content": [{"type": "tool_use", "id": "1", "name": "f"}]}],
        [{"role": "assistant", "content": [{"type": "tool_result", "tool_use_id": "1"}]}],
        [{"role": "user", "content": [{"type": "tool_result", "content": "18"}]}],
    ],
)
async def test_a_malformed_message_is_a_400(client, headers, bad):
    resp = await _create(client, headers, messages=bad)

    assert resp.status_code == 400, resp.text
    kind, message = _error(resp)
    assert kind == "invalid_request_error"
    assert "`messages[0]" in message


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"messages": []},
        {**HELLO, "max_tokens": 0},
        {**HELLO, "top_k": 0},
        {**HELLO, "top_k": -1},
        {**HELLO, "stop_sequences": ["END", ""]},
    ],
)
async def test_a_body_that_fails_validation_has_anthropics_error(client, headers, body):
    resp = await client.post("/v1/messages", headers=headers, json=body)

    assert resp.status_code == 422
    assert _error(resp)[0] == "invalid_request_error"


async def test_the_key_comes_in_either_header(client, api_key, auth_headers):
    assert (await _create(client, auth_headers)).status_code == 200
    # Tools set up for Anthropic may send a key of theirs beside ours: the bearer token counts.
    assert (await _create(client, {**auth_headers, "x-api-key": "other"})).status_code == 200
    assert (await client.get("/v1/models", headers={"x-api-key": api_key[1]})).status_code == 200

    for bad in ({}, {"x-api-key": ""}, {"x-api-key": "wrong"}):
        resp = await _create(client, bad)
        assert (resp.status_code, _error(resp)[0]) == (401, "authentication_error")


async def test_the_keys_limits_and_usage_apply(app, client, admin_headers):
    created = await client.post(
        "/admin/keys",
        headers=admin_headers,
        json={
            "name": "limited",
            "allowed_models": ["fake-model"],
            "max_tokens": 64,
            "token_quota": 3,
        },
    )
    headers = {"x-api-key": created.json()["api_key"]}

    refused = await _create(client, headers, model="other")
    assert (refused.status_code, _error(refused)[0]) == (403, "permission_error")

    assert (await _create(client, headers, max_tokens=5000)).status_code == 200
    assert app.state.backend.calls[-1]["max_tokens"] == 64
    used = (await client.get("/v1/usage", headers=headers)).json()
    assert (used["request_count"], used["prompt_tokens"], used["completion_tokens"]) == (1, 1, 2)

    over = await _create(client, headers)
    assert (over.status_code, _error(over)[0]) == (429, "rate_limit_error")


async def test_a_backend_failure_has_anthropics_error(app, client, headers):
    async def chat(_request):
        raise httpx.ConnectError("refused")

    app.state.backend.chat = chat
    resp = await _create(client, headers)

    assert resp.status_code == 502
    kind, message = _error(resp)
    assert kind == "api_error"
    assert "Could not reach the inference backend" in message


async def test_a_full_queue_is_anthropics_overloaded_error(app, client, headers, monkeypatch):
    async def busy(*_args):
        raise ServiceBusyError("The queue is full.", code="queue_full", retry_after=2)

    monkeypatch.setattr("localgate.api.chat.call_with_failover", busy)
    resp = await _create(client, headers)

    assert (resp.status_code, resp.headers["retry-after"]) == (503, "2")
    assert _error(resp) == ("overloaded_error", "The queue is full.")


async def test_a_session_id_keeps_the_conversation(client, headers, auth_headers):
    assert (await _create(client, {**headers, "X-Session-ID": "s1"})).status_code == 200

    stored = (await client.get("/v1/conversations/s1", headers=auth_headers)).json()
    assert [(m["role"], m["content"]) for m in stored["messages"]] == [
        ("user", "Hello"),
        ("assistant", "Echo: Hello"),
    ]


WORDS = [{"choices": [{"index": 0, "delta": {"content": word}}]} for word in ("Once ", "upon")]


async def _events(client, headers, **body):
    resp = await _create(client, headers, stream=True, **body)
    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = []
    for frame in resp.text.removesuffix("\n\n").split("\n\n"):
        name, data = frame.split("\n")
        events.append(json.loads(data.removeprefix("data: ")))
        assert name == f"event: {events[-1]['type']}"
    return events


def _streams(backend, chunks, error=None):
    """Make ``backend`` stream ``chunks``, then raise ``error`` if there is one."""

    async def chat_stream(_request):
        for chunk in chunks:
            yield chunk
        if error is not None:
            raise error

    backend.chat_stream = chat_stream


async def test_a_stream_has_anthropics_events(app, client, headers):
    usage = {"prompt_tokens": 1234, "completion_tokens": 56}
    _streams(app.state.backend, [*WORDS, {"choices": [], "usage": usage}])

    start, *events = await _events(client, headers)

    message = start["message"]
    assert message.pop("id").startswith("msg_")
    counts = {"cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
    assert start == {
        "type": "message_start",
        "message": {
            "type": "message",
            "role": "assistant",
            "model": "fake-model",
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 0, **counts},
        },
    }
    assert events == [
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
        *(
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": text},
            }
            for text in ("Once ", "upon")
        ),
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"input_tokens": 1234, "output_tokens": 56, **counts},
        },
        {"type": "message_stop"},
    ]


async def test_a_cut_off_stream_says_so(app, client, headers):
    cut = {"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]}
    _streams(app.state.backend, [*WORDS, cut])  # no usage: the counts are localgate's own

    [end] = [e for e in await _events(client, headers) if e["type"] == "message_delta"]

    assert end["delta"]["stop_reason"] == "max_tokens"
    assert (end["usage"]["input_tokens"], end["usage"]["output_tokens"]) == (1, 2)


@pytest.mark.parametrize(
    ("chunks", "error"),
    [
        (WORDS, httpx.ReadError("connection reset")),
        ([*WORDS, {"error": {"message": "out of memory"}}], None),
        ([*WORDS, {"error": "out of memory"}], None),
    ],
)
async def test_a_backend_error_midway_is_the_last_event(app, client, headers, chunks, error):
    _streams(app.state.backend, chunks, error)

    events = await _events(client, headers)

    assert [e["type"] for e in events[2:]] == ["content_block_delta"] * 2 + ["error"]
    assert events[-1]["error"]["type"] == "api_error"
    assert ("ReadError" if error else "out of memory") in events[-1]["error"]["message"]
    assert app.state.scheduler.active == 0


async def test_a_stream_forwards_top_k_and_stop_sequences(app, client, headers):
    seen: list[dict] = []

    async def chat_stream(req):
        seen.append(req)
        for chunk in WORDS:
            yield chunk

    app.state.backend.chat_stream = chat_stream
    events = await _events(client, headers, top_k=25, stop_sequences=["###"])

    assert events[-1]["type"] == "message_stop"
    assert (seen[-1]["top_k"], seen[-1]["stop"]) == (25, ["###"])
    assert "stop_sequences" not in seen[-1]


async def test_a_stream_counts_towards_the_keys_quota(client, admin_headers):
    created = await client.post(
        "/admin/keys", headers=admin_headers, json={"name": "limited", "token_quota": 1}
    )
    headers = {"x-api-key": created.json()["api_key"]}
    assert (await _events(client, headers))[-1]["type"] == "message_stop"

    over = await _create(client, headers, stream=True)
    assert (over.status_code, _error(over)[0]) == (429, "rate_limit_error")


async def _count(client, headers, **body):
    """As the SDK asks: without `max_tokens`."""
    asked = {"model": "fake-model", "messages": HELLO["messages"], **body}
    return await client.post("/v1/messages/count_tokens", headers=headers, json=asked)


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"system": "Answer in one sentence, please."},
        {
            "system": [{"type": "text", "text": "Be brief."}, {"type": "text", "text": "Be kind."}],
            "messages": [
                {"role": "user", "content": "Why is the sky blue?"},
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "Rayleigh scattering."}],
                },
                {"role": "user", "content": "And at night?"},
            ],
        },
    ],
)
async def test_the_token_count_is_that_of_message_start(client, headers, body):
    resp = await _count(client, headers, **body)
    assert resp.status_code == 200, resp.text

    start = (await _events(client, headers, **body))[0]
    assert resp.json() == {"input_tokens": start["message"]["usage"]["input_tokens"]}
    assert resp.json()["input_tokens"] > 0


async def test_the_tools_and_their_calls_are_in_the_token_count(client, headers):
    async def count(**body):
        counted = (await _count(client, headers, **body)).json()["input_tokens"]
        start = (await _events(client, headers, **body))[0]
        assert counted == start["message"]["usage"]["input_tokens"]
        return counted

    call = {"type": "tool_use", "id": "call_1", "name": "get_weather", "input": {"city": "Brno"}}
    result = {"type": "tool_result", "tool_use_id": "call_1", "content": "18 °C"}
    text = await count()
    tools = await count(tools=[WEATHER])
    called = [*HELLO["messages"], {"role": "assistant", "content": [call]}]

    assert text < tools
    assert await count(tools=[WEATHER], tool_choice={"type": "none"}) == text
    with_call = await count(messages=called)
    assert text < with_call < await count(messages=[*called, {"role": "user", "content": [result]}])


async def test_counting_tokens_runs_nothing_and_uses_no_tokens(app, client, headers):
    assert (await _count(client, headers)).status_code == 200

    assert app.state.backend.calls == []
    used = (await client.get("/v1/usage", headers=headers)).json()
    assert (used["request_count"], used["prompt_tokens"]) == (0, 0)


async def test_counting_tokens_checks_the_key_and_its_request_limit(client, admin_headers):
    assert (await _count(client, {})).status_code == 401
    made = await client.post(
        "/admin/keys",
        headers=admin_headers,
        json={"name": "limited", "rate_limit_per_min": 2, "allowed_models": ["fake-model"]},
    )
    headers = {"x-api-key": made.json()["api_key"]}

    refused = await _count(client, headers, model="other")
    assert (refused.status_code, _error(refused)[0]) == (403, "permission_error")
    assert (await _count(client, headers)).status_code == 200
    over = await _count(client, headers)
    assert (over.status_code, _error(over)[0]) == (429, "rate_limit_error")


@pytest.mark.parametrize(
    ("sent", "status", "named"),
    [
        ({"tools": [{"name": "search"}]}, 400, "`tools[0].input_schema`"),
        ({"thinking": {"type": "enabled"}}, 400, "`thinking`"),
        ({"messages": [{"role": "user", "content": [{"type": "image"}]}]}, 400, "'image'"),
        ({"messages": []}, 422, "messages"),
    ],
)
async def test_what_cannot_be_counted_has_anthropics_error(client, headers, sent, status, named):
    resp = await _count(client, headers, **sent)

    assert resp.status_code == status
    kind, message = _error(resp)
    assert kind == "invalid_request_error"
    assert named in message


WEATHER = {
    "name": "get_weather",
    "description": "The weather in a city.",
    "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
}


def _call(name, arguments, **fields):
    return {"type": "function", "function": {"name": name, "arguments": arguments}, **fields}


def _replies(backend, message, finish_reason="tool_calls"):
    """Make ``backend`` answer with ``message`` and note the request as the fake does."""

    async def chat(request):
        backend.calls.append(request)
        return {"choices": [{"message": message, "finish_reason": finish_reason}]}

    backend.chat = chat


@pytest.mark.parametrize("finish_reason", ["tool_calls", "stop"])
async def test_a_tool_call_becomes_a_tool_use_block(app, client, headers, finish_reason):
    calls = [_call("get_weather", '{"city": "Brno"}', id="call_1"), _call("now", "")]
    _replies(app.state.backend, {"content": None, "tool_calls": calls}, finish_reason)
    tools = [WEATHER, {"type": "custom", "name": "now", "input_schema": {}, "cache_control": {}}]

    body = (await _create(client, headers, tools=tools)).json()

    [weather, now] = body["content"]
    assert weather == {
        "type": "tool_use",
        "id": "call_1",
        "name": "get_weather",
        "input": {"city": "Brno"},
    }
    assert (now["name"], now["input"]) == ("now", {})
    assert now["id"]
    assert body["stop_reason"] == "tool_use"
    sent = app.state.backend.calls[-1]
    assert sent["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "The weather in a city.",
                "parameters": WEATHER["input_schema"],
            },
        },
        {"type": "function", "function": {"name": "now", "parameters": {}}},
    ]
    assert "tool_choice" not in sent


async def test_text_before_a_tool_call_is_kept(app, client, headers):
    call = _call("get_weather", "{}", id="call_1")
    _replies(app.state.backend, {"content": "Let me look.", "tool_calls": [call]})

    content = (await _create(client, headers, tools=[WEATHER])).json()["content"]

    assert [block["type"] for block in content] == ["text", "tool_use"]
    assert content[0]["text"] == "Let me look."


async def test_tool_results_follow_the_calls_in_the_chat(app, client, headers):
    def result(call_id, **fields):
        return {"type": "tool_result", "tool_use_id": call_id, **fields}

    uses = [
        {"type": "tool_use", "id": f"call_{i}", "name": "get_weather", "input": {"city": city}}
        for i, city in enumerate(("Brno", "Zürich", "Oslo"))
    ]
    resp = await _create(
        client,
        headers,
        tools=[WEATHER],
        messages=[
            {"role": "user", "content": "Where is it warmest?"},
            {"role": "assistant", "content": [{"type": "text", "text": "I'll look."}, *uses]},
            {
                "role": "user",
                "content": [
                    result("call_0", content="18 °C"),
                    result("call_1", content=[{"type": "text", "text": "timeout"}], is_error=True),
                    result("call_2"),
                    {"type": "text", "text": "Be brief."},
                ],
            },
        ],
    )

    assert resp.status_code == 200, resp.text
    sent = app.state.backend.calls[-1]["messages"]
    assert [m["role"] for m in sent] == ["user", "assistant", "tool", "tool", "tool", "user"]
    assert sent[1]["content"] == "I'll look."
    assert [call["id"] for call in sent[1]["tool_calls"]] == ["call_0", "call_1", "call_2"]
    function = sent[1]["tool_calls"][1]["function"]
    assert (function["name"], json.loads(function["arguments"])) == (
        "get_weather",
        {"city": "Zürich"},
    )
    assert [(m["tool_call_id"], m["content"]) for m in sent[2:5]] == [
        ("call_0", "18 °C"),
        ("call_1", "Error: timeout"),
        ("call_2", ""),
    ]
    assert sent[5]["content"] == "Be brief."


@pytest.mark.parametrize(
    ("choice", "sent"),
    [
        ({"type": "auto"}, {}),
        ({"type": "any"}, {"tool_choice": "required"}),
        (
            {"type": "tool", "name": "get_weather", "disable_parallel_tool_use": True},
            {
                "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
                "parallel_tool_calls": False,
            },
        ),
        ({"type": "none"}, None),  # no tools either
    ],
)
async def test_tool_choice_reaches_the_backend(app, client, headers, choice, sent):
    resp = await _create(client, headers, tools=[WEATHER], tool_choice=choice)

    assert resp.status_code == 200, resp.text
    call = app.state.backend.calls[-1]
    assert ("tools" in call) is (sent is not None)
    found = {k: call[k] for k in ("tool_choice", "parallel_tool_calls") if k in call}
    assert found == (sent or {})


@pytest.mark.parametrize(
    "bad",
    [
        {"tools": [WEATHER], "tool_choice": {"type": "tool", "name": "other"}},
        {"tools": [WEATHER], "tool_choice": {"type": "required"}},
        {"tool_choice": {"type": "any"}},
        {"tools": [{"name": "add"}]},
        {"tools": [{"input_schema": {}}]},
    ],
)
async def test_tools_that_cannot_work_are_a_400(app, client, headers, bad):
    resp = await _create(client, headers, **bad)

    assert resp.status_code == 400, resp.text
    assert _error(resp)[0] == "invalid_request_error"
    assert app.state.backend.calls == []


@pytest.mark.parametrize("arguments", ['{"city": "Br', "[]", "Brno"])
async def test_a_call_nobody_can_read_is_an_error(app, client, headers, arguments):
    _replies(app.state.backend, {"tool_calls": [_call("get_weather", arguments, id="call_1")]})

    resp = await _create(client, headers, tools=[WEATHER])

    assert resp.status_code == 502
    kind, message = _error(resp)
    assert kind == "api_error"
    assert "get_weather" in message


async def test_a_call_cut_off_by_the_token_limit_is_left_out(app, client, headers):
    calls = [_call("now", "{}", id="call_1"), _call("get_weather", '{"city": "Br', id="call_2")]
    _replies(app.state.backend, {"content": "", "tool_calls": calls}, "length")

    body = (await _create(client, headers, tools=[WEATHER])).json()

    assert [block["id"] for block in body["content"]] == ["call_1"]
    assert body["stop_reason"] == "max_tokens"


def _piece(finish_reason=None, **delta):
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]}


def _blocks(events):
    """The content blocks, put together as a client does, in the order of their events."""
    blocks = []
    for event in events:
        if event["type"] == "content_block_start":
            assert event["index"] == len(blocks)
            blocks.append({**event["content_block"], "pieces": ""})
        elif event["type"] == "content_block_delta":
            assert event["index"] == len(blocks) - 1  # no block is open beside another
            assert "stopped" not in blocks[-1]
            delta = event["delta"]
            blocks[-1]["pieces"] += delta.get("text") or delta.get("partial_json")
        elif event["type"] == "content_block_stop":
            assert event["index"] == len(blocks) - 1
            blocks[-1]["stopped"] = True
    return blocks


async def test_a_streamed_tool_call_has_anthropics_events(app, client, headers):
    def more(index, arguments, **fields):
        return {"index": index, "function": {"arguments": arguments}, **fields}

    _streams(
        app.state.backend,
        [
            _piece(role="assistant", content=""),
            _piece(content="Let me look."),
            _piece(tool_calls=[_call("get_weather", "", index=0, id="call_1")]),
            _piece(tool_calls=[more(0, '{"city": ')]),
            _piece(tool_calls=[more(0, '"Brno"}', id="call_1")]),
            _piece(tool_calls=[_call("now", "", index=1, id="call_2")]),
            # As Ollama sends them, whole and several at once.
            _piece(
                tool_calls=[
                    _call("get_weather", '{"city": "Oslo"}', index=2, id="call_3"),
                    _call("now", "{}", index=3, id="call_4"),
                ]
            ),
            _piece("tool_calls"),
        ],
    )

    events = await _events(client, headers, tools=[WEATHER])

    assert [
        (b["type"], b.get("id"), b.get("name"), b.get("input"), b["pieces"], b["stopped"])
        for b in _blocks(events)
    ] == [
        ("text", None, None, None, "Let me look.", True),
        ("tool_use", "call_1", "get_weather", {}, '{"city": "Brno"}', True),
        ("tool_use", "call_2", "now", {}, "", True),
        ("tool_use", "call_3", "get_weather", {}, '{"city": "Oslo"}', True),
        ("tool_use", "call_4", "now", {}, "{}", True),
    ]
    assert events[-2]["delta"]["stop_reason"] == "tool_use"
    assert events[-1]["type"] == "message_stop"


async def test_a_streamed_tool_call_alone_has_no_text_block(app, client, headers):
    calls = [_call("now", "{}", index=0, id="call_1")]
    _streams(app.state.backend, [_piece("tool_calls", tool_calls=calls)])

    assert [b["type"] for b in _blocks(await _events(client, headers))] == ["tool_use"]


async def test_an_empty_stream_has_an_empty_text_block(app, client, headers):
    _streams(app.state.backend, [_piece("stop")])

    events = await _events(client, headers)

    assert _blocks(events) == [{"type": "text", "text": "", "pieces": "", "stopped": True}]
    assert events[-2]["delta"]["stop_reason"] == "end_turn"


@pytest.mark.parametrize(
    "calls",
    [
        [_call("get_weather", '{"city": "Br', index=0, id="call_1")],
        [  # the second call begins before the first is whole
            _call("get_weather", '{"city": ', index=0, id="call_1"),
            _call("now", "{}", index=1, id="call_2"),
        ],
        [{"index": 0, "function": {"arguments": "{}"}}],
    ],
)
async def test_a_streamed_call_nobody_can_read_ends_in_an_error(app, client, headers, calls):
    _streams(app.state.backend, [_piece(tool_calls=calls), _piece("tool_calls")])

    events = await _events(client, headers)

    assert events[-1]["type"] == "error"
    assert events[-1]["error"]["type"] == "api_error"
    assert "message_stop" not in [e["type"] for e in events]
    assert app.state.scheduler.active == 0


async def test_a_streamed_call_cut_off_by_the_token_limit_says_so(app, client, headers):
    calls = [_call("get_weather", '{"city": "Br', index=0, id="call_1")]
    _streams(app.state.backend, [_piece(tool_calls=calls), _piece("length")])

    events = await _events(client, headers)

    assert events[-2]["delta"]["stop_reason"] == "max_tokens"
    assert events[-1]["type"] == "message_stop"
