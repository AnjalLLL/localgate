"""``/v1/responses``: a text request answered through the chat route."""

import json

import httpx
import pytest

HELLO = {"model": "fake-model", "input": "Hello"}
WORDS = [{"choices": [{"index": 0, "delta": {"content": word}}]} for word in ("Once ", "upon")]


async def _respond(client, headers, **body):
    return await client.post("/v1/responses", headers=headers, json={**HELLO, **body})


async def test_a_string_input_gets_a_text_reply(client, auth_headers):
    resp = await _respond(client, auth_headers)

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert (body["object"], body["status"], body["model"]) == (
        "response",
        "completed",
        "fake-model",
    )
    [message] = body["output"]
    assert (message["type"], message["role"]) == ("message", "assistant")
    assert message["content"] == [{"type": "output_text", "text": "Echo: Hello", "annotations": []}]
    usage = body["usage"]
    assert (usage["input_tokens"], usage["output_tokens"], usage["total_tokens"]) == (1, 2, 3)


async def test_the_request_reaches_the_backend_as_a_chat(app, client, auth_headers):
    first = (await _respond(client, auth_headers)).json()
    resp = await _respond(
        client,
        auth_headers,
        instructions="Be brief.",
        input=[
            {"role": "developer", "content": "Answer in French."},
            {"role": "user", "content": "Hello"},
            *first["output"],  # a client keeps the conversation by sending the reply back
            {
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "And"},
                    {"type": "input_text", "text": "now?"},
                ],
            },
        ],
        max_output_tokens=50,
        temperature=0.5,
    )

    assert resp.status_code == 200, resp.text
    call = app.state.backend.calls[-1]
    assert call["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "system", "content": "Answer in French."},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Echo: Hello"},
        {"role": "user", "content": "And now?"},
    ]
    assert (call["max_tokens"], call["temperature"]) == (50, 0.5)


@pytest.mark.parametrize(
    ("finish_reason", "status", "details"),
    [
        ("stop", "completed", None),
        (None, "completed", None),
        ("length", "incomplete", {"reason": "max_output_tokens"}),
    ],
)
async def test_a_cut_off_reply_is_incomplete(
    app, client, auth_headers, finish_reason, status, details
):
    async def chat(request):  # no usage either: the counts are then localgate's own
        return {"choices": [{"message": {"content": "Once upon"}, "finish_reason": finish_reason}]}

    app.state.backend.chat = chat
    body = (await _respond(client, auth_headers, max_output_tokens=2)).json()

    assert (body["status"], body["incomplete_details"]) == (status, details)
    assert body["output"][0]["status"] == status
    assert body["usage"]["input_tokens"] > 0
    assert body["usage"]["output_tokens"] == 2


@pytest.mark.parametrize(
    ("sent", "named"),
    [
        ({"store": True}, "`store`"),
        ({"tools": [{"type": "web_search"}]}, "`tools`"),
        ({"previous_response_id": "resp_1"}, "`previous_response_id`"),
        ({"truncation": "auto"}, "`truncation`"),
        ({"tool_choice": "required"}, "`tool_choice`"),
        ({"parallel_tool_calls": 1}, "`parallel_tool_calls`"),
        ({"service_tier": "priority"}, "`service_tier`"),
        ({"text": {"format": {"type": "json_object"}}}, "`text`"),
        ({"text": {"format": {"type": "text"}, "verbosity": "low"}}, "`text`"),
        ({"input": [{"type": "function_call_output", "output": "4"}]}, "'function_call_output'"),
        (
            {"input": [{"role": "user", "content": [{"type": "input_file", "file_id": "f1"}]}]},
            "'input_file'",
        ),
    ],
)
async def test_what_is_not_supported_is_refused_by_name(app, client, auth_headers, sent, named):
    resp = await _respond(client, auth_headers, **sent)

    assert resp.status_code == 400, resp.text
    error = resp.json()["error"]
    assert error["code"] == "unsupported_parameter"
    assert named in error["message"]
    assert app.state.backend.calls == []


async def test_empty_values_count_as_not_sent(client, auth_headers):
    unused = {"stream": False, "store": False, "tools": [], "metadata": {}, "reasoning": None}
    resp = await _respond(client, auth_headers, **unused)

    assert resp.status_code == 200, resp.text


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [{"content": "Hello"}],
        [{"role": "tool", "content": "Hello"}],
        [{"role": "user"}],
        [{"role": "user", "content": [{"type": "input_text"}]}],
        [{"role": ["user"], "content": "Hello"}],
    ],
)
async def test_a_malformed_input_is_a_400(client, auth_headers, bad):
    resp = await _respond(client, auth_headers, input=bad)

    assert resp.status_code == 400, resp.text
    assert "`input" in resp.json()["error"]["message"]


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
    headers = {"Authorization": f"Bearer {created.json()['api_key']}"}

    refused = await _respond(client, headers, model="other")
    assert refused.json()["error"]["code"] == "model_not_allowed"

    assert (await _respond(client, headers, max_output_tokens=5000)).status_code == 200
    assert app.state.backend.calls[-1]["max_tokens"] == 64
    used = (await client.get("/v1/usage", headers=headers)).json()
    assert (used["request_count"], used["prompt_tokens"], used["completion_tokens"]) == (1, 1, 2)

    over = await _respond(client, headers)
    assert (over.status_code, over.json()["error"]["code"]) == (429, "quota_exceeded")


async def test_a_session_id_keeps_the_conversation(client, auth_headers):
    headers = {**auth_headers, "X-Session-ID": "from-responses"}
    assert (await _respond(client, headers)).status_code == 200

    stored = (await client.get("/v1/conversations/from-responses", headers=auth_headers)).json()
    assert [(m["role"], m["content"]) for m in stored["messages"]] == [
        ("user", "Hello"),
        ("assistant", "Echo: Hello"),
    ]


async def _events(client, headers, **body):
    resp = await _respond(client, headers, stream=True, **body)
    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = []
    for frame in resp.text.removesuffix("\n\n").split("\n\n"):
        name, data = frame.split("\n")
        events.append(json.loads(data.removeprefix("data: ")))
        assert name == f"event: {events[-1]['type']}"
    assert [event["sequence_number"] for event in events] == list(range(len(events)))
    return events


def _streams(backend, chunks, error=None):
    """Make ``backend`` stream ``chunks``, then raise ``error`` if there is one."""

    async def chat_stream(_request):
        for chunk in chunks:
            yield chunk
        if error is not None:
            raise error

    backend.chat_stream = chat_stream


async def test_a_stream_ends_with_the_reply_it_built_up(app, client, auth_headers):
    usage = {"prompt_tokens": 1234, "completion_tokens": 56}
    _streams(app.state.backend, [*WORDS, {"choices": [], "usage": usage}])

    events = await _events(client, auth_headers, instructions="Be brief.")

    assert [event["type"] for event in events] == [
        "response.created",
        "response.in_progress",
        "response.output_item.added",
        "response.content_part.added",
        "response.output_text.delta",
        "response.output_text.delta",
        "response.output_text.done",
        "response.content_part.done",
        "response.output_item.done",
        "response.completed",
    ]
    first, last = events[0]["response"], events[-1]["response"]
    assert (first["status"], first["output"], first["usage"]) == ("in_progress", [], None)
    [message] = last["output"]
    assert last == {**first, "status": "completed", "output": [message], "usage": last["usage"]}
    assert message["content"][0]["text"] == "Once upon"
    assert (last["usage"]["input_tokens"], last["usage"]["output_tokens"]) == (1234, 56)

    assert [event["delta"] for event in events[4:6]] == ["Once ", "upon"]
    assert events[6]["text"] == "Once upon"
    assert events[7]["part"] == message["content"][0]
    assert events[8]["item"] == message
    assert {event["item_id"] for event in events if "item_id" in event} == {message["id"]}


async def test_a_cut_off_stream_is_incomplete(app, client, auth_headers):
    cut = {"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]}
    _streams(app.state.backend, [*WORDS, cut])  # no usage: the counts are localgate's own

    last = (await _events(client, auth_headers))[-1]

    assert last["type"] == "response.incomplete"
    assert last["response"]["status"] == last["response"]["output"][0]["status"] == "incomplete"
    assert last["response"]["incomplete_details"] == {"reason": "max_output_tokens"}
    assert last["response"]["usage"]["output_tokens"] == 2


@pytest.mark.parametrize(
    ("chunks", "error"),
    [
        (WORDS, httpx.ReadError("connection reset")),
        ([*WORDS, {"error": {"message": "out of memory"}}], None),
        ([*WORDS, {"error": "out of memory"}], None),
    ],
)
async def test_a_backend_error_midway_ends_the_stream_as_failed(
    app, client, auth_headers, chunks, error
):
    _streams(app.state.backend, chunks, error)

    events = await _events(client, auth_headers)

    assert [e["type"] for e in events[4:]] == ["response.output_text.delta"] * 2 + [
        "response.failed"
    ]
    failed = events[-1]["response"]
    assert (failed["status"], failed["error"]["code"]) == ("failed", "server_error")
    assert ("ReadError" if error else "out of memory") in failed["error"]["message"]
    assert failed["output"][0]["content"][0]["text"] == "Once upon"
    assert app.state.scheduler.active == 0


async def test_a_repeated_stream_comes_from_the_cache(app, client, auth_headers):
    app.state.settings.memory_enabled = False
    app.state.settings.cache_enabled = True

    first, again = [(await _events(client, auth_headers))[-1]["response"] for _ in range(2)]

    assert app.state.cache.stats()["hits"] == 1
    assert again["output"][0]["content"] == first["output"][0]["content"]
    assert again["usage"] == first["usage"]


async def test_a_stream_over_the_quota_is_refused_before_it_starts(client, admin_headers):
    created = await client.post(
        "/admin/keys", headers=admin_headers, json={"name": "limited", "token_quota": 1}
    )
    headers = {"Authorization": f"Bearer {created.json()['api_key']}"}
    assert (await _events(client, headers))[-1]["type"] == "response.completed"

    over = await _respond(client, headers, stream=True)
    assert (over.status_code, over.json()["error"]["code"]) == (429, "quota_exceeded")


async def test_top_p_and_plain_text_format_reach_chat(app, client, auth_headers):
    response = await _respond(client, auth_headers, top_p=0.7, text={"format": {"type": "text"}})
    assert response.status_code == 200, response.text
    assert response.json()["top_p"] == 0.7
    assert app.state.backend.calls[-1]["top_p"] == 0.7
    assert "text" not in app.state.backend.calls[-1]


@pytest.mark.parametrize("value", [0, -0.5, 1.1])
async def test_invalid_top_p_is_refused(app, client, auth_headers, value):
    response = await _respond(client, auth_headers, top_p=value)
    assert response.status_code == 422
    assert "top_p" in response.json()["error"]["message"]
    assert app.state.backend.calls == []


@pytest.mark.parametrize("tool_choice", ["auto", "none"])
async def test_noop_defaults_and_ignored_fields_are_accepted(
    app, client, auth_headers, tool_choice
):
    meta = {"trace_id": "abc", "step": 2}
    extras = {
        "truncation": "disabled",
        "tool_choice": tool_choice,
        "parallel_tool_calls": True,
        "service_tier": "auto",
        "metadata": meta,
        "user": "u-1",
        "prompt_cache_key": "cache-k",
        "safety_identifier": "safe-1",
    }
    resp = await _respond(client, auth_headers, **extras)
    assert resp.status_code == 200, resp.text
    assert resp.json()["metadata"] == meta
    call = app.state.backend.calls[-1]
    for field in extras:
        assert field not in call

    # Same fields work with streaming and echo metadata on created and completed events.
    _streams(app.state.backend, [*WORDS])
    events = await _events(client, auth_headers, **extras)
    assert events[0]["response"]["metadata"] == meta
    assert events[-1]["response"]["metadata"] == meta


async def test_input_images_work_and_preserve_order(app, client, auth_headers):
    data_uri = "data:image/png;base64,iVBORw0KGgo="
    payload = [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Before"},
                {"type": "input_image", "image_url": data_uri, "detail": "high", "file_id": None},
                {"type": "input_text", "text": "After"},
            ],
        }
    ]
    expected_parts = [
        {"type": "text", "text": "Before"},
        {"type": "image_url", "image_url": {"url": data_uri, "detail": "high"}},
        {"type": "text", "text": "After"},
    ]

    resp = await _respond(client, auth_headers, input=payload)
    assert resp.status_code == 200, resp.text
    assert app.state.backend.calls[-1]["messages"] == [{"role": "user", "content": expected_parts}]

    _streams(app.state.backend, [*WORDS])
    events = await _events(client, auth_headers, input=payload)
    assert events[-1]["type"] == "response.completed"
    assert app.state.backend.calls[-1]["messages"] == [{"role": "user", "content": expected_parts}]


async def test_text_only_input_list_stays_plain_string(app, client, auth_headers):
    resp = await _respond(
        client,
        auth_headers,
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "One"},
                    {"type": "input_text", "text": "two"},
                ],
            }
        ],
    )
    assert resp.status_code == 200, resp.text
    assert app.state.backend.calls[-1]["messages"] == [{"role": "user", "content": "One two"}]


@pytest.mark.parametrize(
    ("part", "expected_code", "expected_text"),
    [
        (
            {"type": "input_image", "file_id": "file_123"},
            "unsupported_parameter",
            "file storage",
        ),
        (
            {"type": "input_image"},
            None,
            "image_url",
        ),
        (
            {"type": "input_image", "image_url": "   "},
            None,
            "image_url",
        ),
        (
            {"type": "input_image", "image_url": "data:image/png;base64,AAA", "detail": 123},
            None,
            "detail",
        ),
    ],
)
async def test_input_image_validation_errors(
    app, client, auth_headers, part, expected_code, expected_text
):
    resp = await _respond(client, auth_headers, input=[{"role": "user", "content": [part]}])
    assert resp.status_code == 400, resp.text
    error = resp.json()["error"]
    assert error["code"] == expected_code
    assert expected_text in error["message"]
    assert app.state.backend.calls == []


@pytest.mark.parametrize("stream", [False, True])
async def test_input_image_remote_url_on_ollama_returns_400_before_streaming(
    app, client, auth_headers, monkeypatch, stream
):
    from localgate.backends.ollama import OllamaBackend

    backend = OllamaBackend("http://test")
    monkeypatch.setattr(app.state.pool.primary, "backend", backend)

    async def unexpected_request(*args, **kwargs):
        pytest.fail("Rejected images must not reach Ollama")

    monkeypatch.setattr(backend._client, "send", unexpected_request)
    try:
        resp = await client.post(
            "/v1/responses",
            headers=auth_headers,
            json={
                "model": "m",
                "input": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_image", "image_url": "https://example.org/photo.png"}
                        ],
                    }
                ],
                "stream": stream,
            },
        )
    finally:
        await backend.aclose()

    assert resp.status_code == 400, resp.text
    assert resp.json()["error"]["code"] == "invalid_image_url"
