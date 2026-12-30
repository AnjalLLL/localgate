"""``/v1/responses``: a text request answered through the chat route."""

import pytest

HELLO = {"model": "fake-model", "input": "Hello"}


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
        ({"stream": True}, "`stream`"),
        ({"store": True}, "`store`"),
        ({"tools": [{"type": "web_search"}]}, "`tools`"),
        ({"previous_response_id": "resp_1"}, "`previous_response_id`"),
        ({"text": {"format": {"type": "json_object"}}}, "`text`"),
        ({"top_p": 0}, "`top_p`"),
        ({"input": [{"type": "function_call_output", "output": "4"}]}, "'function_call_output'"),
        (
            {"input": [{"role": "user", "content": [{"type": "input_image", "image_url": "x"}]}]},
            "'input_image'",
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
