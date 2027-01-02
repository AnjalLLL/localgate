"""``/v1/completions`` answered as one JSON body. Streaming is in test_stream_completions.py."""

import pytest


@pytest.mark.parametrize(
    ("sent", "returned"),
    [
        ({"finish_reason": "length"}, "length"),
        ({"finish_reason": None}, "stop"),
        ({}, "stop"),
    ],
)
async def test_the_backends_finish_reason_is_returned(app, client, auth_headers, sent, returned):
    """Without it, a client can't tell that max_tokens cut the text off."""

    async def chat(request):
        return {"choices": [{"index": 0, "message": {"content": "Once upon"}, **sent}]}

    app.state.backend.chat = chat
    resp = await client.post(
        "/v1/completions",
        headers=auth_headers,
        json={"model": "fake-model", "prompt": "tell me a story", "max_tokens": 2},
    )

    assert resp.status_code == 200
    [choice] = resp.json()["choices"]
    assert choice == {"index": 0, "text": "Once upon", "finish_reason": returned}


@pytest.mark.parametrize(
    ("extra", "field"),
    [
        ({"n": 3}, "n"),
        ({"echo": True}, "echo"),
        ({"best_of": 2}, "best_of"),
        ({"logprobs": 0}, "logprobs"),
        ({"logprobs": 2}, "logprobs"),
        ({"logprobs": 0.5}, "logprobs"),
        ({"suffix": "world"}, "suffix"),
    ],
)
async def test_unsupported_parameters_are_refused(app, client, auth_headers, extra, field):
    response = await client.post(
        "/v1/completions",
        headers=auth_headers,
        json={"prompt": "hello", **extra},
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "unsupported_parameter"
    assert field in response.json()["error"]["message"]
    assert app.state.backend.calls == []


@pytest.mark.parametrize(
    "unused",
    [
        {"n": 1, "echo": False, "best_of": 1, "suffix": ""},
        {"n": None, "echo": None, "best_of": None, "logprobs": None, "suffix": None},
    ],
)
async def test_noop_parameters_are_accepted(app, client, auth_headers, unused):
    response = await client.post(
        "/v1/completions", headers=auth_headers, json={"prompt": "hello", **unused}
    )
    assert response.status_code == 200
    assert unused.keys().isdisjoint(app.state.backend.calls[-1])
