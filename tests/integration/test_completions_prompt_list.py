"""A list of prompts on ``/v1/completions``: one backend request and one choice each."""

import httpx
import pytest
from sqlalchemy import select

from localgate.db.models import UsageRecord


def _answers(app, fail_on=None):
    """Make the backend answer in capitals, or fail on one prompt. Returns the slots in
    use during each call."""
    backend = app.state.backend
    slots = []

    async def chat(request):
        backend.calls.append(request)
        slots.append(app.state.scheduler.active)
        [message] = request["messages"]
        if message["content"] == fail_on:
            raise httpx.ReadError("connection reset")
        return {
            "choices": [{"index": 0, "message": {"content": message["content"].upper()}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
        }

    backend.chat = chat
    return slots


async def _complete(client, headers, prompt, **extra):
    body = {"model": "fake-model", "prompt": prompt, **extra}
    return await client.post("/v1/completions", headers=headers, json=body)


async def _billed(app):
    async with app.state.session_factory() as session:
        rows = (await session.scalars(select(UsageRecord))).all()
        return [(r.prompt_tokens, r.completion_tokens) for r in rows]


async def test_each_prompt_gets_its_own_request_and_choice(app, client, auth_headers):
    _answers(app)

    resp = await _complete(client, auth_headers, ["france", "japan", "peru"], max_tokens=5)

    assert resp.status_code == 200
    body = resp.json()
    assert [(c["index"], c["text"]) for c in body["choices"]] == [
        (0, "FRANCE"),
        (1, "JAPAN"),
        (2, "PERU"),
    ]
    assert body["usage"] == {"prompt_tokens": 30, "completion_tokens": 9, "total_tokens": 39}
    assert await _billed(app) == [(30, 9)]

    calls = app.state.backend.calls
    assert [c["messages"] for c in calls] == [
        [{"role": "user", "content": p}] for p in ("france", "japan", "peru")
    ]
    assert {c["max_tokens"] for c in calls} == {5}


async def test_each_choice_has_its_own_finish_reason(app, client, auth_headers):
    sent = {"a": {"finish_reason": "length"}, "b": {}, "c": {"finish_reason": "content_filter"}}

    async def chat(request):
        content = request["messages"][0]["content"]
        return {"choices": [{"index": 0, "message": {"content": "hi"}, **sent[content]}]}

    app.state.backend.chat = chat

    resp = await _complete(client, auth_headers, ["a", "b", "c"])

    reasons = [c["finish_reason"] for c in resp.json()["choices"]]
    assert reasons == ["length", "stop", "content_filter"]


async def test_a_list_stays_within_the_keys_simultaneous_requests(app, client, admin_headers):
    app.state.scheduler.max_concurrent = 4
    slots = _answers(app)
    created = await client.post(
        "/admin/keys", headers=admin_headers, json={"name": "phone", "max_concurrent": 1}
    )

    resp = await _complete(
        client, {"Authorization": f"Bearer {created.json()['api_key']}"}, ["a", "b", "c"]
    )

    assert resp.status_code == 200
    assert slots == [1, 1, 1]
    assert app.state.scheduler.active == 0


async def test_when_a_prompt_fails_the_finished_ones_are_still_billed(app, client, auth_headers):
    _answers(app, fail_on="b")

    resp = await _complete(client, auth_headers, ["a", "b", "c"])

    assert resp.status_code == 502
    assert len(app.state.backend.calls) == 2  # "c" was never sent
    assert await _billed(app) == [(10, 3)]
    assert app.state.scheduler.active == 0


@pytest.mark.parametrize(
    ("prompt", "stream", "reason"),
    [(["a", "b"], True, "one prompt per request"), ([], False, "empty list")],
)
async def test_lists_that_cannot_be_answered_are_refused(
    app, client, auth_headers, prompt, stream, reason
):
    resp = await _complete(client, auth_headers, prompt, stream=stream)

    assert resp.status_code == 400
    assert resp.json()["error"]["type"] == "invalid_request_error"
    assert reason in resp.json()["error"]["message"]
    assert app.state.backend.calls == []


async def test_a_list_of_one_can_be_streamed(app, client, auth_headers):
    resp = await _complete(client, auth_headers, ["hello"], stream=True)

    assert resp.headers["content-type"].startswith("text/event-stream")
    assert app.state.backend.calls[-1]["messages"] == [{"role": "user", "content": "hello"}]


@pytest.mark.parametrize(
    ("prompt", "texts"),
    [
        ([15339, 1917], ["hello world"]),  # one list of ids is one prompt
        ([[15339], [1917]], ["hello", " world"]),  # a list of lists is several prompts
    ],
)
async def test_token_ids_are_decoded_into_prompts(app, client, auth_headers, prompt, texts):
    _answers(app)

    resp = await _complete(client, auth_headers, prompt)

    assert resp.status_code == 200
    assert [
        message["content"] for call in app.state.backend.calls for message in call["messages"]
    ] == texts
    assert [(c["index"], c["text"]) for c in resp.json()["choices"]] == [
        (i, text.upper()) for i, text in enumerate(texts)
    ]


@pytest.mark.parametrize("prompt", [[15339, 100256], [[15339], [-1]]])
async def test_an_unknown_token_id_in_a_prompt_is_a_400(
    app, client, auth_headers, admin_headers, api_key, prompt
):
    _answers(app)

    resp = await _complete(client, auth_headers, prompt)

    assert resp.status_code == 400
    assert resp.json()["error"]["type"] == "invalid_request_error"
    assert "cl100k_base" in resp.json()["error"]["message"]
    assert app.state.backend.calls == []
    usage = (await client.get(f"/admin/usage/{api_key[0]}", headers=admin_headers)).json()
    assert usage["request_count"] == 0
