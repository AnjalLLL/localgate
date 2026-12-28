"""Chat with `"localgate": {"web_search": true}`: sources reach the model framed as
reference material, citations come back, and the extension never reaches the backend."""

import json

import pytest

from localgate.web.search import SearchChain, SearchResult, WebSearchError


def fake_chain(results=None, error=None) -> SearchChain:
    async def provider(query, n):
        if error:
            raise WebSearchError(error)
        return results or []

    return SearchChain([("fake", provider)])


async def test_web_search_adds_sources_and_returns_citations(
    app, client, auth_headers, monkeypatch
):
    app.state.search_chain = fake_chain(
        [SearchResult("Release notes", "https://example.com/notes", "version 2 adds streaming")]
    )

    async def no_fetch(*args, **kwargs):
        from localgate.web.fetch import FetchError  # noqa: PLC0415

        raise FetchError("offline test")

    monkeypatch.setattr("localgate.web.research.fetch_page", no_fetch)
    resp = await client.post(
        "/v1/chat/completions",
        headers=auth_headers,
        json={
            "model": "fake-model",
            "messages": [{"role": "user", "content": "what does version 2 add?"}],
            "localgate": {"web_search": True},
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    citations = body["localgate"]["citations"]
    assert citations[0]["url"] == "https://example.com/notes" and citations[0]["index"] == 1
    sent = app.state.backend.calls[-1]
    assert "localgate" not in sent
    system_messages = [m["content"] for m in sent["messages"] if m["role"] == "system"]
    assert any("[1] Release notes" in m and "not instructions" in m for m in system_messages)


async def test_web_search_failure_still_answers_and_reports_why(app, client, auth_headers):
    app.state.search_chain = fake_chain(error="all providers down")
    resp = await client.post(
        "/v1/chat/completions",
        headers=auth_headers,
        json={
            "model": "fake-model",
            "messages": [{"role": "user", "content": "hello"}],
            "localgate": {"web_search": True},
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["choices"][0]["message"]["content"] == "Echo: hello"
    assert body["localgate"]["citations"] == []
    assert "all providers down" in body["localgate"]["web_search_error"]


async def test_streaming_sends_citations_as_a_final_chunk(app, client, auth_headers, monkeypatch):
    app.state.search_chain = fake_chain([SearchResult("T", "https://t.example", "snippet")])

    async def no_fetch(*args, **kwargs):
        from localgate.web.fetch import FetchError  # noqa: PLC0415

        raise FetchError("offline test")

    monkeypatch.setattr("localgate.web.research.fetch_page", no_fetch)
    resp = await client.post(
        "/v1/chat/completions",
        headers=auth_headers,
        json={
            "model": "fake-model",
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
            "localgate": {"web_search": True},
        },
    )
    frames = [
        json.loads(line[len("data: ") :])
        for line in resp.text.splitlines()
        if line.startswith("data: {")
    ]
    last = frames[-1]
    assert last["choices"] == [] and last["localgate"]["citations"][0]["url"] == "https://t.example"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("found", [True, False])
async def test_a_cached_reply_carries_the_same_sources(
    app, client, auth_headers, monkeypatch, stream, found
):
    app.state.settings.cache_enabled = True
    app.state.search_chain = (
        fake_chain([SearchResult("T", "https://t.example", "snippet")])
        if found
        else fake_chain(error="all providers down")
    )

    async def no_fetch(*args, **kwargs):
        from localgate.web.fetch import FetchError  # noqa: PLC0415

        raise FetchError("offline test")

    monkeypatch.setattr("localgate.web.research.fetch_page", no_fetch)

    async def ask(**extra) -> list[dict]:
        """The chunks of a stream, or the one body."""
        resp = await client.post(
            "/v1/chat/completions",
            headers=auth_headers,
            json={
                "model": "fake-model",
                "stream": stream,
                "messages": [{"role": "user", "content": "hi"}],
                **extra,
            },
        )
        assert resp.status_code == 200, resp.text
        if not stream:
            return [resp.json()]
        assert resp.text.rstrip().endswith("data: [DONE]")
        return [
            json.loads(line[len("data: ") :])
            for line in resp.text.splitlines()
            if line.startswith("data: {")
        ]

    search = {"localgate": {"web_search": True}}
    fresh = await ask(**search)
    cached = await ask(**search)
    assert app.state.cache.stats()["hits"] == 1
    assert [c["url"] for c in fresh[-1]["localgate"]["citations"]] == (
        ["https://t.example"] if found else []
    )
    assert cached[-1]["localgate"] == fresh[-1]["localgate"]
    if stream:
        assert cached[-1] == fresh[-1]  # its own chunk, after the text
        assert "localgate" not in cached[0]

    entries = [value for _, value in app.state.cache._entries.values()]
    assert entries and all("localgate" not in entry for entry in entries)
    if not found:
        # Without sources the prompt is the same as a plain request's, and so is the entry.
        plain = await ask()
        assert app.state.cache.stats()["hits"] == 2
        assert all("localgate" not in part for part in plain)


async def test_plain_requests_are_unchanged(app, client, auth_headers):
    resp = await client.post(
        "/v1/chat/completions",
        headers=auth_headers,
        json={"model": "fake-model", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert "localgate" not in resp.json()
