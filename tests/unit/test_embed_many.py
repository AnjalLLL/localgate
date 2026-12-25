"""Embedding several texts at once: one backend request per batch, vectors in order."""

import json

import httpx
import pytest

from localgate.backends.ollama import OllamaBackend
from localgate.backends.openai_compat import EMBED_BATCH_SIZE, OpenAICompatBackend


def _vector(text: str) -> list[float]:
    return [float(text)]


class Server:
    """Stands in for an inference server. ``refuse`` is the status for a list."""

    def __init__(self, refuse: int | None = None, bad_text: str | None = None) -> None:
        self.refuse = refuse
        self.bad_text = bad_text
        self.requests: list[tuple[str, str | list[str]]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        path = request.url.path
        texts = body["prompt"] if path == "/api/embeddings" else body["input"]
        self.requests.append((path, texts))
        if isinstance(texts, list) and self.refuse:
            return httpx.Response(self.refuse, text="refused")
        if self.bad_text and self.bad_text in texts:
            return httpx.Response(400, text=f"cannot embed {self.bad_text}")
        if path == "/api/embeddings":
            return httpx.Response(200, json={"embedding": _vector(texts)})
        if path == "/api/embed":
            return httpx.Response(200, json={"embeddings": [_vector(t) for t in texts]})
        items = [texts] if isinstance(texts, str) else texts
        data = [{"index": i, "embedding": _vector(t)} for i, t in enumerate(items)]
        return httpx.Response(200, json={"data": data[::-1]})  # not in input order

    def connect(self, backend_cls: type[OpenAICompatBackend]) -> OpenAICompatBackend:
        backend = backend_cls("http://test")
        backend._client = httpx.AsyncClient(
            transport=httpx.MockTransport(self), base_url="http://test"
        )
        return backend


@pytest.mark.parametrize(
    ("backend_cls", "path"),
    [(OpenAICompatBackend, "/v1/embeddings"), (OllamaBackend, "/api/embed")],
)
async def test_one_request_per_batch_with_the_order_kept(backend_cls, path):
    server = Server()
    texts = [str(n) for n in range(EMBED_BATCH_SIZE * 2 + 1)]

    vectors = await server.connect(backend_cls).embed_many(texts, "m")

    assert vectors == [_vector(t) for t in texts]
    assert [p for p, _ in server.requests] == [path] * 3
    assert [len(batch) for _, batch in server.requests] == [EMBED_BATCH_SIZE, EMBED_BATCH_SIZE, 1]


@pytest.mark.parametrize("backend_cls", [OpenAICompatBackend, OllamaBackend])
async def test_no_texts_means_no_request(backend_cls):
    server = Server()
    assert await server.connect(backend_cls).embed_many([], "m") == []
    assert server.requests == []


@pytest.mark.parametrize("status", [400, 413, 422])
async def test_a_server_that_refuses_a_list_gets_the_texts_one_by_one(status):
    server = Server(refuse=status)

    vectors = await server.connect(OpenAICompatBackend).embed_many(["1", "2"], "m")

    assert vectors == [[1.0], [2.0]]
    assert [texts for _, texts in server.requests] == [["1", "2"], "1", "2"]


async def test_an_ollama_without_the_batch_route_uses_the_old_one():
    server = Server(refuse=404)

    vectors = await server.connect(OllamaBackend).embed_many(["1", "2"], "m")

    assert vectors == [[1.0], [2.0]]
    assert server.requests[1:] == [("/api/embeddings", "1"), ("/api/embeddings", "2")]


async def test_a_server_that_answers_for_one_text_only_gets_them_one_by_one():
    """Vectors must never be matched to the wrong text."""

    def handler(request: httpx.Request) -> httpx.Response:
        texts = json.loads(request.content)["input"]
        first = texts[0] if isinstance(texts, list) else texts
        return httpx.Response(200, json={"data": [{"embedding": _vector(first)}]})

    backend = OpenAICompatBackend("http://test")
    backend._client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://test"
    )

    assert await backend.embed_many(["1", "2"], "m") == [[1.0], [2.0]]


async def test_vectors_without_an_index_keep_the_servers_order():
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"embedding": [1.0]}, {"embedding": [2.0]}]})

    backend = OpenAICompatBackend("http://test")
    backend._client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://test"
    )

    assert await backend.embed_many(["1", "2"], "m") == [[1.0], [2.0]]


async def test_a_text_the_server_cannot_embed_reports_its_own_error():
    server = Server(bad_text="2")

    with pytest.raises(httpx.HTTPStatusError) as exc:
        await server.connect(OpenAICompatBackend).embed_many(["1", "2", "3"], "m")

    assert exc.value.response.text == "cannot embed 2"
    assert server.requests[-1][1] == "2"


async def test_a_server_error_is_not_retried_text_by_text():
    server = Server(refuse=500)

    with pytest.raises(httpx.HTTPStatusError):
        await server.connect(OpenAICompatBackend).embed_many(["1", "2"], "m")

    assert len(server.requests) == 1


@pytest.mark.parametrize("backend_cls", [OpenAICompatBackend, OllamaBackend])
async def test_a_plugin_that_only_overrides_embed_is_still_used(backend_cls):
    """Written before embed_many existed, on top of a built-in adapter."""

    class Plugin(backend_cls):
        async def embed(self, text: str, model: str) -> list[float]:
            return [float(text), 42.0]

    server = Server()
    assert await server.connect(Plugin).embed_many(["1", "2"], "m") == [[1.0, 42.0], [2.0, 42.0]]
    assert server.requests == []
