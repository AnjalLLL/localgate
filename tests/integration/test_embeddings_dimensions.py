"""`dimensions` on `/v1/embeddings`: vectors have the size asked for, or the answer is a 400."""

import json

import httpx
import pytest

from localgate.backends.fake import FakeBackend
from localgate.backends.ollama import OllamaBackend
from localgate.backends.openai_compat import OpenAICompatBackend

MODEL_SIZE = 8


class Server:
    """Stands in for an inference server whose model has ``MODEL_SIZE`` dimensions.

    ``shortens`` gives shorter vectors and refuses longer ones, like Ollama. ``ignores``
    doesn't know the field. ``refuses`` rejects it, like vLLM does for most models.
    ``old`` is an Ollama without ``/api/embed``. The first answers have the statuses in
    ``fails_with``.
    """

    def __init__(self, behaviour: str, max_batch: int = 32, fails_with: tuple = ()) -> None:
        self.behaviour = behaviour
        self.max_batch = max_batch
        self.failures = list(fails_with)
        self.bodies: list[dict] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.bodies.append(body)
        if self.failures:
            return httpx.Response(self.failures.pop(0), text="try again later")
        if body["model"] == "missing":
            return httpx.Response(404, text="model not found")
        if request.url.path == "/api/embeddings":
            return httpx.Response(200, json={"embedding": [1.0] * MODEL_SIZE})
        if self.behaviour == "old":
            return httpx.Response(404, text="404 page not found")

        texts = body["input"] if isinstance(body["input"], list) else [body["input"]]
        if len(texts) > self.max_batch:
            return httpx.Response(413, text="batch too large")
        size = MODEL_SIZE
        if "dimensions" in body:
            if self.behaviour == "refuses":
                return httpx.Response(400, text="this model can't change its dimensions")
            if self.behaviour == "shortens":
                size = body["dimensions"]
                if size > MODEL_SIZE:
                    return httpx.Response(400, text="dimensions exceeds embedding length")
        vectors = [[1.0] * size for _ in texts]
        if request.url.path == "/api/embed":
            return httpx.Response(200, json={"embeddings": vectors})
        data = [{"index": i, "embedding": vector} for i, vector in enumerate(vectors)]
        return httpx.Response(200, json={"data": data})


@pytest.fixture
def embed(app, client, auth_headers):
    """Sends an embeddings request through a gateway in front of ``server``."""

    async def send(server, backend_cls=OpenAICompatBackend, **body) -> httpx.Response:
        backend = backend_cls("http://test")
        backend._client = httpx.AsyncClient(
            transport=httpx.MockTransport(server), base_url="http://test"
        )
        app.state.pool.primary.backend = backend
        body = {"model": "m", "input": ["one", "two"], **body}
        return await client.post("/v1/embeddings", headers=auth_headers, json=body)

    return send


def _sizes(resp: httpx.Response) -> list[int]:
    assert resp.status_code == 200, resp.text
    return [len(item["embedding"]) for item in resp.json()["data"]]


@pytest.mark.parametrize("backend_cls", [OpenAICompatBackend, OllamaBackend])
async def test_the_backend_is_asked_for_the_size(embed, backend_cls):
    server = Server("shortens")

    assert _sizes(await embed(server, backend_cls, dimensions=4)) == [4, 4]
    assert server.bodies == [{"model": "m", "input": ["one", "two"], "dimensions": 4}]


@pytest.mark.parametrize("backend_cls", [OpenAICompatBackend, OllamaBackend])
@pytest.mark.parametrize("body", [{}, {"dimensions": None}])
async def test_without_dimensions_the_backend_request_is_unchanged(embed, backend_cls, body):
    server = Server("refuses")

    assert _sizes(await embed(server, backend_cls, **body)) == [MODEL_SIZE] * 2
    assert server.bodies == [{"model": "m", "input": ["one", "two"]}]


@pytest.mark.parametrize("backend_cls", [OpenAICompatBackend, OllamaBackend])
@pytest.mark.parametrize(
    ("behaviour", "dimensions"), [("ignores", 4), ("refuses", 4), ("shortens", 16)]
)
async def test_a_size_the_backend_cannot_give_is_a_clear_400(
    embed, client, api_key, admin_headers, backend_cls, behaviour, dimensions
):
    resp = await embed(Server(behaviour), backend_cls, dimensions=dimensions)

    assert resp.status_code == 400
    error = resp.json()["error"]
    assert (error["type"], error["code"]) == ("invalid_request_error", "unsupported_dimensions")
    assert f"{MODEL_SIZE} dimensions instead of {dimensions}" in error["message"]
    # The backend did the work, so the key pays for it.
    usage = (await client.get(f"/admin/usage/{api_key[0]}", headers=admin_headers)).json()
    assert usage["prompt_tokens"] > 0


async def test_asking_for_the_models_own_size_works_if_the_server_refuses_the_field(embed):
    assert _sizes(await embed(Server("refuses"), dimensions=MODEL_SIZE)) == [MODEL_SIZE] * 2


async def test_the_size_is_kept_when_a_batch_is_sent_one_by_one(embed):
    server = Server("shortens", max_batch=1)

    assert _sizes(await embed(server, dimensions=4)) == [4, 4]
    assert all(body["dimensions"] == 4 for body in server.bodies)


@pytest.mark.parametrize("backend_cls", [OpenAICompatBackend, OllamaBackend])
async def test_a_failure_unrelated_to_the_size_is_reported_as_before(embed, backend_cls):
    resp = await embed(Server("shortens"), backend_cls, model="missing", dimensions=4)

    assert resp.status_code == 502
    assert "model not found" in resp.json()["error"]["message"]


@pytest.mark.parametrize("backend_cls", [OpenAICompatBackend, OllamaBackend])
@pytest.mark.parametrize("status", [429, 500, 503])
async def test_a_temporary_error_is_not_blamed_on_the_size(embed, backend_cls, status):
    server = Server("shortens", fails_with=(status,))

    resp = await embed(server, backend_cls, dimensions=4)
    assert resp.status_code == 502
    assert "try again later" in resp.json()["error"]["message"]
    assert len(server.bodies) == 1  # not sent again without the size

    assert _sizes(await embed(server, backend_cls, dimensions=4)) == [4, 4]


async def test_an_ollama_without_the_batch_route_still_answers(embed):
    assert _sizes(await embed(Server("old"), OllamaBackend, dimensions=MODEL_SIZE)) == [8, 8]
    assert (await embed(Server("old"), OllamaBackend, dimensions=4)).status_code == 400


class _OwnEmbed(OpenAICompatBackend):
    async def embed(self, text: str, model: str) -> list[float]:
        return [1.0] * MODEL_SIZE


class _OwnEmbedMany(OpenAICompatBackend):
    async def embed_many(self, texts: list[str], model: str) -> list[list[float]]:
        return [[1.0] * MODEL_SIZE for _ in texts]


class _FromScratch(FakeBackend):
    async def embed(self, text: str, model: str) -> list[float]:
        return [1.0] * MODEL_SIZE


@pytest.mark.parametrize("plugin", [_OwnEmbed, _OwnEmbedMany, _FromScratch])
async def test_plugins_that_do_not_know_dimensions_keep_working(embed, plugin):
    server = Server("shortens")

    assert _sizes(await embed(server, plugin)) == [MODEL_SIZE] * 2
    assert _sizes(await embed(server, plugin, dimensions=MODEL_SIZE)) == [MODEL_SIZE] * 2
    assert (await embed(server, plugin, dimensions=4)).status_code == 400
    assert server.bodies == []  # the plugin's own method did the work


async def test_dimensions_must_be_positive(embed):
    resp = await embed(Server("shortens"), dimensions=0)

    assert resp.status_code == 422
    assert "dimensions" in resp.json()["error"]["message"]
