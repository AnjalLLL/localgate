"""The backend registry and the OpenAI-compatible adapters.

The three non-Ollama backends used to declare `InferenceBackend` subclasses that
implemented none of its abstract methods, so `get_backend("vllm")` raised TypeError
at startup. Three of the four advertised backends did not work at all — hence the
instantiation tests here.
"""

import json

import httpx
import pytest

from localgate import backends as backends_module
from localgate.backends import available_backends, get_backend, register_backend
from localgate.backends.base import InferenceBackend
from localgate.backends.fake import FakeBackend
from localgate.backends.llamacpp import LlamaCppBackend
from localgate.backends.lmstudio import LMStudioBackend
from localgate.backends.ollama import OllamaBackend
from localgate.backends.openai_compat import OpenAICompatBackend
from localgate.backends.vllm import VLLMBackend
from localgate.config import Settings


@pytest.mark.parametrize(
    "backend_type", ["ollama", "vllm", "llamacpp", "lmstudio", "openai_compat", "fake"]
)
def test_every_advertised_backend_can_actually_be_instantiated(backend_type):
    backend = get_backend(backend_type, "http://localhost:1234")
    assert isinstance(backend, InferenceBackend)


@pytest.mark.parametrize(
    ("backend_cls", "expected_port"),
    [(OllamaBackend, 11434), (VLLMBackend, 8000), (LlamaCppBackend, 8080), (LMStudioBackend, 1234)],
)
def test_backends_default_to_their_own_conventional_port(backend_cls, expected_port):
    assert str(expected_port) in backend_cls().base_url


def test_unknown_backend_names_the_ones_that_exist():
    with pytest.raises(ValueError, match="Unknown backend_type") as exc:
        get_backend("not-a-real-backend")
    assert "ollama" in str(exc.value)  # tell the user what they could have typed


def test_available_backends_lists_the_builtins():
    assert {"ollama", "vllm", "llamacpp", "lmstudio", "openai_compat"} <= set(available_backends())


def test_a_plugin_without_a_url_gets_its_own_default(monkeypatch):
    class Plugin(FakeBackend):
        def __init__(self, base_url: str = "http://plugin:9") -> None:
            self.base_url = base_url

    monkeypatch.setitem(backends_module._registry, "plugin", Plugin)
    settings = Settings(_env_file=None, backend_type="plugin")
    assert get_backend("plugin", settings.backend_url).base_url == "http://plugin:9"
    assert get_backend("plugin", "http://gpu:1").base_url == "http://gpu:1"


def test_a_plugin_that_insists_on_a_url_is_told_there_is_none(monkeypatch):
    class Plugin(FakeBackend):
        def __init__(self, base_url: str) -> None:
            self.base_url = base_url

    monkeypatch.setitem(backends_module._registry, "plugin", Plugin)
    assert get_backend("plugin", "").base_url == ""


def test_a_plugin_can_register_a_backend():
    """Third parties add backends via the localgate.backends entry point; this is the
    same mechanism, exercised without installing a package."""

    class MyBackend(OpenAICompatBackend):
        name = "my-backend"

    register_backend("my-backend", MyBackend)

    assert "my-backend" in available_backends()
    assert isinstance(get_backend("my-backend", "http://x"), MyBackend)


def test_registering_a_non_backend_is_rejected():
    with pytest.raises(TypeError):
        register_backend("bogus", dict)  # type: ignore[arg-type]


def test_a_plugin_that_only_accepts_base_url_still_works():
    """The plugin contract must stay minimal: a backend whose __init__ takes only
    base_url should not break when localgate grows new per-backend options."""

    class MinimalBackend(InferenceBackend):
        def __init__(self, base_url=None):
            self.base_url = base_url

        async def chat(self, request): ...
        def chat_stream(self, request): ...
        async def embed(self, text, model): ...
        async def list_models(self): ...
        async def health(self): ...

    register_backend("minimal", MinimalBackend)
    backend = get_backend("minimal", "http://x", timeout=5.0, api_key="k")
    assert backend.base_url == "http://x"


async def test_chat_posts_to_the_openai_route_and_returns_the_body():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        assert json.loads(request.content)["stream"] is False
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})

    backend = OpenAICompatBackend("http://test")
    backend._client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://test"
    )

    response = await backend.chat({"model": "m", "messages": []})
    assert response["choices"][0]["message"]["content"] == "hi"
    await backend.aclose()


async def test_chat_stream_parses_sse_and_stops_at_done():
    body = (
        'data: {"choices":[{"delta":{"content":"he"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"llo"}}]}\n\n'
        "data: [DONE]\n\n"
    )
    backend = OpenAICompatBackend("http://test")
    backend._client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, text=body)),
        base_url="http://test",
    )

    chunks = [chunk async for chunk in backend.chat_stream({"model": "m", "messages": []})]
    assert "".join(c["choices"][0]["delta"]["content"] for c in chunks) == "hello"
    await backend.aclose()


def _stream_server(reject: str | None = None) -> tuple[OpenAICompatBackend, list[dict]]:
    """A server that reports usage when asked, or answers 400 to requests with ``reject``."""
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent = json.loads(request.content)
        seen.append(sent)
        if reject in sent:
            return httpx.Response(400, text=f"unknown field: {reject}")
        body = 'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
        if (sent.get("stream_options") or {}).get("include_usage"):
            body += 'data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":1}}\n\n'
        return httpx.Response(200, text=body + "data: [DONE]\n\n")

    backend = OpenAICompatBackend("http://test")
    backend._client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://test"
    )
    return backend, seen


async def test_chat_stream_asks_for_usage_and_keeps_the_callers_own_stream_options():
    backend, seen = _stream_server()
    request = {"model": "m", "messages": [], "stream_options": {"continuous_usage_stats": False}}

    chunks = [chunk async for chunk in backend.chat_stream(request)]

    assert chunks[-1]["usage"] == {"prompt_tokens": 3, "completion_tokens": 1}
    assert [r["stream_options"] for r in seen] == [
        {"continuous_usage_stats": False, "include_usage": True}
    ]
    assert request["stream_options"] == {"continuous_usage_stats": False}
    await backend.aclose()


async def test_a_server_that_rejects_stream_options_still_streams_and_is_asked_once():
    backend, seen = _stream_server(reject="stream_options")

    for _ in range(2):
        chunks = [c async for c in backend.chat_stream({"model": "m", "messages": []})]
        assert [c["choices"][0]["delta"]["content"] for c in chunks] == ["hi"]

    assert ["stream_options" in r for r in seen] == [True, False, False]
    await backend.aclose()


async def test_a_bad_request_is_still_reported_and_does_not_stop_asking_for_usage():
    backend, seen = _stream_server(reject="bogus")

    with pytest.raises(httpx.HTTPStatusError) as exc:
        [c async for c in backend.chat_stream({"model": "m", "messages": [], "bogus": 1})]
    assert "unknown field: bogus" in exc.value.response.text

    [c async for c in backend.chat_stream({"model": "m", "messages": []})]
    assert "stream_options" in seen[-1]
    await backend.aclose()


async def test_a_malformed_frame_does_not_kill_the_whole_stream():
    """The caller is better served by the tokens that do parse than by an abort."""
    body = (
        'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
        "data: {not json at all\n\n"
        'data: {"choices":[{"delta":{"content":"!"}}]}\n\n'
        "data: [DONE]\n\n"
    )
    backend = OpenAICompatBackend("http://test")
    backend._client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, text=body)),
        base_url="http://test",
    )

    chunks = [chunk async for chunk in backend.chat_stream({"model": "m", "messages": []})]
    assert "".join(c["choices"][0]["delta"]["content"] for c in chunks) == "ok!"
    await backend.aclose()


async def test_a_failed_stream_raises_with_the_backend_s_explanation_attached():
    """httpx does not read the body of a streamed response, so a naive
    raise_for_status would produce an exception with an empty .text — throwing away
    exactly the message that says why it failed."""
    backend = OpenAICompatBackend("http://test")
    backend._client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(404, text="model 'x' not found")),
        base_url="http://test",
    )

    with pytest.raises(httpx.HTTPStatusError) as exc:
        [chunk async for chunk in backend.chat_stream({"model": "x", "messages": []})]

    assert "model 'x' not found" in exc.value.response.text
    await backend.aclose()


async def test_ollama_embeds_via_its_native_route():
    """Ollama's /v1/embeddings shim has been unreliable across releases; the native
    route takes `prompt` and returns a bare `embedding`, not OpenAI's data[] shape."""

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/embeddings"
        assert json.loads(request.content)["prompt"] == "hello"
        return httpx.Response(200, json={"embedding": [0.1, 0.2]})

    backend = OllamaBackend("http://test")
    backend._client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://test"
    )

    assert await backend.embed("hello", "nomic-embed-text") == [0.1, 0.2]
    await backend.aclose()


async def test_openai_compat_embeds_via_the_openai_route():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/embeddings"
        assert json.loads(request.content)["input"] == "hello"
        return httpx.Response(200, json={"data": [{"embedding": [0.3]}]})

    backend = VLLMBackend("http://test")
    backend._client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://test"
    )

    assert await backend.embed("hello", "m") == [0.3]
    await backend.aclose()


async def test_health_is_false_when_the_backend_is_unreachable():
    backend = OpenAICompatBackend("http://test")
    backend._client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: (_ for _ in ()).throw(httpx.ConnectError("no"))),
        base_url="http://test",
    )
    assert await backend.health() is False
    await backend.aclose()


async def test_an_upstream_api_key_is_sent_as_a_bearer_token():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer secret"
        return httpx.Response(200, json={"data": []})

    backend = OpenAICompatBackend("http://test", api_key="secret")
    backend._client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="http://test",
        headers={"Authorization": "Bearer secret"},
    )
    assert await backend.list_models() == []
    await backend.aclose()
