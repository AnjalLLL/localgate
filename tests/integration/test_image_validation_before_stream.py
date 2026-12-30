"""A refused image on Ollama's native route must get a 400, streamed or not.

The image check used to run only inside the stream generator, after the 200 and
its headers were already sent, so a streaming client saw an empty reply.
"""

import httpx
import pytest

from localgate.backends.ollama import OllamaBackend


@pytest.fixture
def ollama_backend(app):
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "ok"}})

    backend = OllamaBackend("http://ollama")
    backend._client = httpx.AsyncClient(
        base_url="http://ollama", transport=httpx.MockTransport(handler)
    )
    app.state.pool.members[0].backend = backend
    return calls


def _body(stream: bool) -> dict:
    return {
        "model": "qwen",
        "stream": stream,
        # Native route: options present, num_ctx set so no /api/show lookup runs.
        "options": {"num_ctx": 4096},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is this?"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "https://example.com/cat.png"},
                    },
                ],
            }
        ],
    }


@pytest.mark.parametrize("stream", [False, True])
async def test_refused_image_returns_400_before_the_stream_starts(
    client, auth_headers, ollama_backend, stream
):
    resp = await client.post("/v1/chat/completions", headers=auth_headers, json=_body(stream))
    assert resp.status_code == 400, resp.text
    error = resp.json()["error"]
    assert error["code"] == "invalid_image_url"
    assert "data:" in error["message"]
    # The request never reached Ollama.
    assert ollama_backend == []
