"""Invalid images must fail before the gateway sends streaming response headers."""

import pytest

from localgate.backends.ollama import OllamaBackend


@pytest.mark.parametrize("stream", [False, True])
async def test_remote_image_returns_400(app, client, auth_headers, monkeypatch, stream):
    backend = OllamaBackend("http://test")
    monkeypatch.setattr(app.state.pool.primary, "backend", backend)

    async def unexpected_request(*args, **kwargs):
        pytest.fail("Rejected images must not reach Ollama")

    monkeypatch.setattr(backend._client, "send", unexpected_request)
    image = {"type": "image_url", "image_url": {"url": "https://example.org/photo.png"}}
    try:
        response = await client.post(
            "/v1/chat/completions",
            headers=auth_headers,
            json={
                "model": "m",
                "options": {"num_ctx": 2048},
                "messages": [{"role": "user", "content": [image]}],
                "stream": stream,
            },
        )
    finally:
        await backend.aclose()

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_image_url"
