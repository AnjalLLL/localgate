"""The generic OpenAI-compatible HTTP backend — and the base for the rest.

vLLM, llama.cpp's server, LM Studio, text-generation-webui and Ollama all expose
the same ``/v1/chat/completions`` contract, so they share one transport
implementation. Where they differ they differ declaratively — a default port, an
embeddings path — which subclasses express by overriding a class attribute rather
than by reimplementing HTTP.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx

from localgate.backends.base import InferenceBackend

#: Most texts sent in one embeddings request. Servers cap this (Hugging Face's
#: text-embeddings-inference at 32 by default), and the whole batch has to finish
#: within one request timeout.
EMBED_BATCH_SIZE = 32


class OpenAICompatBackend(InferenceBackend):
    """Talks to any server that speaks the OpenAI HTTP API."""

    name = "openai_compat"
    default_base_url = "http://localhost:8000"
    accepts_dimensions = True

    #: Path used by :meth:`embed`. Ollama overrides this with its native route.
    embeddings_path = "/v1/embeddings"

    #: Statuses that may mean "not as a batch": the texts are then sent one by one,
    #: which either works or gives the error for the text that caused it.
    _batch_refused = frozenset({400, 413, 422})

    #: Whether streams ask for exact token counts. Turned off for a server that
    #: rejects ``stream_options``, so only the first stream pays for finding out.
    _asks_stream_usage = True

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Keep a plugin's own ``embed`` in charge: one written before
        :meth:`embed_many` existed would otherwise be bypassed for every batch."""
        super().__init_subclass__(**kwargs)
        own = vars(cls)
        if ("embed" in own or "embed_many" in own) and "accepts_dimensions" not in own:
            cls.accepts_dimensions = False  # it may not take the argument
        if "embed" in own and "embed_many" not in own:
            cls.embed_many = InferenceBackend.embed_many  # type: ignore[method-assign]

    def __init__(
        self,
        base_url: str | None = None,
        timeout: float = 120.0,
        api_key: str | None = None,
    ) -> None:
        self.base_url = (base_url or self.default_base_url).rstrip("/")
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.AsyncClient(base_url=self.base_url, timeout=timeout, headers=headers)

    async def chat(self, request: dict[str, Any]) -> dict[str, Any]:
        resp = await self._client.post(
            "/v1/chat/completions", json={**self._body(request), "stream": False}
        )
        resp.raise_for_status()
        return resp.json()  # type: ignore[no-any-return]

    async def chat_stream(self, request: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        body = {**self._body(request), "stream": True}
        bodies = [body]
        options = body.get("stream_options") or {}
        if (
            self._asks_stream_usage
            and isinstance(options, dict)
            and not options.get("include_usage")
        ):
            bodies.insert(0, {**body, "stream_options": {**options, "include_usage": True}})
        for attempt in bodies:
            async with self._client.stream("POST", "/v1/chat/completions", json=attempt) as resp:
                if attempt is not body and resp.status_code in (400, 422):
                    continue  # possibly because of the field we added: try without it
                await _raise_for_stream_status(resp)
                if attempt is body and len(bodies) > 1:
                    self._asks_stream_usage = False
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[len("data:") :].strip()
                    if data == "[DONE]":
                        break
                    if not data:
                        continue
                    try:
                        yield json.loads(data)
                    except json.JSONDecodeError:
                        # One malformed frame shouldn't abort the whole stream: the
                        # caller is better served by the tokens that do parse.
                        continue
            return

    def _body(self, request: dict[str, Any]) -> dict[str, Any]:
        """The request as sent upstream. Generic servers get Ollama/Localgate-native
        fields stripped; a backend that understands them overrides this."""
        return _openai_body(request)

    async def embed(self, text: str, model: str) -> list[float]:
        resp = await self._client.post(self.embeddings_path, json={"model": model, "input": text})
        resp.raise_for_status()
        return resp.json()["data"][0]["embedding"]  # type: ignore[no-any-return]

    async def embed_many(
        self, texts: list[str], model: str, dimensions: int | None = None
    ) -> list[list[float]]:
        return await self._embed_batches(
            self.embeddings_path, texts, model, _openai_vectors, dimensions
        )

    async def _embed_batches(
        self,
        path: str,
        texts: list[str],
        model: str,
        read_vectors: Callable[[dict[str, Any]], list[list[float]]],
        dimensions: int | None = None,
    ) -> list[list[float]]:
        size = {} if dimensions is None else {"dimensions": dimensions}

        async def send(batch: list[str], refused: frozenset[int]) -> list[list[float]]:
            resp = await self._client.post(path, json={"model": model, "input": batch, **size})
            if resp.status_code in refused:
                return []
            resp.raise_for_status()
            return read_vectors(resp.json())

        vectors: list[list[float]] = []
        try:
            for start in range(0, len(texts), EMBED_BATCH_SIZE):
                batch = texts[start : start + EMBED_BATCH_SIZE]
                found = await send(batch, self._batch_refused)
                if len(found) != len(batch):  # refused, or the server only read one text
                    if size:
                        found = [(await send([text], frozenset()))[0] for text in batch]
                    else:
                        found = await super().embed_many(batch, model)
                vectors.extend(found)
        except httpx.HTTPStatusError as exc:
            if not size or exc.response.status_code not in self._batch_refused | {400, 422}:
                raise  # a busy or broken server says nothing about the size
            # Maybe because of the size. Without it the server either answers, and the
            # caller sees the size the model has, or gives the error it really has.
            return await self._embed_batches(path, texts, model, read_vectors)
        return vectors

    async def list_models(self) -> list[str]:
        resp = await self._client.get("/v1/models")
        resp.raise_for_status()
        return [m["id"] for m in resp.json().get("data", [])]

    async def health(self) -> bool:
        try:
            resp = await self._client.get("/v1/models")
        except httpx.HTTPError:
            return False
        return resp.status_code == 200

    async def aclose(self) -> None:
        await self._client.aclose()


#: Request keys that are Localgate/Ollama-native extensions, not part of the
#: OpenAI contract. A strict upstream (vLLM, a hosted API) may reject unknown
#: fields, so they are dropped before the request leaves for a generic server.
NATIVE_ONLY_KEYS = frozenset({"options", "format", "keep_alive"})


def _openai_vectors(body: dict[str, Any]) -> list[list[float]]:
    """The vectors in input order. ``index`` gives it; the API doesn't promise that
    ``data`` is sorted. Without ``index`` the server's own order is kept."""
    return [item["embedding"] for item in sorted(body["data"], key=lambda i: i.get("index", 0))]


def _openai_body(request: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in request.items() if k not in NATIVE_ONLY_KEYS}


async def _raise_for_stream_status(resp: httpx.Response) -> None:
    """``raise_for_status`` for a streamed response, with the body attached.

    httpx doesn't read the body of a streaming response, so the exception it
    raises carries an empty ``.text`` — losing exactly the message the backend
    sent to explain the failure. Reading it first is what lets the error the
    caller finally sees say *why*.
    """
    if resp.is_success:
        return
    await resp.aread()
    resp.raise_for_status()
