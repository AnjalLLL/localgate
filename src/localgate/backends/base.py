"""The interface every inference backend implements.

Supporting a new inference server means writing one subclass of
:class:`InferenceBackend` and registering it under the ``localgate.backends``
entry-point group. Nothing above this layer changes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any


class InferenceBackend(ABC):
    """All backends (Ollama, llama.cpp, vLLM, ...) implement this interface."""

    #: Short identifier used in logs, metric labels, and error messages.
    name: str = "backend"
    #: Whether requests may carry Ollama-native ``options`` (``num_ctx``…) and
    #: ``format``. Backends that would reject or drop them leave this False.
    accepts_options: bool = False
    #: Whether :meth:`embed_many` takes ``dimensions``. It is only passed when this is
    #: True, so a backend written before it existed keeps working.
    accepts_dimensions: bool = False

    @abstractmethod
    async def chat(self, request: dict[str, Any]) -> dict[str, Any]:
        """Non-streaming chat completion. Returns an OpenAI-shaped response body."""

    @abstractmethod
    def chat_stream(self, request: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        """Streaming chat completion, yielding OpenAI-shaped delta chunks."""

    def validate_request(self, request: dict[str, Any]) -> None:
        """Refuse a request the backend cannot serve, before any reply is sent.

        Called by the API before a stream starts, so a bad request gets a normal
        error response instead of a 200 with an empty stream. Backends that can
        refuse a request raise :class:`InvalidRequestError` here. The base
        implementation accepts everything.
        """
        return None

    @abstractmethod
    async def embed(self, text: str, model: str) -> list[float]:
        """Return an embedding vector for ``text``."""

    async def embed_many(
        self, texts: list[str], model: str, dimensions: int | None = None
    ) -> list[list[float]]:
        """Return one embedding vector per text, in the order given.

        The base implementation embeds them one at a time, so a backend only has to
        implement :meth:`embed`. Servers that take a list in one request override this.

        ``dimensions`` is the vector size the client asked for. A backend that can't
        provide it returns the size it has, and the caller reports the difference.
        """
        return [await self.embed(text, model) for text in texts]

    @abstractmethod
    async def list_models(self) -> list[str]:
        """Return the model names this backend can currently serve."""

    @abstractmethod
    async def health(self) -> bool:
        """Whether the backend is reachable right now."""

    async def list_models_detailed(self) -> list[dict[str, Any]]:
        """Like :meth:`list_models`, but with whatever extra metadata (size,
        quantization, ...) the backend can cheaply provide, for picker UIs.

        The base implementation just wraps :meth:`list_models` — backends with
        richer introspection (e.g. Ollama's ``/api/tags``) override this.
        """
        return [{"name": name} for name in await self.list_models()]

    async def check_tool_support(self, model: str) -> bool | None:
        """Whether ``model`` advertises tool-calling support, if the backend can
        tell us cheaply and without spending a real generation. ``None`` means
        unknown — callers should not block a switch on it, only warn if `False`.
        """
        return None

    async def capabilities(self, model: str) -> list[str] | None:
        """What ``model`` can do (e.g. ``["completion", "tools", "embedding"]``) if
        the backend reports it cheaply, else ``None`` (unknown)."""
        return None

    async def context_window(self, model: str) -> int | None:
        """``model``'s context window in tokens, if the backend can report it
        cheaply. ``None`` means unknown — callers should degrade to showing raw
        token counts without a denominator rather than guessing.
        """
        return None

    async def aclose(self) -> None:
        """Release held resources (HTTP connections). Safe to call more than once."""
        return None
