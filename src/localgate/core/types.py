"""Typed request/response schemas for the OpenAI-compatible surface.

Two rules govern this module:

1. **Requests are validated, never trusted.** Every client-supplied body is parsed
   into one of these models before any handler touches it, so a malformed body is
   a 422 from FastAPI rather than a ``KeyError`` deep in a route.

2. **Unknown fields are passed through, not rejected.** Inference backends keep
   adding sampling knobs (``top_k``, ``min_p``, ``repeat_penalty``, ...) and a
   gateway that dropped them would quietly change the caller's results. The
   request models therefore allow extras and :meth:`ChatCompletionRequest.to_backend_payload`
   forwards them verbatim.
"""

from __future__ import annotations

import time
import uuid
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from localgate.core.token_counter import decode_tokens

Role = Literal["system", "developer", "user", "assistant", "tool", "function"]


class ChatMessage(BaseModel):
    """One message in a chat conversation."""

    model_config = ConfigDict(extra="allow")

    role: Role
    content: str | list[dict[str, Any]] | None = None
    name: str | None = None

    @field_validator("role", mode="after")
    @classmethod
    def _normalize_developer_role(cls, value: Role) -> Role:
        # Local models, memory, and web search only recognize "system".
        return "system" if value == "developer" else value

    def text(self) -> str:
        """Flattens content to plain text.

        Content is a list rather than a string for multimodal messages
        (``[{"type": "text", ...}, {"type": "image_url", ...}]``). Memory and
        token accounting only deal in text, so non-text parts are dropped here.
        """
        if self.content is None:
            return ""
        if isinstance(self.content, str):
            return self.content
        return " ".join(
            part.get("text") or "" for part in self.content if part.get("type") == "text"
        ).strip()


class ChatCompletionRequest(BaseModel):
    """Body of ``POST /v1/chat/completions``."""

    model_config = ConfigDict(extra="allow")

    model: str | None = None
    messages: list[ChatMessage] = Field(..., min_length=1)
    stream: bool = False
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    max_tokens: int | None = Field(default=None, gt=0)
    stop: str | list[str] | None = None
    user: str | None = None

    def latest_user_text(self) -> str:
        """The text of the most recent user message — the RAG retrieval query."""
        return next((m.text() for m in reversed(self.messages) if m.role == "user"), "")

    def to_backend_payload(self, messages: list[ChatMessage], model: str) -> dict[str, Any]:
        """Rebuilds the outgoing body, substituting the resolved model and
        (memory-augmented) messages while preserving every other field the
        caller sent, including ones this schema doesn't name.
        """
        payload = self.model_dump(exclude_none=True)
        payload["model"] = model
        payload["messages"] = [m.model_dump(exclude_none=True) for m in messages]
        return payload


def _texts(items: list[str] | list[int] | list[list[int]]) -> list[str]:
    """Texts from a list of strings, a flat list of token ids (one text) or a list of id lists."""
    texts: list[str] = []
    single: list[int] = []  # a flat list of ids is one text
    for item in items:
        if isinstance(item, int):
            single.append(item)
        else:
            texts.append(item if isinstance(item, str) else decode_tokens(item))
    return [decode_tokens(single)] if single else texts


class CompletionRequest(BaseModel):
    """Body of the legacy ``POST /v1/completions``."""

    model_config = ConfigDict(extra="allow")

    model: str | None = None
    prompt: str | list[str] | list[int] | list[list[int]]
    stream: bool = False
    max_tokens: int | None = Field(default=None, gt=0)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    n: int | None = Field(default=None, ge=1)
    echo: bool | None = None
    best_of: int | None = Field(default=None, ge=1)
    logprobs: int | float | None = None
    suffix: str | None = None

    def prompts(self) -> list[str]:
        """The prompts to complete, each on its own. Token ids are decoded, because a
        local model has its own tokenizer and couldn't use them: a flat list of ids is
        one prompt, a list of id lists is several."""
        return [self.prompt] if isinstance(self.prompt, str) else _texts(self.prompt)


class ResponsesRequest(BaseModel):
    """Body of ``POST /v1/responses``. Fields not named here are refused by the route,
    unless they are empty: extras are allowed only so that it can name them."""

    model_config = ConfigDict(extra="allow")

    model: str | None = None
    input: str | list[dict[str, Any]]
    instructions: str | None = None
    stream: bool | None = None
    max_output_tokens: int | None = Field(default=None, gt=0)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)


class MessagesRequest(BaseModel):
    """Body of ``POST /v1/messages``. As for :class:`ResponsesRequest`, extras are allowed
    only so that the route can refuse them by name."""

    model_config = ConfigDict(extra="allow")

    model: str | None = None
    messages: list[dict[str, Any]] = Field(..., min_length=1)
    system: str | list[dict[str, Any]] | None = None
    stream: bool | None = None
    max_tokens: int | None = Field(default=None, gt=0)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=1)
    # An empty one would end every reply before it starts.
    stop_sequences: list[Annotated[str, Field(min_length=1)]] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: dict[str, Any] | None = None


class EmbeddingsRequest(BaseModel):
    """Body of ``POST /v1/embeddings``."""

    model_config = ConfigDict(extra="allow")

    model: str | None = None
    input: str | list[str] | list[int] | list[list[int]]
    dimensions: int | None = Field(default=None, ge=1)
    encoding_format: Literal["float", "base64"] = "float"

    def inputs(self) -> list[str]:
        """The texts to embed. Token ids are decoded, because a local model has its
        own tokenizer and couldn't use them."""
        return [self.input] if isinstance(self.input, str) else _texts(self.input)


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ModelCard(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "localgate"
    # localgate extensions — OpenAI SDKs ignore unknown fields on model objects.
    # `localgate code --remote` reads them to size prompts and pick a tool mode.
    context_window: int | None = None
    capabilities: list[str] | None = None
    parameter_size: str | None = None
    quantization: str | None = None
    size_human: str | None = None


class ModelList(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelCard]


class EmbeddingItem(BaseModel):
    object: Literal["embedding"] = "embedding"
    index: int
    embedding: list[float] | str


class EmbeddingsResponse(BaseModel):
    object: Literal["list"] = "list"
    model: str
    data: list[EmbeddingItem]
    usage: Usage


class CompletionChoice(BaseModel):
    index: int = 0
    text: str
    finish_reason: str | None = "stop"


class CompletionResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"cmpl-{uuid.uuid4().hex}")
    object: Literal["text_completion"] = "text_completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[CompletionChoice]
    usage: Usage
