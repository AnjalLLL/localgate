"""``POST /v1/messages`` — Anthropic's Messages API, for tools that only speak that.

``POST /v1/messages/count_tokens`` counts the tokens of such a request without running it.

As on ``/v1/responses``, the request becomes a chat request for the chat route itself, so
a key's limits, failover, the cache, memory and usage records are those of a chat. Only
the answer is translated back: the chunks of a streamed chat become this API's events.

This version covers text. What it can't honour gets a 400 that names it. Errors have
Anthropic's shape, see ``core/errors.py``.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncGenerator, AsyncIterator
from typing import Any, cast

from fastapi import APIRouter, Depends, Header, Request
from fastapi.responses import Response, StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from localgate.api.chat import SSE_HEADERS, chat_completions
from localgate.api.deps import enforce_rate_limit, get_session
from localgate.core.errors import COUNT_TOKENS_PATH, MESSAGES_PATH, InvalidRequestError
from localgate.core.key_policy import enforce_key_access
from localgate.core.streaming import DONE, ClosingStreamingResponse, extract_delta
from localgate.core.token_counter import count_message_tokens, count_tokens
from localgate.core.types import ChatCompletionRequest, ChatMessage, MessagesRequest
from localgate.db.models import APIKey

router = APIRouter(tags=["messages"])

_ROLES = ("user", "assistant")
#: Fields that say something about the request but don't change the answer.
_IGNORED = frozenset({"metadata", "cache_control"})


@router.post(MESSAGES_PATH)
async def create_message(
    body: MessagesRequest,
    request: Request,
    api_key: APIKey = Depends(enforce_rate_limit),
    session: AsyncSession = Depends(get_session),
    x_session_id: str | None = Header(
        default=None,
        description="Groups requests into one conversation for memory. Generated if omitted.",
    ),
) -> Any:
    _refuse_unsupported_fields(body)
    # The last events carry the counts, so the chat route has to pass them on.
    extras: dict[str, Any] = (
        {"stream": True, "stream_options": {"include_usage": True}} if body.stream else {}
    )
    if body.top_k is not None:
        extras["top_k"] = body.top_k
    chat = ChatCompletionRequest(
        model=body.model,
        messages=_as_chat(body),
        max_tokens=body.max_tokens,
        temperature=body.temperature,
        top_p=body.top_p,
        stop=body.stop_sequences or None,
        **extras,
    )
    answer = await chat_completions(chat, request, api_key, session, x_session_id)
    message = _new_message(chat, request.app.state.settings.resolve_model(body.model))
    if isinstance(answer, StreamingResponse):
        chunks = cast(AsyncGenerator[str, None], answer.body_iterator)
        return ClosingStreamingResponse(
            _events(message, chunks),
            media_type="text/event-stream",
            headers=SSE_HEADERS,
            background=answer.background,
        )
    if isinstance(answer, Response):
        return answer  # the client is gone
    choice = (answer.get("choices") or [{}])[0]
    text = choice.get("message", {}).get("content") or ""
    return {
        **message,
        "content": [{"type": "text", "text": text}],
        "stop_reason": _stop_reason(choice.get("finish_reason")),
        "usage": _usage(message, text, answer.get("usage")),
    }


@router.post(COUNT_TOKENS_PATH)
async def count_input_tokens(
    body: MessagesRequest,
    request: Request,
    api_key: APIKey = Depends(enforce_rate_limit),
    session: AsyncSession = Depends(get_session),
) -> dict[str, int]:
    """The ``input_tokens`` that ``message_start`` would have, without running the model."""
    _refuse_unsupported_fields(body)
    messages = _as_chat(body)
    model = request.app.state.settings.resolve_model(body.model)
    await enforce_key_access(api_key, body.model, model, session)
    return {"input_tokens": _count_input(messages)}


def _count_input(messages: list[ChatMessage]) -> int:
    return count_message_tokens([m.model_dump() for m in messages])


def _new_message(chat: ChatCompletionRequest, model: str) -> dict[str, Any]:
    """The reply before any of its text is there."""
    return {
        "id": f"msg_{uuid.uuid4().hex}",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {
            # localgate's own count, until the backend's is there.
            "input_tokens": _count_input(chat.messages),
            "output_tokens": 0,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
        },
    }


def _stop_reason(finish_reason: str | None) -> str:
    return "max_tokens" if finish_reason == "length" else "end_turn"


def _usage(message: dict[str, Any], text: str, usage: dict[str, Any] | None) -> dict[str, int]:
    usage = usage or {}
    return {
        **message["usage"],
        "input_tokens": int(usage.get("prompt_tokens") or message["usage"]["input_tokens"]),
        "output_tokens": int(usage.get("completion_tokens") or count_tokens(text)),
    }


async def _events(message: dict[str, Any], frames: AsyncGenerator[str, None]) -> AsyncIterator[str]:
    """The frames of a streamed chat as the events of a streamed message."""

    def event(kind: str, **fields: Any) -> str:
        return f"event: {kind}\ndata: {json.dumps({'type': kind, **fields})}\n\n"

    text = ""
    failed = False
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None
    try:
        yield event("message_start", message=message)
        yield event("content_block_start", index=0, content_block={"type": "text", "text": ""})
        async for frame in frames:
            if failed:
                continue
            if frame == DONE:
                yield event("content_block_stop", index=0)
                yield event(
                    "message_delta",
                    delta={"stop_reason": _stop_reason(finish_reason), "stop_sequence": None},
                    usage=_usage(message, text, usage),
                )
                yield event("message_stop")
                continue  # the chat route saves the reply after its last frame
            chunk = json.loads(frame.removeprefix("data: "))
            if problem := chunk.get("error"):  # localgate's own, or as the backend sent it
                failed = True
                detail = problem.get("message") if isinstance(problem, dict) else problem
                yield event("error", error={"type": "api_error", "message": str(detail)})
                continue
            finish_reason = (chunk.get("choices") or [{}])[0].get("finish_reason") or finish_reason
            usage = chunk.get("usage") or usage
            delta = extract_delta(chunk)
            if delta:
                text += delta
                yield event(
                    "content_block_delta", index=0, delta={"type": "text_delta", "text": delta}
                )
    finally:
        await frames.aclose()  # a client that hung up stops the backend


def _unsupported(what: str) -> InvalidRequestError:
    return InvalidRequestError(
        f"{what} is not supported on {MESSAGES_PATH} yet. /v1/chat/completions may offer it.",
        code="unsupported_parameter",
    )


def _refuse_unsupported_fields(body: MessagesRequest) -> None:
    for name, value in (body.model_extra or {}).items():
        # Clients send these for "not used". A 0 is a value, although 0 == False.
        if value is None or value is False or value in ("", [], {}, {"type": "disabled"}):
            continue
        if name not in _IGNORED:
            raise _unsupported(f"`{name}`")


def _as_chat(body: MessagesRequest) -> list[ChatMessage]:
    messages = [_message(item, f"messages[{i}]") for i, item in enumerate(body.messages)]
    if body.system:
        messages.insert(0, ChatMessage(role="system", content=_text(body.system, "system")))
    return messages


def _message(item: dict[str, Any], where: str) -> ChatMessage:
    role = item.get("role")
    if role not in _ROLES:
        raise InvalidRequestError(
            f"`{where}.role` must be one of: {', '.join(_ROLES)}. A system prompt goes in `system`."
        )
    return ChatMessage(role=role, content=_text(item.get("content"), f"{where}.content"))


def _text(content: Any, where: str) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise InvalidRequestError(f"`{where}` must be a string or a list of text blocks.")
    # Each block is a passage of its own, often of many lines.
    return "\n\n".join(_block(block, f"{where}[{i}]") for i, block in enumerate(content))


def _block(block: Any, where: str) -> str:
    kind = block.get("type") if isinstance(block, dict) else None
    if kind != "text":
        raise _unsupported(f"`{where}` of type {kind!r}")
    if not isinstance(block.get("text"), str):
        raise InvalidRequestError(f"`{where}.text` must be a string.")
    return str(block["text"])
