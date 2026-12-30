"""``POST /v1/responses`` — OpenAI's Responses API, for tools that only speak that.

The request is translated into a chat request and handed to the chat route itself, so a
key's limits, failover, the cache, memory and usage records are those of a chat. Only the
answer is translated back.

This first version covers text. Whatever it can't honour gets a 400 that names it: a
client that asked for a tool or a stream must not get a plain answer as if it hadn't.
"""

from __future__ import annotations

import time
import uuid
from typing import Any

from fastapi import APIRouter, Depends, Header, Request
from fastapi.responses import Response
from sqlalchemy.ext.asyncio import AsyncSession

from localgate.api.chat import chat_completions
from localgate.api.deps import enforce_rate_limit, get_session
from localgate.core.errors import InvalidRequestError
from localgate.core.token_counter import count_message_tokens, count_tokens
from localgate.core.types import ChatCompletionRequest, ChatMessage, ResponsesRequest
from localgate.db.models import APIKey

router = APIRouter(tags=["responses"])

_ROLES = ("user", "assistant", "system", "developer")


@router.post("/v1/responses")
async def create_response(
    body: ResponsesRequest,
    request: Request,
    api_key: APIKey = Depends(enforce_rate_limit),
    session: AsyncSession = Depends(get_session),
    x_session_id: str | None = Header(
        default=None,
        description="Groups requests into one conversation for memory. Generated if omitted.",
    ),
) -> Any:
    _refuse_unsupported_fields(body)
    chat = ChatCompletionRequest(
        model=body.model,
        messages=_as_chat(body),
        max_tokens=body.max_output_tokens,
        temperature=body.temperature,
    )
    answer = await chat_completions(chat, request, api_key, session, x_session_id)
    if isinstance(answer, Response):
        return answer  # the client is gone
    return _as_response(body, chat, answer, request.app.state.settings.resolve_model(body.model))


def _unsupported(what: str) -> InvalidRequestError:
    return InvalidRequestError(
        f"{what} is not supported on /v1/responses yet. /v1/chat/completions may offer it.",
        code="unsupported_parameter",
    )


def _refuse_unsupported_fields(body: ResponsesRequest) -> None:
    for name, value in (body.model_extra or {}).items():
        # Clients send these for "not used". A 0 is a value, although 0 == False.
        if value is None or value is False or value in ("", [], {}):
            continue
        raise _unsupported(f"`{name}`")


def _as_chat(body: ResponsesRequest) -> list[ChatMessage]:
    items = [{"role": "user", "content": body.input}] if isinstance(body.input, str) else body.input
    if not items:
        raise InvalidRequestError("`input` is an empty list. Send at least one message.")
    messages = [_message(item, f"input[{index}]") for index, item in enumerate(items)]
    if body.instructions:
        messages.insert(0, ChatMessage(role="system", content=body.instructions))
    return messages


def _message(item: dict[str, Any], where: str) -> ChatMessage:
    kind = item.get("type") or "message"
    if kind != "message":
        raise _unsupported(f"`{where}` of type {kind!r}")
    role = item.get("role")
    if role not in _ROLES:
        raise InvalidRequestError(f"`{where}.role` must be one of: {', '.join(_ROLES)}.")
    content = item.get("content")
    if isinstance(content, list):
        content = " ".join(
            _text(part, f"{where}.content[{index}]") for index, part in enumerate(content)
        )
    if not isinstance(content, str):
        raise InvalidRequestError(f"`{where}.content` must be a string or a list of text parts.")
    return ChatMessage(role=role, content=content)


def _text(part: Any, where: str) -> str:
    kind = part.get("type") if isinstance(part, dict) else None
    if kind not in ("input_text", "output_text"):
        raise _unsupported(f"`{where}` of type {kind!r}")
    if not isinstance(part.get("text"), str):
        raise InvalidRequestError(f"`{where}.text` must be a string.")
    return str(part["text"])


def _as_response(
    body: ResponsesRequest, chat: ChatCompletionRequest, answer: dict[str, Any], model: str
) -> dict[str, Any]:
    choice = (answer.get("choices") or [{}])[0]
    text = choice.get("message", {}).get("content") or ""
    # Local models stop for the token limit or because they are done.
    status = "incomplete" if choice.get("finish_reason") == "length" else "completed"

    usage = answer.get("usage") or {}
    input_tokens = int(
        usage.get("prompt_tokens") or count_message_tokens([m.model_dump() for m in chat.messages])
    )
    output_tokens = int(usage.get("completion_tokens") or count_tokens(text))

    return {
        "id": f"resp_{uuid.uuid4().hex}",
        "object": "response",
        "created_at": int(time.time()),
        "status": status,
        "error": None,
        "incomplete_details": {"reason": "max_output_tokens"} if status == "incomplete" else None,
        "instructions": body.instructions,
        "max_output_tokens": body.max_output_tokens,
        "metadata": {},
        "model": model,
        "output": [
            {
                "type": "message",
                "id": f"msg_{uuid.uuid4().hex}",
                "status": status,
                "role": "assistant",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
        "parallel_tool_calls": False,
        "previous_response_id": None,
        "store": False,
        "temperature": body.temperature,
        "tool_choice": "auto",
        "tools": [],
        "top_p": None,
        "usage": {
            "input_tokens": input_tokens,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens": output_tokens,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": input_tokens + output_tokens,
        },
    }
