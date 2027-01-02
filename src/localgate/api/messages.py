"""``POST /v1/messages`` — Anthropic's Messages API, for tools that only speak that.

As on ``/v1/responses``, the request becomes a chat request for the chat route itself, so
a key's limits, failover, the cache, memory and usage records are those of a chat.

This first version covers text in one piece. What it can't honour gets a 400 that names
it. Errors have Anthropic's shape, see ``core/errors.py``.
"""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, Depends, Header, Request
from fastapi.responses import Response
from sqlalchemy.ext.asyncio import AsyncSession

from localgate.api.chat import chat_completions
from localgate.api.deps import enforce_rate_limit, get_session
from localgate.core.errors import MESSAGES_PATH, InvalidRequestError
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
    chat = ChatCompletionRequest(
        model=body.model,
        messages=_as_chat(body),
        max_tokens=body.max_tokens,
        temperature=body.temperature,
        top_p=body.top_p,
    )
    answer = await chat_completions(chat, request, api_key, session, x_session_id)
    if isinstance(answer, Response):
        return answer  # the client is gone
    choice = (answer.get("choices") or [{}])[0]
    text = choice.get("message", {}).get("content") or ""
    usage = answer.get("usage") or {}
    return {
        "id": f"msg_{uuid.uuid4().hex}",
        "type": "message",
        "role": "assistant",
        "model": request.app.state.settings.resolve_model(body.model),
        "content": [{"type": "text", "text": text}],
        "stop_reason": "max_tokens" if choice.get("finish_reason") == "length" else "end_turn",
        "stop_sequence": None,
        "usage": {
            "input_tokens": int(
                usage.get("prompt_tokens")
                or count_message_tokens([m.model_dump() for m in chat.messages])
            ),
            "output_tokens": int(usage.get("completion_tokens") or count_tokens(text)),
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
        },
    }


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
