"""``POST /v1/responses`` — OpenAI's Responses API, for tools that only speak that.

The request is translated into a chat request and handed to the chat route itself, so a
key's limits, failover, the cache, memory and usage records are those of a chat. Only the
answer is translated back: the chunks of a streamed chat become this API's events.

This first version covers text and inline images. Whatever it can't honour gets a 400 that names
it: a client that asked for a tool must not get a plain answer as if it hadn't.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncGenerator, AsyncIterator
from typing import Any, cast

from fastapi import APIRouter, Depends, Header, Request
from fastapi.responses import Response, StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from localgate.api.chat import SSE_HEADERS, chat_completions
from localgate.api.deps import enforce_rate_limit, get_session
from localgate.core.errors import InvalidRequestError
from localgate.core.streaming import DONE, ClosingStreamingResponse, extract_delta
from localgate.core.token_counter import count_message_tokens, count_tokens
from localgate.core.types import ChatCompletionRequest, ChatMessage, ResponsesRequest
from localgate.db.models import APIKey

router = APIRouter(tags=["responses"])

_ROLES = ("user", "assistant", "system", "developer")
#: Fields that say something about the request but don't change the answer.
_IGNORED = frozenset({"metadata", "user", "prompt_cache_key", "safety_identifier"})
#: Default values that clients routinely send and that change nothing.
_NOOP_DEFAULTS: dict[str, tuple[Any, ...]] = {
    "truncation": ("disabled",),
    "tool_choice": ("auto", "none"),
    "service_tier": ("auto",),
    "text": ({"format": {"type": "text"}},),
}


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
    # The last event carries the counts, so the chat route has to pass them on.
    streaming: dict[str, Any] = (
        {"stream": True, "stream_options": {"include_usage": True}} if body.stream else {}
    )
    chat = ChatCompletionRequest(
        model=body.model,
        messages=_as_chat(body),
        max_tokens=body.max_output_tokens,
        temperature=body.temperature,
        top_p=body.top_p,
        **streaming,
    )
    answer = await chat_completions(chat, request, api_key, session, x_session_id)
    response = _new_response(body, request.app.state.settings.resolve_model(body.model))
    if isinstance(answer, StreamingResponse):
        chunks = cast(AsyncGenerator[str, None], answer.body_iterator)
        return ClosingStreamingResponse(
            _events(response, chat, chunks),
            media_type="text/event-stream",
            headers=SSE_HEADERS,
            background=answer.background,
        )
    if isinstance(answer, Response):
        return answer  # the client is gone
    choice = (answer.get("choices") or [{}])[0]
    text = choice.get("message", {}).get("content") or ""
    return _finished(response, chat, text, choice.get("finish_reason"), answer.get("usage"))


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
        if name in _IGNORED:
            continue
        if name == "parallel_tool_calls" and value is True:
            continue
        if value in _NOOP_DEFAULTS.get(name, ()):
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
        content = _content_parts(content, where)
    if not isinstance(content, (str, list)):
        raise InvalidRequestError(f"`{where}.content` must be a string or a list of content parts.")
    return ChatMessage(role=role, content=content)


def _content_parts(parts: list[Any], where: str) -> str | list[dict[str, Any]]:
    """Turn Responses content parts into chat content, keeping text-only messages as strings."""
    translated = [_part(part, f"{where}.content[{index}]") for index, part in enumerate(parts)]
    if all(part["type"] == "text" for part in translated):
        return " ".join(part["text"] for part in translated)
    return translated


def _part(part: Any, where: str) -> dict[str, Any]:
    kind = part.get("type") if isinstance(part, dict) else None
    if kind in ("input_text", "output_text"):
        if not isinstance(part.get("text"), str):
            raise InvalidRequestError(f"`{where}.text` must be a string.")
        return {"type": "text", "text": part["text"]}
    if kind == "input_image":
        if part.get("file_id"):
            raise InvalidRequestError(
                f"`{where}.file_id` is not supported: localgate has no file storage.",
                code="unsupported_parameter",
            )
        url = part.get("image_url")
        if not isinstance(url, str) or not url.strip():
            raise InvalidRequestError(f"`{where}.image_url` must be a non-empty string.")
        image: dict[str, Any] = {"url": url}
        detail = part.get("detail")
        if detail is not None:
            if not isinstance(detail, str):
                raise InvalidRequestError(f"`{where}.detail` must be a string.")
            if detail:
                image["detail"] = detail
        return {"type": "image_url", "image_url": image}
    raise _unsupported(f"`{where}` of type {kind!r}")


def _new_response(body: ResponsesRequest, model: str) -> dict[str, Any]:
    """The reply before any of its text is there."""
    metadata = (body.model_extra or {}).get("metadata")
    return {
        "id": f"resp_{uuid.uuid4().hex}",
        "object": "response",
        "created_at": int(time.time()),
        "status": "in_progress",
        "error": None,
        "incomplete_details": None,
        "instructions": body.instructions,
        "max_output_tokens": body.max_output_tokens,
        "metadata": {} if metadata is None else metadata,
        "model": model,
        "output": [],
        "parallel_tool_calls": False,
        "previous_response_id": None,
        "store": False,
        "temperature": body.temperature,
        "tool_choice": "auto",
        "tools": [],
        "top_p": body.top_p,
        "usage": None,
    }


def _finished(
    response: dict[str, Any],
    chat: ChatCompletionRequest,
    text: str,
    finish_reason: str | None,
    usage: dict[str, Any] | None,
) -> dict[str, Any]:
    # Local models stop for the token limit or because they are done.
    status = "incomplete" if finish_reason == "length" else "completed"
    usage = usage or {}
    input_tokens = int(
        usage.get("prompt_tokens") or count_message_tokens([m.model_dump() for m in chat.messages])
    )
    output_tokens = int(usage.get("completion_tokens") or count_tokens(text))
    return {
        **response,
        "status": status,
        "incomplete_details": {"reason": "max_output_tokens"} if status == "incomplete" else None,
        "output": [_message_item(response, status, [_text_part(text)])],
        "usage": {
            "input_tokens": input_tokens,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens": output_tokens,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": input_tokens + output_tokens,
        },
    }


def _message_item(
    response: dict[str, Any], status: str, content: list[dict[str, Any]]
) -> dict[str, Any]:
    return {
        "type": "message",
        "id": response["id"].replace("resp_", "msg_"),
        "status": status,
        "role": "assistant",
        "content": content,
    }


def _text_part(text: str) -> dict[str, Any]:
    return {"type": "output_text", "text": text, "annotations": []}


async def _events(
    response: dict[str, Any], chat: ChatCompletionRequest, frames: AsyncGenerator[str, None]
) -> AsyncIterator[str]:
    """The frames of a streamed chat as the events of a streamed response."""
    count = 0

    def event(kind: str, **fields: Any) -> str:
        nonlocal count
        data = {"type": f"response.{kind}", "sequence_number": count, **fields}
        count += 1
        return f"event: {data['type']}\ndata: {json.dumps(data)}\n\n"

    item = _message_item(response, "in_progress", [])
    in_item = {"output_index": 0, "item_id": item["id"], "content_index": 0}
    text = ""
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None
    try:
        yield event("created", response=response)
        yield event("in_progress", response=response)
        yield event("output_item.added", output_index=0, item=item)
        yield event("content_part.added", **in_item, part=_text_part(""))
        async for frame in frames:
            if response["status"] == "failed":
                continue
            if frame == DONE:
                done = _finished(response, chat, text, finish_reason, usage)
                [item] = done["output"]
                yield event("output_text.done", **in_item, text=text, logprobs=[])
                yield event("content_part.done", **in_item, part=item["content"][0])
                yield event("output_item.done", output_index=0, item=item)
                yield event(done["status"], response=done)
                continue  # the chat route saves the reply after its last frame
            chunk = json.loads(frame.removeprefix("data: "))
            if problem := chunk.get("error"):  # localgate's own, or as the backend sent it
                message = problem.get("message") if isinstance(problem, dict) else problem
                error = {"code": "server_error", "message": str(message)}
                item = _message_item(response, "incomplete", [_text_part(text)])
                response = {**response, "status": "failed", "error": error, "output": [item]}
                yield event("failed", response=response)
                continue
            finish_reason = (chunk.get("choices") or [{}])[0].get("finish_reason") or finish_reason
            usage = chunk.get("usage") or usage
            delta = extract_delta(chunk)
            if delta:
                text += delta
                yield event("output_text.delta", **in_item, delta=delta, logprobs=[])
    finally:
        await frames.aclose()  # a client that hung up stops the backend
