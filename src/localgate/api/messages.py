"""``POST /v1/messages`` — Anthropic's Messages API, for tools that only speak that.

``POST /v1/messages/count_tokens`` counts the tokens of such a request without running it.

As on ``/v1/responses``, the request becomes a chat request for the chat route itself, so
a key's limits, failover, the cache, memory and usage records are those of a chat. Only
the answer is translated back: the chunks of a streamed chat become this API's events.

It covers text and the client's own tools. What it can't honour gets a 400 that names it.
Errors have Anthropic's shape, see ``core/errors.py``.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Iterator
from typing import Any, cast

from fastapi import APIRouter, Depends, Header, Request
from fastapi.responses import Response, StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from localgate.api.chat import SSE_HEADERS, chat_completions
from localgate.api.deps import enforce_rate_limit, get_session
from localgate.core.errors import (
    COUNT_TOKENS_PATH,
    MESSAGES_PATH,
    BackendError,
    InvalidRequestError,
)
from localgate.core.key_policy import enforce_key_access
from localgate.core.streaming import DONE, ClosingStreamingResponse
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
    _refuse_unsupported(body.model_extra or {})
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
        **_tools(body),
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
    reply = choice.get("message") or {}
    finish_reason = choice.get("finish_reason")
    text = reply.get("content") or ""
    calls = reply.get("tool_calls") or []
    content = [{"type": "text", "text": text}] if text or not calls else []
    for call in calls:
        try:
            content.append(_tool_use(call))
        except BackendError:
            if finish_reason != "length":
                raise  # else the token limit cut the call off, and nobody can run it
    return {
        **message,
        "content": content,
        "stop_reason": _stop_reason(finish_reason, called=bool(calls)),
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
    _refuse_unsupported(body.model_extra or {})
    messages, tools = _as_chat(body), _tools(body).get("tools")
    model = request.app.state.settings.resolve_model(body.model)
    await enforce_key_access(api_key, body.model, model, session)
    return {"input_tokens": _count_input(messages, tools)}


def _count_input(messages: list[ChatMessage], tools: list[dict[str, Any]] | None) -> int:
    """The text, and as JSON the tools and the arguments of earlier calls."""
    sent = [m.model_dump() for m in messages]
    calls = [call for message in sent for call in message.get("tool_calls") or []]
    parts = [_arguments(call) for call in calls] + ([json.dumps(tools)] if tools else [])
    return count_message_tokens(sent) + sum(count_tokens(part) for part in parts)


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
            "input_tokens": _count_input(chat.messages, (chat.model_extra or {}).get("tools")),
            "output_tokens": 0,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
        },
    }


def _stop_reason(finish_reason: str | None, *, called: bool) -> str:
    if finish_reason == "length":
        return "max_tokens"
    # Not every backend has a finish reason of its own for a tool call.
    return "tool_use" if called else "end_turn"


def _arguments(call: dict[str, Any]) -> str:
    """The arguments of a tool call, or the piece of them in a chunk, as JSON."""
    arguments = (call.get("function") or {}).get("arguments")
    if arguments is None:
        return ""
    return arguments if isinstance(arguments, str) else json.dumps(arguments)


def _input(name: str, arguments: str) -> dict[str, Any]:
    try:
        value = json.loads(arguments or "{}")  # a tool without parameters may get nothing
    except ValueError:
        value = None
    if not isinstance(value, dict):
        raise BackendError(
            f"The model called the tool {name!r} with arguments that are not a JSON object."
        )
    return value


def _tool_use(call: dict[str, Any], arguments: str | None = None) -> dict[str, Any]:
    """A chat's tool call as a content block."""
    name = (call.get("function") or {}).get("name")
    if not name:
        raise BackendError("The backend sent a tool call without the name of the tool.")
    return {
        "type": "tool_use",
        "id": call.get("id") or f"toolu_{uuid.uuid4().hex}",
        "name": name,
        "input": _input(name, _arguments(call) if arguments is None else arguments),
    }


def _usage(message: dict[str, Any], text: str, usage: dict[str, Any] | None) -> dict[str, int]:
    usage = usage or {}
    return {
        **message["usage"],
        "input_tokens": int(usage.get("prompt_tokens") or message["usage"]["input_tokens"]),
        "output_tokens": int(usage.get("completion_tokens") or count_tokens(text)),
    }


def _event(kind: str, **fields: Any) -> str:
    return f"event: {kind}\ndata: {json.dumps({'type': kind, **fields})}\n\n"


class _Content:
    """The content blocks of a streamed reply, one after the other, as events."""

    def __init__(self) -> None:
        self.text = ""
        self.called = False
        self._index = -1  # of the open block
        self._call: dict[str, Any] | None = None  # the open block's first chunk, if a call
        self._arguments = ""

    def add(self, delta: dict[str, Any]) -> Iterator[str]:
        if text := delta.get("content"):
            if self._index < 0 or self._call:
                yield from self._begin({"type": "text", "text": ""}, None)
            self.text += text
            yield self._delta(type="text_delta", text=text)
        for call in delta.get("tool_calls") or []:
            if self._is_new(call):
                yield from self._begin(_tool_use(call, arguments=""), call)
                self.called = True
            if arguments := _arguments(call):
                self._arguments += arguments
                yield self._delta(type="input_json_delta", partial_json=arguments)

    def end(self, finish_reason: str | None) -> Iterator[str]:
        if self._index < 0:
            yield from self._begin({"type": "text", "text": ""}, None)
        yield from self._stop(finish_reason)

    def _is_new(self, call: dict[str, Any]) -> bool:
        """Whether this chunk begins a call. The later ones may leave out the index or the id."""
        if self._call is None:
            return True
        pairs = [(call.get(key), self._call.get(key)) for key in ("index", "id")]
        return any(a != b for a, b in pairs if a not in (None, "") and b not in (None, ""))

    def _begin(self, block: dict[str, Any], call: dict[str, Any] | None) -> Iterator[str]:
        if self._index >= 0:
            yield from self._stop(None)
        self._index += 1
        self._call = call
        self._arguments = ""
        yield _event("content_block_start", index=self._index, content_block=block)

    def _stop(self, finish_reason: str | None) -> Iterator[str]:
        if self._call and finish_reason != "length":
            _tool_use(self._call, self._arguments)  # raises if the client could not read it
        yield _event("content_block_stop", index=self._index)

    def _delta(self, **delta: str) -> str:
        return _event("content_block_delta", index=self._index, delta=delta)


async def _events(message: dict[str, Any], frames: AsyncGenerator[str, None]) -> AsyncIterator[str]:
    """The frames of a streamed chat as the events of a streamed message."""
    content = _Content()
    failed = False
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None

    try:
        yield _event("message_start", message=message)
        async for frame in frames:
            if failed:
                continue  # the chat route saves the reply after its last frame
            try:
                if frame == DONE:
                    for event in content.end(finish_reason):
                        yield event
                    stop_reason = _stop_reason(finish_reason, called=content.called)
                    yield _event(
                        "message_delta",
                        delta={"stop_reason": stop_reason, "stop_sequence": None},
                        usage=_usage(message, content.text, usage),
                    )
                    yield _event("message_stop")
                    continue
                chunk = json.loads(frame.removeprefix("data: "))
                if problem := chunk.get("error"):  # localgate's own, or as the backend sent it
                    detail = problem.get("message") if isinstance(problem, dict) else problem
                    raise BackendError(str(detail))
                choice = (chunk.get("choices") or [{}])[0]
                finish_reason = choice.get("finish_reason") or finish_reason
                usage = chunk.get("usage") or usage
                for event in content.add(choice.get("delta") or {}):
                    yield event
            except BackendError as exc:
                failed = True
                yield _event("error", error={"type": "api_error", "message": exc.message})
    finally:
        await frames.aclose()  # a client that hung up stops the backend


def _unsupported(what: str) -> InvalidRequestError:
    return InvalidRequestError(
        f"{what} is not supported on {MESSAGES_PATH} yet. /v1/chat/completions may offer it.",
        code="unsupported_parameter",
    )


def _refuse_unsupported(fields: dict[str, Any], where: str = "") -> None:
    for name, value in fields.items():
        # Clients send these for "not used". A 0 is a value, although 0 == False.
        if value is None or value is False or value in ("", [], {}, {"type": "disabled"}):
            continue
        if name not in _IGNORED:
            raise _unsupported(f"`{where}{name}`")


def _tools(body: MessagesRequest) -> dict[str, Any]:
    """The tools, and which of them to call, as fields of a chat request."""
    tools = [_tool(item, f"tools[{i}]") for i, item in enumerate(body.tools or [])]
    choice = body.tool_choice or {"type": "auto"}
    kind, name = choice.get("type"), choice.get("name")
    if kind not in ("auto", "any", "tool", "none"):
        raise InvalidRequestError("`tool_choice.type` must be one of: auto, any, tool, none.")
    if kind == "tool" and name not in [tool["function"]["name"] for tool in tools]:
        raise InvalidRequestError("`tool_choice.name` must be the name of one of the `tools`.")
    if kind == "any" and not tools:
        raise InvalidRequestError("`tool_choice` of type 'any' needs `tools`.")
    if kind == "none" or not tools:
        return {}  # Ollama would call them in spite of a `tool_choice` of "none"
    fields: dict[str, Any] = {"tools": tools}
    if kind == "any":
        fields["tool_choice"] = "required"
    elif kind == "tool":
        fields["tool_choice"] = {"type": "function", "function": {"name": name}}
    if choice.get("disable_parallel_tool_use"):
        fields["parallel_tool_calls"] = False
    return fields


def _tool(item: dict[str, Any], where: str) -> dict[str, Any]:
    if item.get("type") not in (None, "custom"):  # one that Anthropic's servers run
        raise _unsupported(f"`{where}` of type {item['type']!r}")
    _required(item, where, name=str, input_schema=dict)
    known = {"type", "name", "description", "input_schema", "strict"}
    _refuse_unsupported({k: v for k, v in item.items() if k not in known}, f"{where}.")
    function = {"name": item["name"], "parameters": item["input_schema"]}
    function |= {k: item[k] for k in ("description", "strict") if item.get(k) is not None}
    return {"type": "function", "function": function}


def _required(block: dict[str, Any], where: str, **fields: type) -> None:
    names: dict[type, str] = {str: "a string", dict: "an object"}
    for name, kind in fields.items():
        if not isinstance(block.get(name), kind):
            raise InvalidRequestError(f"`{where}.{name}` must be {names[kind]}.")


def _as_chat(body: MessagesRequest) -> list[ChatMessage]:
    messages = [
        message
        for i, item in enumerate(body.messages)
        for message in _messages(item, f"messages[{i}]")
    ]
    if body.system:
        messages.insert(0, ChatMessage(role="system", content=_text(body.system, "system")))
    return messages


def _messages(item: dict[str, Any], where: str) -> list[ChatMessage]:
    """One message as those of a chat, where each tool result is a message of its own."""
    role = item.get("role")
    if role not in _ROLES:
        raise InvalidRequestError(
            f"`{where}.role` must be one of: {', '.join(_ROLES)}. A system prompt goes in `system`."
        )
    content, where = item.get("content"), f"{where}.content"
    if not isinstance(content, list):
        return [ChatMessage(role=role, content=_text(content, where))]
    texts: list[str] = []
    calls: list[dict[str, Any]] = []
    results: list[ChatMessage] = []
    for i, block in enumerate(content):
        at = f"{where}[{i}]"
        kind = (role, block.get("type")) if isinstance(block, dict) else None
        if kind == ("assistant", "tool_use"):
            calls.append(_call(block, at))
        elif kind == ("user", "tool_result"):
            results.append(_result(block, at))
        else:
            texts.append(_block(block, at))
    text = "\n\n".join(texts)
    if calls:
        return [ChatMessage.model_validate({"role": role, "content": text, "tool_calls": calls})]
    # A chat has the results right after the calls, so the text of the same turn follows them.
    return [*results, ChatMessage(role=role, content=text)] if texts or not results else results


def _call(block: dict[str, Any], where: str) -> dict[str, Any]:
    _required(block, where, id=str, name=str, input=dict)
    arguments = json.dumps(block["input"], ensure_ascii=False)
    return {
        "id": block["id"],
        "type": "function",
        "function": {"name": block["name"], "arguments": arguments},
    }


def _result(block: dict[str, Any], where: str) -> ChatMessage:
    _required(block, where, tool_use_id=str)
    content = block.get("content")
    text = "" if content is None else _text(content, f"{where}.content")
    # A chat has no field for it, so the model has to read it.
    if block.get("is_error") and not text.lower().startswith("error"):
        text = f"Error: {text}"
    return ChatMessage.model_validate(
        {"role": "tool", "tool_call_id": block["tool_use_id"], "content": text}
    )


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
    _required(block, where, text=str)
    return str(block["text"])
