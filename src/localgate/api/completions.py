"""``POST /v1/completions`` — the legacy text-completion endpoint.

Local backends have largely dropped this route in favour of chat completions, so
localgate implements it by translating the prompt into a single user message and
forwarding it to the chat path, then translating the answer back. That keeps older
clients and LangChain's ``OpenAI`` (non-chat) LLM working against any backend,
including ones that never implemented ``/v1/completions`` at all.

The translation is lossless in the direction that matters — a raw prompt is exactly
what a chat model receives as a lone user turn — but note it means completions get
the model's chat template applied, which is what a local instruct model expects
anyway.

A list of prompts becomes one backend request per prompt, because local backends have
no batch form.

A streamed completion goes through the same relay as a streamed chat, so failover,
disconnects, errors and token counts work the same way; only the chunks differ.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator, Callable
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import Response
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from starlette.background import BackgroundTask

from localgate.api.chat import SSE_HEADERS, StreamedReply, relay_stream
from localgate.api.deps import enforce_rate_limit, get_session
from localgate.core import metrics
from localgate.core.backend_pool import PooledBackend, call_with_failover
from localgate.core.errors import InvalidRequestError
from localgate.core.key_policy import clamp_max_tokens, enforce_key_access
from localgate.core.model_info import apply_default_num_ctx
from localgate.core.scheduler import Lease
from localgate.core.streaming import (
    ClientGone,
    ClosingStreamingResponse,
    extract_delta,
    until_disconnected,
    wants_stream_usage,
)
from localgate.core.token_counter import count_tokens
from localgate.core.types import CompletionChoice, CompletionRequest, CompletionResponse, Usage
from localgate.db.models import APIKey
from localgate.db.repositories.usage import UsageRepository

router = APIRouter(tags=["completions"])


@router.post("/v1/completions", response_model=CompletionResponse)
async def create_completion(
    body: CompletionRequest,
    request: Request,
    api_key: APIKey = Depends(enforce_rate_limit),
    session: AsyncSession = Depends(get_session),
) -> CompletionResponse | Response:
    settings = request.app.state.settings
    model = settings.resolve_model(body.model)
    await enforce_key_access(api_key, body.model, model, session)
    if body.n not in (None, 1):
        raise InvalidRequestError("`n` must be 1 on /v1/completions.", code="unsupported_parameter")
    if body.echo:
        raise InvalidRequestError(
            "`echo` is not supported on /v1/completions.", code="unsupported_parameter"
        )
    if body.best_of not in (None, 1):
        raise InvalidRequestError(
            "`best_of` must be 1 on /v1/completions.", code="unsupported_parameter"
        )
    if body.logprobs is not None:
        raise InvalidRequestError(
            "`logprobs` is not supported on /v1/completions.", code="unsupported_parameter"
        )
    if body.suffix:
        raise InvalidRequestError(
            "`suffix` must be empty on /v1/completions.", code="unsupported_parameter"
        )
    prompts = body.prompts()
    if not prompts:
        raise InvalidRequestError("`prompt` is an empty list. Send at least one prompt.")
    if body.stream and len(prompts) > 1:
        raise InvalidRequestError(
            "Streaming works with one prompt per request. Send each prompt in its own "
            'request, or leave out "stream".'
        )

    payload = body.model_dump(
        exclude_none=True,
        exclude={"prompt", "stream", "n", "echo", "best_of", "logprobs", "suffix"},
    )
    payload |= {"model": model, "messages": _as_chat(prompts[0]), "stream": body.stream}
    clamp_max_tokens(api_key, payload)
    targets = await request.app.state.pool.route(model)
    await apply_default_num_ctx(
        payload, targets[0].backend, model, settings.default_num_ctx, request.app.state.model_info
    )

    started = time.perf_counter()

    if body.stream:
        lease = await targets[0].scheduler.acquire(api_key.id, api_key.max_concurrent)
        return ClosingStreamingResponse(
            _stream_completion(
                lease=lease,
                targets=targets,
                per_key_limit=api_key.max_concurrent,
                api_key_id=api_key.id,
                model=model,
                payload=payload,
                started=started,
                session_factory=request.app.state.session_factory,
            ),
            media_type="text/event-stream",
            headers=SSE_HEADERS,
            # For a client that is gone before the stream starts, as in chat.py.
            background=BackgroundTask(lease.release),
        )

    choices: list[CompletionChoice] = []
    prompt_tokens = completion_tokens = 0
    try:
        # One at a time, each waiting for its own slot: together, a long list would fill
        # the queue, and its last prompts would run into the queue timeout.
        for index, prompt in enumerate(prompts):
            response = await _complete(
                request, targets, api_key, {**payload, "messages": _as_chat(prompt)}
            )
            first = (response.get("choices") or [{}])[0]
            text = first.get("message", {}).get("content", "") or ""
            usage = response.get("usage") or {}
            prompt_tokens += int(usage.get("prompt_tokens") or count_tokens(prompt))
            completion_tokens += int(usage.get("completion_tokens") or count_tokens(text))
            finish_reason = first.get("finish_reason") or "stop"
            choices.append(CompletionChoice(index=index, text=text, finish_reason=finish_reason))
    except ClientGone:
        return Response(status_code=499)
    finally:
        # Also when a later prompt failed: the finished ones used the GPU.
        if choices:
            latency_ms = int((time.perf_counter() - started) * 1000)
            await _record_usage(
                session, api_key.id, model, prompt_tokens, completion_tokens, latency_ms
            )

    return CompletionResponse(
        model=model,
        choices=choices,
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


def _as_chat(prompt: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": prompt}]


async def _complete(
    request: Request, targets: list[PooledBackend], api_key: APIKey, payload: dict[str, Any]
) -> dict[str, Any]:
    return await call_with_failover(
        targets,
        api_key.id,
        api_key.max_concurrent,
        lambda target: until_disconnected(request, target.backend.chat(payload)),
    )


async def _record_usage(
    session: AsyncSession,
    api_key_id: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    latency_ms: int,
) -> None:
    await UsageRepository(session).record(
        api_key_id=api_key_id,
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_ms=latency_ms,
    )
    metrics.tokens_total.labels(model=model, direction="prompt").inc(prompt_tokens)
    metrics.tokens_total.labels(model=model, direction="completion").inc(completion_tokens)


def _stream_completion(
    lease: Lease,
    targets: list[PooledBackend],
    per_key_limit: int | None,
    api_key_id: str,
    model: str,
    payload: dict[str, Any],
    started: float,
    session_factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[str]:
    async def record(reply: StreamedReply) -> None:
        # Its own session: the request's is closed once the response has been sent.
        async with session_factory() as session:
            await _record_usage(
                session,
                api_key_id,
                model,
                reply.prompt_tokens,
                reply.completion_tokens,
                int((time.perf_counter() - started) * 1000),
            )

    return relay_stream(
        started=started,
        lease=lease,
        targets=targets,
        per_key_limit=per_key_limit,
        api_key_id=api_key_id,
        payload=payload,
        render=_completion_chunks(model, include_usage=wants_stream_usage(payload)),
        record=record,
    )


def _completion_chunks(
    model: str, include_usage: bool
) -> Callable[[dict[str, Any]], dict[str, Any] | None]:
    """A translator from chat chunks to the ``text_completion`` chunks of one stream,
    which all share an id. Chunks with nothing for the client, such as the opening
    one that only names the role, are dropped."""
    shared = {
        "id": f"cmpl-{uuid.uuid4().hex}",
        "object": "text_completion",
        "created": int(time.time()),
        "model": model,
    }

    def render(chunk: dict[str, Any]) -> dict[str, Any] | None:
        text = extract_delta(chunk)
        first = (chunk.get("choices") or [{}])[0]
        finish_reason = first.get("finish_reason")
        usage = chunk.get("usage") if include_usage else None
        if not text and not finish_reason and not usage:
            return None
        choices = []
        if text or finish_reason:
            choices = [
                {"index": first.get("index", 0), "text": text, "finish_reason": finish_reason}
            ]
        return {**shared, "choices": choices, **({"usage": usage} if usage else {})}

    return render
