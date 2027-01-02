"""``POST /v1/chat/completions`` — the main OpenAI-compatible endpoint.

The pipeline, in order:

1. Authenticate the key and charge the request against its rate limit (dependencies).
2. Resolve the requested model name through the alias table.
3. Retrieve this session's relevant memory and inject it into the prompt.
4. Serve from the prompt cache, or forward to the configured backend.
5. Persist the turn as history and as embedded memory; summarize if the session is long.
6. Record token usage against the calling key.

Optional, per request: ``"localgate": {"web_search": true}`` searches the web for the
latest user message, adds the numbered sources to the prompt (framed as reference
material, like recalled memory) and returns them as ``localgate.citations`` — on the
response body, or as a final ``choices: []`` chunk when streaming.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from collections.abc import AsyncIterator, Callable, Coroutine
from dataclasses import dataclass
from typing import Any

import httpx
from fastapi import APIRouter, Depends, Header, Request
from fastapi.responses import Response, StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from starlette.background import BackgroundTask

from localgate.api.deps import enforce_rate_limit, get_session
from localgate.backends.base import InferenceBackend
from localgate.config import Settings
from localgate.core import metrics
from localgate.core.backend_pool import FAILOVER_ERRORS, PooledBackend, call_with_failover
from localgate.core.cache import cache_key
from localgate.core.errors import ServiceBusyError, describe_backend_failure
from localgate.core.key_policy import clamp_max_tokens, enforce_key_access
from localgate.core.logging import get_logger
from localgate.core.model_info import apply_default_num_ctx
from localgate.core.scheduler import Lease
from localgate.core.streaming import (
    DONE,
    ClientGone,
    ClosingStreamingResponse,
    extract_delta,
    sse_error,
    sse_event,
    until_disconnected,
    wants_stream_usage,
)
from localgate.core.token_counter import count_message_tokens, count_tokens
from localgate.core.types import ChatCompletionRequest, ChatMessage
from localgate.db.models import APIKey, ConversationMessage
from localgate.db.repositories.conversations import ConversationRepository, SummaryRepository
from localgate.db.repositories.embeddings import EmbeddingRepository
from localgate.db.repositories.usage import UsageRepository
from localgate.memory.chunker import chunk_text
from localgate.memory.context_builder import build_augmented_messages
from localgate.memory.embedder import embed_texts
from localgate.memory.retriever import retrieve_relevant_context
from localgate.memory.summarizer import maybe_summarize
from localgate.web.research import Source, research, sources_message
from localgate.web.search import WebSearchError, chain_from_settings

router = APIRouter(tags=["chat"])
logger = get_logger(__name__)

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    # Nginx buffers proxied responses by default, which would hold the entire stream
    # until it completed and defeat the point of streaming.
    "X-Accel-Buffering": "no",
}


@router.post("/v1/chat/completions")
async def chat_completions(
    body: ChatCompletionRequest,
    request: Request,
    api_key: APIKey = Depends(enforce_rate_limit),
    session: AsyncSession = Depends(get_session),
    x_session_id: str | None = Header(
        default=None,
        description="Groups requests into one conversation for memory. Generated if omitted.",
    ),
) -> Any:
    settings: Settings = request.app.state.settings
    backend: InferenceBackend = request.app.state.backend
    cache = request.app.state.cache
    session_factory: async_sessionmaker[AsyncSession] = request.app.state.session_factory

    session_id = x_session_id or str(uuid.uuid4())
    model = settings.resolve_model(body.model)
    await enforce_key_access(api_key, body.model, model, session)
    user_text = body.latest_user_text()

    extension = _pop_extension(body)
    store = api_key.store_conversations is not False
    messages = (
        await _augment_with_memory(
            session, backend, settings, session_id, api_key.id, user_text, body.messages
        )
        if store
        else body.messages
    )
    web: dict[str, Any] | None = None
    if extension.get("web_search"):
        sources, error = await _web_sources(request, settings, backend, user_text)
        web = {"citations": [s.to_dict() for s in sources]}
        if error:
            web["web_search_error"] = error
        if sources:
            messages = _insert_after_system(
                messages, ChatMessage(role="system", content=sources_message(sources)["content"])
            )
    payload = body.to_backend_payload(messages, model)
    clamp_max_tokens(api_key, payload)
    # Which inference backend(s) serve this model, least busy first. Memory and
    # web search above stay on the primary; only the generation itself is routed.
    targets: list[PooledBackend] = await request.app.state.pool.route(model)
    # Streaming generators run only after the client has received the HTTP status.
    targets[0].backend.validate_chat_request(payload)
    await apply_default_num_ctx(
        payload, targets[0].backend, model, settings.default_num_ctx, request.app.state.model_info
    )

    # Cache entries are tenant-scoped even when two keys submit identical prompts.
    key = cache_key({"_localgate_api_key_id": api_key.id, **payload})
    if _uses_cache(settings, store):
        hit = await cache.get(key)
        if hit is not None:
            metrics.cache_events_total.labels(outcome="hit").inc()
            logger.info("cache_hit", model=model, session_id=session_id)

            # A cache hit still happened *to this session*, so it is still a turn: it
            # must be billed to the key and written into the conversation's history and
            # memory. Returning early without recording would under-report usage (a
            # caller could replay a cached prompt for free) and would silently break the
            # session's memory — the next turn would find no trace that this one
            # occurred. The cache saves the inference, not the bookkeeping.
            cached_text = _assistant_text(hit)
            await _record_turn(
                session_factory=session_factory,
                backend=backend,
                settings=settings,
                api_key_id=api_key.id,
                session_id=session_id,
                model=model,
                user_text=user_text,
                assistant_text=cached_text,
                prompt_tokens=_reported(
                    hit, "prompt_tokens", count_message_tokens(payload["messages"])
                ),
                completion_tokens=_reported(hit, "completion_tokens", count_tokens(cached_text)),
                latency_ms=0,  # no inference happened; that is the whole point
                cached=True,
                store_conversations=store,
            )
            # The entry is shared, also with requests that didn't search, so the
            # sources go into this reply only.
            if body.stream:
                return _replay_cached(
                    hit, model, _web_trailer(web), include_usage=wants_stream_usage(payload)
                )
            return hit if web is None else {**hit, "localgate": web}

        metrics.cache_events_total.labels(outcome="miss").inc()

    started = time.perf_counter()

    if body.stream:
        lease = await targets[0].scheduler.acquire(api_key.id, api_key.max_concurrent)
        return ClosingStreamingResponse(
            _stream_and_record(
                lease=lease,
                targets=targets,
                per_key_limit=api_key.max_concurrent,
                store_conversations=store,
                backend=backend,
                settings=settings,
                cache=cache,
                payload=payload,
                key=key,
                api_key_id=api_key.id,
                session_id=session_id,
                model=model,
                user_text=user_text,
                started=started,
                session_factory=session_factory,
                web=web,
            ),
            media_type="text/event-stream",
            headers=SSE_HEADERS,
            # If the client is gone before the stream even starts, the generator's
            # own cleanup never runs; this frees the slot anyway (release is idempotent).
            background=BackgroundTask(lease.release),
        )

    try:
        response = await call_with_failover(
            targets,
            api_key.id,
            api_key.max_concurrent,
            lambda target: until_disconnected(request, target.backend.chat(payload)),
        )
    except ClientGone:
        return Response(status_code=499)  # nobody is listening; the GPU is freed

    latency_ms = int((time.perf_counter() - started) * 1000)
    assistant_text = _assistant_text(response)

    if _uses_cache(settings, store):
        await cache.set(key, response)

    await _record_turn(
        session_factory=session_factory,
        backend=backend,
        settings=settings,
        api_key_id=api_key.id,
        session_id=session_id,
        model=model,
        user_text=user_text,
        assistant_text=assistant_text,
        prompt_tokens=_reported(
            response, "prompt_tokens", count_message_tokens(payload["messages"])
        ),
        completion_tokens=_reported(response, "completion_tokens", count_tokens(assistant_text)),
        latency_ms=latency_ms,
        store_conversations=store,
    )
    if web is not None:
        response = {**response, "localgate": web}
    return response


def _pop_extension(body: ChatCompletionRequest) -> dict[str, Any]:
    """Remove Localgate's own request options so they never reach the backend."""
    extra = body.model_extra if body.model_extra is not None else {}
    value = extra.pop("localgate", None)
    return value if isinstance(value, dict) else {}


def _insert_after_system(messages: list[ChatMessage], message: ChatMessage) -> list[ChatMessage]:
    leading = 0
    for item in messages:
        if item.role != "system":
            break
        leading += 1
    return [*messages[:leading], message, *messages[leading:]]


async def _web_sources(
    request: Request, settings: Settings, backend: InferenceBackend, question: str
) -> tuple[list[Source], str | None]:
    """Search the web for ``question``. Never raises: chat still answers, just
    without sources, and the reason is reported alongside the response."""
    if not settings.web_search_enabled:
        return [], "web search is disabled on this server (LOCALGATE_WEB_SEARCH_ENABLED)"
    chain = getattr(request.app.state, "search_chain", None)
    try:
        if chain is None:
            chain = chain_from_settings(settings)
            request.app.state.search_chain = chain
        sources = await research(
            question,
            chain,
            backend=backend,
            embedding_model=settings.embedding_model,
            max_sources=settings.web_search_max_sources,
            allow_private=settings.fetch_allow_private,
        )
    except (WebSearchError, ValueError) as exc:
        logger.warning("web_search_failed", error=str(exc))
        return [], str(exc)
    logger.info("web_search_sources", count=len(sources))
    return sources, None


async def _augment_with_memory(
    session: AsyncSession,
    backend: InferenceBackend,
    settings: Settings,
    session_id: str,
    api_key_id: str,
    user_text: str,
    messages: list[ChatMessage],
) -> list[ChatMessage]:
    """Prepend recalled context, or return the messages untouched.

    A failure to *recall* must not fail the request. The user asked a question;
    answering it without memory is a degraded result, but refusing to answer at all
    because the embedding model isn't pulled is a worse one. The failure is logged
    and surfaces in ``/health`` rather than being raised at the caller.
    """
    if not settings.memory_enabled or not user_text:
        return messages

    try:
        retrieved = await retrieve_relevant_context(
            session=session,
            backend=backend,
            session_id=session_id,
            api_key_id=api_key_id,
            query=user_text,
            embedding_model=settings.embedding_model,
            top_k=settings.max_retrieved_chunks,
            min_score=settings.memory_min_score,
        )
        summary = await SummaryRepository(session).latest(session_id, api_key_id)
    except httpx.HTTPError as exc:
        logger.warning(
            "memory_retrieval_failed",
            session_id=session_id,
            embedding_model=settings.embedding_model,
            error=describe_backend_failure(exc, settings.backend_url, settings.backend_type),
        )
        return messages

    if retrieved:
        # Scores are logged because retrieval quality is otherwise impossible to
        # tune: "the model forgot" and "the model recalled the wrong thing" look
        # identical from the outside, and only the scores tell them apart.
        logger.info(
            "memory_retrieved",
            session_id=session_id,
            chunks=len(retrieved),
            top_score=round(retrieved[0].score, 4),
            lowest_score=round(retrieved[-1].score, 4),
        )

    return build_augmented_messages(messages, retrieved, summary.content if summary else None)


def _stream_and_record(
    lease: Lease,
    targets: list[PooledBackend],
    per_key_limit: int | None,
    store_conversations: bool,
    backend: InferenceBackend,
    settings: Settings,
    cache: Any,
    payload: dict[str, Any],
    key: str,
    api_key_id: str,
    session_id: str,
    model: str,
    user_text: str,
    started: float,
    session_factory: async_sessionmaker[AsyncSession],
    web: dict[str, Any] | None = None,
) -> AsyncIterator[str]:
    """Relay the backend's stream to the client, then persist the turn."""
    include_usage = wants_stream_usage(payload)

    async def record(reply: StreamedReply) -> None:
        if (
            _uses_cache(settings, store_conversations)
            and reply.complete
            and reply.text
            and not reply.saw_tool_calls
        ):
            await cache.set(
                key,
                _synthesize_response(
                    reply.text,
                    model,
                    reply.prompt_tokens,
                    reply.completion_tokens,
                    reply.finish_reason,
                    reasoning=reply.reasoning,
                ),
            )
        await _record_turn(
            session_factory=session_factory,
            backend=backend,
            settings=settings,
            api_key_id=api_key_id,
            session_id=session_id,
            model=model,
            user_text=user_text,
            assistant_text=reply.text,
            prompt_tokens=reply.prompt_tokens,
            completion_tokens=reply.completion_tokens,
            latency_ms=int((time.perf_counter() - started) * 1000),
            store_conversations=store_conversations,
        )

    return relay_stream(
        started=started,
        lease=lease,
        targets=targets,
        per_key_limit=per_key_limit,
        api_key_id=api_key_id,
        payload=payload,
        render=lambda chunk: chunk if include_usage else _without_unasked_usage(chunk),
        record=record,
        trailer=_web_trailer(web),
    )


def _web_trailer(web: dict[str, Any] | None) -> dict[str, Any] | None:
    """The last chunk of a stream that searched the web: its sources, or why there are none."""
    if web is None:
        return None
    return {"object": "chat.completion.chunk", "choices": [], "localgate": web}


@dataclass(frozen=True)
class StreamedReply:
    """What a stream produced, for the route to record."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    #: False when the client left or the backend failed before the end.
    complete: bool
    saw_tool_calls: bool
    #: As the backend sent it, or None if it never did.
    finish_reason: str | None
    #: Concatenated ``delta.reasoning`` chunks when the model emitted thinking.
    reasoning: str = ""


async def relay_stream(
    *,
    started: float,
    lease: Lease,
    targets: list[PooledBackend],
    per_key_limit: int | None,
    api_key_id: str,
    payload: dict[str, Any],
    render: Callable[[dict[str, Any]], dict[str, Any] | None],
    record: Callable[[StreamedReply], Coroutine[Any, Any, None]],
    trailer: dict[str, Any] | None = None,
) -> AsyncIterator[str]:
    """Relay a backend's chat stream as server-sent events, then ``record`` the reply.

    ``render`` turns each backend chunk into the one the client gets, or None for
    nothing. ``trailer`` is sent after the last one.

    If the client disconnects mid-stream, the `finally` closes the upstream
    request — so the GPU stops generating for nobody — frees the inference slot,
    and still bills the tokens produced so far.
    """
    assistant_text = ""
    reasoning_parts: list[str] = []
    saw_tool_calls = False
    finish_reason: str | None = None
    finished = False
    current = 0
    counts: dict[str, Any] = {}  # the last chunk that carried a `usage` block
    stream = targets[0].backend.chat_stream(payload)

    try:
        try:
            while True:
                try:
                    async for chunk in stream:
                        text = extract_delta(chunk)
                        # A role or an empty delta can precede the first text.
                        if text and not assistant_text:
                            metrics.time_to_first_token_seconds.labels(
                                model=payload["model"]
                            ).observe(time.perf_counter() - started)
                        assistant_text += text
                        choice = (chunk.get("choices") or [{}])[0]
                        finish_reason = choice.get("finish_reason") or finish_reason
                        delta = choice.get("delta")
                        if isinstance(delta, dict):
                            if delta.get("tool_calls"):
                                saw_tool_calls = True
                            piece = delta.get("reasoning")
                            if isinstance(piece, str) and piece:
                                reasoning_parts.append(piece)
                        if isinstance(chunk.get("usage"), dict):
                            counts = chunk
                        relayed = render(chunk)
                        if relayed is not None:
                            yield sse_event(relayed)
                    break
                except FAILOVER_ERRORS:
                    # Unreachable before the first token: another backend can still
                    # take the whole request. After it, the reply is half-sent.
                    if assistant_text or reasoning_parts or current + 1 >= len(targets):
                        raise
                    lease.release()
                    current += 1
                    lease = await targets[current].scheduler.acquire(api_key_id, per_key_limit)
                    stream = targets[current].backend.chat_stream(payload)
        except httpx.HTTPError as exc:
            spec = targets[current].spec
            metrics.backend_errors_total.labels(backend=spec.name).inc()
            # The 200 and its headers are already on the wire, so this can't become a
            # 502. It has to be reported inside the stream — see core/streaming.py.
            yield sse_error(describe_backend_failure(exc, spec.url, spec.type))
            yield DONE
            return
        except ServiceBusyError as exc:
            yield sse_error(exc.message)
            yield DONE
            return

        if trailer is not None:
            yield sse_event(trailer)
        yield DONE
        finished = True
    finally:
        close = getattr(stream, "aclose", None)
        if close is not None:
            with contextlib.suppress(Exception):
                await close()
        lease.release()
        if not finished and assistant_text:
            # Cut short (client gone, or backend failed midway). Bill what was
            # generated. The surrounding task is being cancelled, so the write runs
            # as its own task — awaiting it here would be cancelled with us. The
            # backend's counts arrive at the end, so this one is an estimate.
            _keep(
                asyncio.ensure_future(
                    record(
                        StreamedReply(
                            text=assistant_text,
                            prompt_tokens=count_message_tokens(payload["messages"]),
                            completion_tokens=count_tokens(assistant_text),
                            complete=False,
                            saw_tool_calls=saw_tool_calls,
                            finish_reason=finish_reason,
                            reasoning="".join(reasoning_parts),
                        )
                    )
                )
            )

    # The client has the whole reply and may hang up now, which cancels this task. The
    # write runs as its own task, so it isn't lost or left holding the database lock.
    write = asyncio.ensure_future(
        record(
            StreamedReply(
                text=assistant_text,
                prompt_tokens=_reported(
                    counts, "prompt_tokens", count_message_tokens(payload["messages"])
                ),
                completion_tokens=_reported(
                    counts, "completion_tokens", count_tokens(assistant_text)
                ),
                complete=True,
                saw_tool_calls=saw_tool_calls,
                finish_reason=finish_reason,
                reasoning="".join(reasoning_parts),
            )
        )
    )
    _keep(write)
    await asyncio.shield(write)


def _without_unasked_usage(chunk: dict[str, Any]) -> dict[str, Any] | None:
    """The chunk as a client that didn't ask for usage expects it.

    localgate asks the backend for token counts on every stream. That adds a final
    chunk with no choices, and on some servers `"usage": null` to all the others.
    """
    if chunk.get("usage") is None:
        return {k: v for k, v in chunk.items() if k != "usage"}
    return chunk if chunk.get("choices") else None


#: Background writes started from cancelled streams, kept referenced until done.
_pending_writes: set[asyncio.Future[Any]] = set()


def _keep(future: asyncio.Future[Any]) -> None:
    _pending_writes.add(future)
    future.add_done_callback(_pending_writes.discard)


async def _record_turn(
    session_factory: async_sessionmaker[AsyncSession],
    backend: InferenceBackend,
    settings: Settings,
    api_key_id: str,
    session_id: str,
    model: str,
    user_text: str,
    assistant_text: str,
    prompt_tokens: int,
    completion_tokens: int,
    latency_ms: int,
    cached: bool = False,
    store_conversations: bool = True,
) -> None:
    """Persist history, memory and usage for one completed exchange. Keys set not
    to store conversations get usage only — no history, no memory.

    This opens its own database session instead of reusing the request-scoped one
    because the streaming path calls it *after* the response body has been sent, by
    which point FastAPI has already torn down the request's dependencies — the
    injected session would be closed.
    """
    async with session_factory() as session:
        if store_conversations:
            convo_repo = ConversationRepository(session)
            await convo_repo.add_message(session_id, api_key_id, "user", user_text)
            reply = await convo_repo.add_message(
                session_id, api_key_id, "assistant", assistant_text
            )
            if settings.memory_enabled and assistant_text:
                await _store_memory(session, backend, settings, reply, user_text)
                await maybe_summarize(session, backend, settings, session_id, api_key_id)

        await UsageRepository(session).record(
            api_key_id=api_key_id,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            cached=cached,
        )

    metrics.tokens_total.labels(model=model, direction="prompt").inc(prompt_tokens)
    metrics.tokens_total.labels(model=model, direction="completion").inc(completion_tokens)


async def _store_memory(
    session: AsyncSession,
    backend: InferenceBackend,
    settings: Settings,
    reply: ConversationMessage,
    user_text: str,
) -> None:
    """Chunk and embed the exchange so a later turn can recall it.

    This runs after the client already has its answer, so a failure costs nothing
    the caller can see. Losing one turn from memory is worth a log line, not a
    failed request.
    """
    exchange = f"User: {user_text}\nAssistant: {reply.content}"
    repo = EmbeddingRepository(session)
    chunks = chunk_text(exchange, settings.chunk_size, settings.chunk_overlap)
    try:
        vectors = await embed_texts(backend, chunks, settings.embedding_model)
        for chunk, vector in zip(chunks, vectors, strict=True):
            await repo.add_chunk(reply.session_id, reply.api_key_id, chunk, vector, commit=False)
        # All chunks or none: the conversation may have been deleted meanwhile.
        await ConversationRepository(session).commit_if_stored(reply.id)
    except httpx.HTTPError as exc:
        logger.warning(
            "memory_write_failed",
            session_id=reply.session_id,
            embedding_model=settings.embedding_model,
            error=describe_backend_failure(exc, settings.backend_url, settings.backend_type),
        )


def _assistant_text(response: dict[str, Any]) -> str:
    return (response.get("choices") or [{}])[0].get("message", {}).get("content", "") or ""


def _reported(response: dict[str, Any], field: str, fallback: int) -> int:
    """Prefer the backend's own token count over our approximation.

    The backend counted with the model's real tokenizer, over the full augmented
    prompt including injected memory. tiktoken's cl100k_base is only a stand-in for
    backends that report nothing. Zero counts as nothing: the Ollama adapter fills
    it in when the server sent no count.
    """
    value = (response.get("usage") or {}).get(field)
    return value if isinstance(value, int) and value > 0 else fallback


def _synthesize_response(
    content: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    finish_reason: str | None,
    reasoning: str = "",
) -> dict[str, Any]:
    """Rebuild a non-streamed body from a stream we just relayed, so it can be cached."""
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning:
        message["reasoning"] = reasoning
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason or "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def _uses_cache(settings: Settings, store_conversations: bool) -> bool:
    """A key that stores no conversations leaves no reply in Redis either."""
    return settings.cache_enabled and (store_conversations or not settings.redis_url)


def _replay_cached(
    response: dict[str, Any],
    model: str,
    trailer: dict[str, Any] | None = None,
    *,
    include_usage: bool = False,
) -> StreamingResponse:
    """Replay a cached completion as SSE frames.

    A cache hit on a request that asked for ``stream: true`` still has to *look*
    like a stream: the client is parsing SSE and blocking on ``[DONE]``. The whole
    body arrives in a single frame, which is honest — there is nothing left to wait
    for. ``trailer`` is sent after it.
    """
    choice = (response.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    content = message.get("content")
    reasoning = message.get("reasoning")
    tool_calls = message.get("tool_calls") or []
    finish_reason = choice.get("finish_reason") or ("tool_calls" if tool_calls else "stop")

    delta: dict[str, Any] = {"role": "assistant"}
    if isinstance(reasoning, str) and reasoning:
        delta["reasoning"] = reasoning
    if content is not None:
        delta["content"] = content
    if tool_calls:
        delta["tool_calls"] = [
            tc if "index" in tc else {"index": idx, **tc} for idx, tc in enumerate(tool_calls)
        ]

    async def replay() -> AsyncIterator[str]:
        yield sse_event(
            {
                "id": response.get("id", f"chatcmpl-{uuid.uuid4().hex}"),
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": delta,
                        "finish_reason": finish_reason,
                    }
                ],
            }
        )
        usage = response.get("usage")
        if include_usage and isinstance(usage, dict):
            yield sse_event({"choices": [], "usage": usage})
        if trailer is not None:
            yield sse_event(trailer)
        yield DONE

    return StreamingResponse(replay(), media_type="text/event-stream", headers=SSE_HEADERS)
