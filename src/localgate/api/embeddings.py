"""``POST /v1/embeddings`` — exposes the backend's embedding model to clients.

The memory layer calls the backend directly rather than looping back through this
route. It exists so a client that already points an OpenAI SDK at localgate can
embed text through the same base URL and the same key as everything else.
"""

from __future__ import annotations

import base64
import struct
import time

from fastapi import APIRouter, Depends, Request
from fastapi.responses import Response
from sqlalchemy.ext.asyncio import AsyncSession

from localgate.api.deps import enforce_rate_limit, get_session
from localgate.core import metrics
from localgate.core.backend_pool import PooledBackend, call_with_failover
from localgate.core.errors import InvalidRequestError
from localgate.core.key_policy import enforce_key_access
from localgate.core.streaming import ClientGone, until_disconnected
from localgate.core.token_counter import count_tokens
from localgate.core.types import EmbeddingItem, EmbeddingsRequest, EmbeddingsResponse, Usage
from localgate.db.models import APIKey
from localgate.db.repositories.usage import UsageRepository

router = APIRouter(tags=["embeddings"])


def _encode(vector: list[float], encoding_format: str) -> list[float] | str:
    if encoding_format == "base64":
        return base64.b64encode(struct.pack(f"<{len(vector)}f", *vector)).decode("ascii")
    return vector


@router.post("/v1/embeddings", response_model=EmbeddingsResponse)
async def create_embeddings(
    body: EmbeddingsRequest,
    request: Request,
    api_key: APIKey = Depends(enforce_rate_limit),
    session: AsyncSession = Depends(get_session),
) -> EmbeddingsResponse | Response:
    settings = request.app.state.settings
    model = settings.resolve_model(body.model) if body.model else settings.embedding_model
    await enforce_key_access(
        api_key, body.model, model, session, check_model=body.model is not None
    )

    inputs = body.inputs()
    targets = await request.app.state.pool.route(model)

    async def embed_all(target: PooledBackend) -> list[list[float]]:
        if body.dimensions is not None and target.backend.accepts_dimensions:
            return await target.backend.embed_many(inputs, model, dimensions=body.dimensions)
        return await target.backend.embed_many(inputs, model)

    started = time.perf_counter()
    try:
        vectors = await call_with_failover(
            targets,
            api_key.id,
            api_key.max_concurrent,
            lambda target: until_disconnected(request, embed_all(target)),
        )
    except ClientGone:
        return Response(status_code=499)
    latency_ms = int((time.perf_counter() - started) * 1000)

    # Embeddings consume backend capacity like any other call, so they are billed
    # against the key. Leaving them out would let a client embed without limit and
    # would make the usage dashboard under-report the load that key actually caused.
    prompt_tokens = sum(count_tokens(text) for text in inputs)
    await UsageRepository(session).record(
        api_key_id=api_key.id,
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=0,
        latency_ms=latency_ms,
    )
    metrics.tokens_total.labels(model=model, direction="prompt").inc(prompt_tokens)

    # Checked last: the backend did the work, so it is billed even if the size is wrong.
    if body.dimensions is not None:
        for vector in vectors:
            if len(vector) != body.dimensions:
                raise InvalidRequestError(
                    f"'{model}' returned embeddings with {len(vector)} dimensions instead of "
                    f"{body.dimensions}. The model or its backend can't provide that size: "
                    f"ask for {len(vector)}, or leave `dimensions` out.",
                    code="unsupported_dimensions",
                )

    return EmbeddingsResponse(
        model=model,
        data=[
            EmbeddingItem(index=i, embedding=_encode(vector, body.encoding_format))
            for i, vector in enumerate(vectors)
        ],
        usage=Usage(prompt_tokens=prompt_tokens, total_tokens=prompt_tokens),
    )
