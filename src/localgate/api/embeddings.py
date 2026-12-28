"""OpenAI-compatible ``POST /v1/embeddings``.

Resolves a single backend through the pool, embeds every input with
that backend's embedding model, and records the call against the
caller's usage. OpenAI sends ``input`` as either one string or a list
of strings; ``body.inputs()`` normalises both.
"""

from __future__ import annotations

import base64
import struct

from fastapi import APIRouter, Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from localgate.api.deps import enforce_rate_limit, get_session
from localgate.core import metrics
from localgate.core.backend_pool import PooledBackend, call_with_failover
from localgate.core.errors import InvalidRequestError
from localgate.core.key_policy import enforce_key_access
from localgate.core.token_counter import count_tokens
from localgate.core.types import EmbeddingItem, EmbeddingsRequest, EmbeddingsResponse, Usage
from localgate.db.models import APIKey
from localgate.db.repositories.usage import UsageRepository

router = APIRouter(tags=["embeddings"])


def _encode(vector: list[float], encoding_format: str) -> list[float] | str:
    """Encode one vector the way the client asked for it.

    ``base64`` is the little-endian float32 byte string OpenAI returns,
    which is what the OpenAI SDKs decode back into floats.
    """
    if encoding_format == "base64":
        packed = struct.pack(f"<{len(vector)}f", *vector)
        return base64.b64encode(packed).decode("ascii")
    return vector


@router.post("/v1/embeddings", response_model=EmbeddingsResponse)
async def create_embeddings(
    body: EmbeddingsRequest,
    request: Request,
    api_key: APIKey = Depends(enforce_rate_limit),
    session: AsyncSession = Depends(get_session),
) -> EmbeddingsResponse:
    settings = request.app.state.settings
    pool = request.app.state.pool

    # Only the configured embedding model is served, whatever name the
    # client asks for; the response reports the resolved model.
    model = settings.embedding_model

    await enforce_key_access(
        api_key, body.model, model, session, check_model=body.model != model
    )

    inputs = body.inputs()
    if not inputs:
        raise InvalidRequestError("input must not be empty", param="input")

    targets = await pool.route(model)

    async def embed_all(backend: PooledBackend) -> list[list[float]]:
        return await backend.embed(inputs, dimensions=body.dimensions)

    vectors = await call_with_failover(
        targets, embed_all, pool=pool, request_id=request.state.request_id
    )

    # Billing counts input tokens only; an embedding call has no
    # completion side, so the usage row leaves those columns at zero.
    prompt_tokens = sum(count_tokens(text) for text in inputs)
    await UsageRepository(session).record(
        api_key_id=api_key.id,
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=0,
        endpoint="embeddings",
    )
    await session.commit()
    metrics.tokens_total.labels(model=model, kind="prompt").inc(prompt_tokens)

    # OpenAI honours ``dimensions`` by shortening the vector; only some
    # backends do that themselves, so trim here too when needed.
    if body.dimensions is not None:
        vectors = [vector[: body.dimensions] for vector in vectors]

    return EmbeddingsResponse(
        model=model,
        data=[
            EmbeddingItem(
                index=index,
                embedding=_encode(vector, body.encoding_format),
            )
            for index, vector in enumerate(vectors)
        ],
        usage=Usage(prompt_tokens=prompt_tokens, total_tokens=prompt_tokens),
    )
