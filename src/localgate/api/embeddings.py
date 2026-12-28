"""``POST /v1/embeddings`` — exposes the backend's embedding model to clients.

The memory layer calls the backend directly and never goes through this
route. It exists so a client that already points at the gateway can also
embed text through the same base URL and the same API key.
"""

from __future__ import annotations

import base64
import struct

from fastapi import APIRouter, Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from localgate.api.deps import enforce_rate_limit, get_session, require_api_key
from localgate.core import metrics
from localgate.core.backend_pool import PoolExhausted
from localgate.core.errors import InvalidRequestError, ModelNotFoundError
from localgate.core.key_policy import enforce_model_allowed
from localgate.core.token_counter import count_tokens
from localgate.core.types import EmbeddingItem, EmbeddingRequest, EmbeddingResponse, Usage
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


@router.post("/embeddings", response_model=EmbeddingResponse)
async def create_embeddings(
    body: EmbeddingRequest,
    request: Request,
    api_key: APIKey = Depends(require_api_key),
    _rate: None = Depends(enforce_rate_limit),
    session: AsyncSession = Depends(get_session),
) -> EmbeddingResponse:
    settings = request.app.state.settings
    pool = request.app.state.pool

    enforce_model_allowed(api_key, body.model)

    texts = body.input if isinstance(body.input, list) else [body.input]
    if not texts:
        raise InvalidRequestError("input must not be empty", param="input")

    # Route to a backend that actually serves the embedding model when
    # one is configured; otherwise fall back to any healthy backend,
    # which keeps single-backend setups working as before.
    embedding_model = settings.embedding_model
    if body.model not in (embedding_model, settings.chat_model):
        raise ModelNotFoundError(body.model)
    try:
        backend = await pool.acquire(model=embedding_model)
    except PoolExhausted:
        backend = await pool.acquire()

    dimensions = body.dimensions
    vectors = await backend.embed(texts, dimensions=dimensions)
    if dimensions is not None:
        # Backends that cannot truncate natively still return full-length
        # vectors; truncating here keeps the response honest either way.
        vectors = [vector[:dimensions] for vector in vectors]

    prompt_tokens = sum(count_tokens(text) for text in texts)
    metrics.record_tokens(model=body.model, prompt_tokens=prompt_tokens, completion_tokens=0)
    await UsageRepository(session).record(
        api_key_id=api_key.id,
        model=body.model,
        prompt_tokens=prompt_tokens,
        completion_tokens=0,
        endpoint="embeddings",
    )
    await session.commit()

    return EmbeddingResponse(
        data=[
            EmbeddingItem(
                index=index,
                embedding=_encode(vector, body.encoding_format),
            )
            for index, vector in enumerate(vectors)
        ],
        model=body.model,
        usage=Usage(prompt_tokens=prompt_tokens, total_tokens=prompt_tokens),
    )
