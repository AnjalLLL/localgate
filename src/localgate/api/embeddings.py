from __future__ import annotations

import base64
import struct

from fastapi import APIRouter, Depends, Request

from localgate.api.deps import require_api_key
from localgate.core.errors import InvalidRequestError, ModelNotFoundError
from localgate.core.key_policy import enforce_model_allowed
from localgate.core.token_counter import count_tokens
from localgate.core.types import (
    EmbeddingData,
    EmbeddingsRequest,
    EmbeddingsResponse,
    Usage,
)
from localgate.db.models import APIKey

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


@router.post("/embeddings", response_model=EmbeddingsResponse)
async def create_embeddings(
    body: EmbeddingsRequest,
    request: Request,
    api_key: APIKey = Depends(require_api_key),
) -> EmbeddingsResponse:
    settings = request.app.state.settings
    pool = request.app.state.pool

    enforce_model_allowed(api_key, body.model)

    texts = body.input if isinstance(body.input, list) else [body.input]
    if not texts:
        raise InvalidRequestError("input must not be empty", param="input")

    if body.model not in (settings.embedding_model, settings.chat_model):
        raise ModelNotFoundError(body.model)

    backend = await pool.acquire(model=settings.embedding_model)
    vectors = await backend.embed(texts, dimensions=body.dimensions)
    if body.dimensions is not None:
        vectors = [vector[: body.dimensions] for vector in vectors]

    prompt_tokens = sum(count_tokens(text) for text in texts)
    return EmbeddingsResponse(
        data=[
            EmbeddingData(
                index=index,
                embedding=_encode(vector, body.encoding_format),
            )
            for index, vector in enumerate(vectors)
        ],
        model=body.model,
        usage=Usage(prompt_tokens=prompt_tokens, total_tokens=prompt_tokens),
    )
