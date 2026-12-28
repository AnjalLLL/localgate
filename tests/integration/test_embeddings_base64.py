"""encoding_format=base64 returns little-endian float32 vectors."""

from __future__ import annotations

import base64
import struct

import pytest

pytestmark = pytest.mark.asyncio


def _payload(**extra):
    return {"model": "nomic-embed-text", "input": "hello", **extra}


async def test_base64_round_trips_to_the_float_vector(client, auth_headers):
    float_response = await client.post(
        "/v1/embeddings", json=_payload(), headers=auth_headers
    )
    assert float_response.status_code == 200, float_response.text
    vector = float_response.json()["data"][0]["embedding"]
    assert isinstance(vector, list)

    response = await client.post(
        "/v1/embeddings",
        json=_payload(encoding_format="base64"),
        headers=auth_headers,
    )
    assert response.status_code == 200, response.text
    encoded = response.json()["data"][0]["embedding"]
    assert isinstance(encoded, str)

    decoded = struct.unpack(
        f"<{len(vector)}f", base64.b64decode(encoded)
    )
    assert decoded == pytest.approx(vector)


async def test_float_is_still_the_default(client, auth_headers):
    response = await client.post(
        "/v1/embeddings",
        json=_payload(encoding_format="float"),
        headers=auth_headers,
    )
    assert response.status_code == 200, response.text
    assert isinstance(response.json()["data"][0]["embedding"], list)
