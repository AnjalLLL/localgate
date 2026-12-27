"""encoding_format=base64 returns little-endian float32 vectors, OpenAI-style."""

from __future__ import annotations

import base64
import struct

import pytest

from tests.integration.conftest import FakeBackend


def _payload(**extra):
    return {"model": "nomic-embed-text", "input": "hello", **extra}


def test_base64_round_trips_to_the_float_vector(client, fake_backend: FakeBackend):
    float_response = client.post("/v1/embeddings", json=_payload())
    assert float_response.status_code == 200
    vector = float_response.json()["data"][0]["embedding"]
    assert isinstance(vector, list)

    response = client.post("/v1/embeddings", json=_payload(encoding_format="base64"))
    assert response.status_code == 200
    encoded = response.json()["data"][0]["embedding"]
    assert isinstance(encoded, str)
    decoded = struct.unpack(f"<{len(vector)}f", base64.b64decode(encoded))
    assert decoded == pytest.approx(vector)


def test_unknown_encoding_format_is_rejected(client, fake_backend: FakeBackend):
    response = client.post("/v1/embeddings", json=_payload(encoding_format="hex"))
    assert response.status_code == 422
