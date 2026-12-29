"""`encoding_format` on `/v1/embeddings`: lists of numbers or base64 strings."""

import base64
import struct

import pytest


@pytest.fixture
def embed(client, auth_headers):
    async def send(**body):
        body = {"input": ["one", "two"], **body}
        return await client.post("/v1/embeddings", headers=auth_headers, json=body)

    return send


async def test_base64_decodes_to_the_same_numbers(embed):
    default = (await embed()).json()["data"]
    as_float = (await embed(encoding_format="float")).json()["data"]
    as_base64 = (await embed(encoding_format="base64")).json()["data"]

    assert as_float == default
    assert len(as_base64) == 2
    for plain, encoded in zip(default, as_base64, strict=True):
        raw = base64.b64decode(encoded["embedding"], validate=True)
        numbers = struct.unpack(f"<{len(raw) // 4}f", raw)
        assert numbers == pytest.approx(plain["embedding"], rel=1e-6, abs=1e-6)


async def test_an_unknown_encoding_format_is_a_clear_error(embed):
    resp = await embed(encoding_format="hex")

    assert resp.status_code == 422
    assert "encoding_format" in resp.json()["error"]["message"]
