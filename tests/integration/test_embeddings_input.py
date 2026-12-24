"""What `/v1/embeddings` accepts as ``input``, and text that looks like a special token."""

import pytest

from localgate.core.token_counter import count_tokens


@pytest.mark.parametrize(
    ("input_", "texts"),
    [
        ("hello world", ["hello world"]),
        (["hello world", "bye"], ["hello world", "bye"]),
        ([15339, 1917], ["hello world"]),
        ([[15339, 1917], [15339]], ["hello world", "hello"]),
        ([100257], ["<|endoftext|>"]),  # a real id whose text tiktoken won't encode by default
    ],
)
async def test_embeddings_accept_every_openai_input_form(client, auth_headers, app, input_, texts):
    resp = await client.post("/v1/embeddings", headers=auth_headers, json={"input": input_})
    assert resp.status_code == 200, resp.text

    body = resp.json()
    expected = [await app.state.backend.embed(text, "m") for text in texts]
    assert [item["embedding"] for item in body["data"]] == expected
    assert body["usage"]["prompt_tokens"] == sum(count_tokens(text) for text in texts)


@pytest.mark.parametrize("input_", [[15339, 100256], [[15339], [-1]]])
async def test_embeddings_reject_an_unknown_token_id(
    client, auth_headers, admin_headers, api_key, input_
):
    resp = await client.post("/v1/embeddings", headers=auth_headers, json={"input": input_})

    assert resp.status_code == 400
    error = resp.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert "cl100k_base" in error["message"]
    usage = (await client.get(f"/admin/usage/{api_key[0]}", headers=admin_headers)).json()
    assert usage["request_count"] == 0


@pytest.mark.parametrize("input_", [["hello", 15339], [["hello"]], [1.5], None])
async def test_embeddings_reject_mixed_and_malformed_input(client, auth_headers, input_):
    resp = await client.post("/v1/embeddings", headers=auth_headers, json={"input": input_})
    assert resp.status_code == 422


async def test_chat_accepts_text_that_spells_out_a_special_token(client, auth_headers):
    resp = await client.post(
        "/v1/chat/completions",
        headers=auth_headers,
        json={
            "model": "fake-model",
            "messages": [{"role": "user", "content": "what is <|endoftext|>?"}],
        },
    )
    assert resp.status_code == 200
