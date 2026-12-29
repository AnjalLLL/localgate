"""Per-key limits: allowed models, max_tokens cap, token quota, expiry, and
editing them through the admin API without reissuing the key."""

from datetime import datetime, timedelta, timezone

import pytest


async def _key(client, admin_headers, **limits) -> tuple[str, dict[str, str]]:
    resp = await client.post(
        "/admin/keys", headers=admin_headers, json={"name": "device", **limits}
    )
    assert resp.status_code == 201, resp.text
    body = resp.json()
    return body["id"], {"Authorization": f"Bearer {body['api_key']}"}


def _chat(model="fake-model", text="hello there", **extra):
    return {"model": model, "messages": [{"role": "user", "content": text}], **extra}


async def test_a_model_outside_the_allowed_list_is_refused(client, admin_headers):
    _, headers = await _key(client, admin_headers, allowed_models=["fake-model"])
    assert (
        await client.post("/v1/chat/completions", headers=headers, json=_chat())
    ).status_code == 200
    refused = await client.post("/v1/chat/completions", headers=headers, json=_chat("big-model"))
    assert refused.status_code == 403
    assert refused.json()["error"]["code"] == "model_not_allowed"


async def test_the_model_listing_shows_only_allowed_models(client, admin_headers, app):
    async def list_models():
        return ["fake-model", "big-model"]

    app.state.backend.list_models = list_models
    _, headers = await _key(client, admin_headers, allowed_models=["fake-model"])
    ids = [m["id"] for m in (await client.get("/v1/models", headers=headers)).json()["data"]]
    assert ids == ["fake-model"]
    assert (await client.get("/v1/models/fake-model", headers=headers)).status_code == 200
    for model in ("big-model", "unknown"):
        response = await client.get(f"/v1/models/{model}", headers=headers)
        assert response.status_code == 404
        error = response.json()["error"]
        assert error["type"] == "not_found_error"
        assert error["code"] == "model_not_found"


async def test_max_tokens_is_capped_and_filled_in(client, admin_headers, app):
    _, headers = await _key(client, admin_headers, max_tokens=64)
    await client.post("/v1/chat/completions", headers=headers, json=_chat(max_tokens=5000))
    assert app.state.backend.calls[-1]["max_tokens"] == 64
    await client.post("/v1/chat/completions", headers=headers, json=_chat())
    assert app.state.backend.calls[-1]["max_tokens"] == 64
    await client.post(
        "/v1/chat/completions",
        headers=headers,
        json=_chat(max_tokens=10, options={"num_predict": 9999}),
    )
    assert app.state.backend.calls[-1]["max_tokens"] == 10
    assert app.state.backend.calls[-1]["options"]["num_predict"] == 64


@pytest.mark.parametrize(
    ("sent", "forwarded"),
    [
        ({"max_completion_tokens": 5000}, {"max_completion_tokens": 64}),
        ({"max_completion_tokens": 10}, {"max_completion_tokens": 10}),
        ({"n_predict": -1}, {"n_predict": 64}),
        ({"options": {"num_predict": -1}}, {"options": {"num_predict": 64}}),
        ({"options": {"num_predict": None}}, {"options": {"num_predict": 64}}),
        ({"options": {"num_predict": 5000.0}}, {"options": {"num_predict": 64}}),
    ],
)
@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/completions"])
async def test_the_cap_holds_under_every_name(client, admin_headers, app, path, sent, forwarded):
    _, headers = await _key(client, admin_headers, max_tokens=64)
    body = {"prompt": "hi"} if path == "/v1/completions" else _chat()
    resp = await client.post(path, headers=headers, json={"model": "fake-model", **body, **sent})
    assert resp.status_code == 200, resp.text
    call = app.state.backend.calls[-1]
    assert call["max_tokens"] == 64
    for name, value in forwarded.items():
        got = call[name]
        assert ({"num_predict": got["num_predict"]} if name == "options" else got) == value


async def test_a_spent_quota_returns_429_until_the_period_resets(client, admin_headers):
    key_id, headers = await _key(client, admin_headers, token_quota=5, quota_period="day")
    first = await client.post(
        "/v1/chat/completions", headers=headers, json=_chat(text="one two three four five six")
    )
    assert first.status_code == 200  # under quota when it started
    over = await client.post("/v1/chat/completions", headers=headers, json=_chat())
    assert over.status_code == 429
    assert over.json()["error"]["code"] == "quota_exceeded"
    assert 1 <= int(over.headers["retry-after"]) <= 24 * 3600

    listed = {k["id"]: k for k in (await client.get("/admin/keys", headers=admin_headers)).json()}
    assert listed[key_id]["tokens_this_period"] >= 5

    # Raising the quota lets the same key straight back in.
    await client.patch(f"/admin/keys/{key_id}", headers=admin_headers, json={"token_quota": 10_000})
    again = await client.post("/v1/chat/completions", headers=headers, json=_chat())
    assert again.status_code == 200


async def test_an_expired_key_is_refused_with_a_clear_reason(client, admin_headers):
    future = (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()
    key_id, headers = await _key(client, admin_headers, expires_at=future)
    # Ending a key now is a patch, not a create: a new key may not be born expired (#137).
    past = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
    patched = await client.patch(
        f"/admin/keys/{key_id}", headers=admin_headers, json={"expires_at": past}
    )
    assert patched.status_code == 200, patched.text
    refused = await client.post("/v1/chat/completions", headers=headers, json=_chat())
    assert refused.status_code == 401
    assert refused.json()["error"]["code"] == "key_expired"
    listed = (await client.get(f"/admin/keys/{key_id}", headers=admin_headers)).json()
    assert listed["expired"] is True


async def test_patch_changes_only_what_it_names_and_null_clears(client, admin_headers):
    key_id, _ = await _key(client, admin_headers, max_tokens=64, token_quota=1000)
    updated = await client.patch(
        f"/admin/keys/{key_id}",
        headers=admin_headers,
        json={"max_tokens": None, "max_concurrent": 1},
    )
    body = updated.json()
    assert (body["max_tokens"], body["token_quota"], body["max_concurrent"]) == (None, 1000, 1)
    still = await client.patch(
        f"/admin/keys/{key_id}", headers=admin_headers, json={"rate_limit_per_min": 7}
    )
    assert still.json()["token_quota"] == 1000 and still.json()["rate_limit_per_min"] == 7


async def test_a_key_holder_sees_its_own_limits(client, admin_headers):
    _, headers = await _key(client, admin_headers, allowed_models=["fake-model"], token_quota=500)
    mine = (await client.get("/v1/usage", headers=headers)).json()
    assert mine["limits"]["allowed_models"] == ["fake-model"]
    assert mine["limits"]["token_quota"] == 500
    assert mine["tokens_this_period"] == 0


async def test_a_key_created_with_a_past_expiry_is_refused(client, admin_headers):
    past = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
    resp = await client.post(
        "/admin/keys", headers=admin_headers, json={"name": "dead", "expires_at": past}
    )
    assert resp.status_code == 422, resp.text
    assert "expires_at must be in the future" in resp.text


async def test_a_patch_may_still_set_a_past_expiry(client, admin_headers):
    future = (datetime.now(timezone.utc) + timedelta(days=7)).isoformat()
    key_id, _ = await _key(client, admin_headers, expires_at=future)
    past = (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat()
    resp = await client.patch(
        f"/admin/keys/{key_id}", headers=admin_headers, json={"expires_at": past}
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["expired"] is True


async def test_a_patch_renames_a_key_and_refuses_a_bad_name(client, admin_headers):
    key_id, _ = await _key(client, admin_headers, max_tokens=50)
    url = f"/admin/keys/{key_id}"

    renamed = await client.patch(url, headers=admin_headers, json={"name": "new"})
    assert renamed.status_code == 200
    assert (renamed.json()["name"], renamed.json()["max_tokens"]) == ("new", 50)

    for bad in (None, "", "x" * 101):
        refused = await client.patch(url, headers=admin_headers, json={"name": bad})
        assert refused.status_code in (400, 422), bad
    assert (await client.get(url, headers=admin_headers)).json()["name"] == "new"
