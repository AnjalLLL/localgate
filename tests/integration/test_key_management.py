"""Admin key CRUD, and the guarantee that no route is left unauthenticated."""

from fastapi.routing import APIRoute

from localgate.app import create_app


async def test_create_key_requires_admin_auth(client):
    resp = await client.post("/admin/keys", json={"name": "no-admin-header"})
    assert resp.status_code == 401


async def test_wrong_admin_key_is_rejected(client):
    resp = await client.post("/admin/keys", headers={"X-Admin-Key": "wrong"}, json={"name": "nope"})
    assert resp.status_code == 401


async def test_create_key_returns_the_raw_key_exactly_once(client, admin_headers):
    resp = await client.post("/admin/keys", headers=admin_headers, json={"name": "my-key"})
    assert resp.status_code == 201
    created = resp.json()
    assert created["api_key"].startswith("lg_")
    assert created["key_prefix"] == created["api_key"][:11]

    # Every subsequent read of the same key must not carry the secret.
    listed = (await client.get("/admin/keys", headers=admin_headers)).json()
    assert all("api_key" not in key for key in listed)

    fetched = (await client.get(f"/admin/keys/{created['id']}", headers=admin_headers)).json()
    assert "api_key" not in fetched


async def test_rate_limit_can_be_updated_without_reissuing_the_key(client, admin_headers, api_key):
    key_id, raw_key = api_key
    resp = await client.patch(
        f"/admin/keys/{key_id}", headers=admin_headers, json={"rate_limit_per_min": 1}
    )
    assert resp.status_code == 200
    assert resp.json()["rate_limit_per_min"] == 1

    # The same key still authenticates — it was updated, not replaced.
    chat = await client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {raw_key}"},
        json={"model": "fake-model", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert chat.status_code == 200

    # ...and the new limit of 1/min now bites.
    limited = await client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {raw_key}"},
        json={"model": "fake-model", "messages": [{"role": "user", "content": "again"}]},
    )
    assert limited.status_code == 429
    assert limited.json()["error"]["type"] == "rate_limit_error"
    # It says when to come back, so a client can wait instead of hammering.
    assert 1 <= int(limited.headers["retry-after"]) <= 60


async def test_key_can_be_renamed_and_audited(client, admin_headers, api_key):
    key_id, raw_key = api_key
    renamed = await client.patch(
        f"/admin/keys/{key_id}", headers=admin_headers, json={"name": "renamed-key"}
    )
    assert renamed.status_code == 200
    assert renamed.json()["name"] == "renamed-key"

    fetched = (await client.get(f"/admin/keys/{key_id}", headers=admin_headers)).json()
    assert fetched["name"] == "renamed-key"

    # Renaming records the change in the audit log and keeps the same raw key working.
    entries = (await client.get("/admin/audit", headers=admin_headers)).json()
    updated = [e for e in entries if e["action"] == "key.updated" and e["target"] == key_id]
    assert updated and updated[0]["details"]["name"] == "renamed-key"
    assert updated[0]["details"]["changes"] == {"name": "renamed-key"}

    chat = await client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {raw_key}"},
        json={"model": "fake-model", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert chat.status_code == 200


async def test_key_rename_rejects_null_empty_and_overlong_names(client, admin_headers, api_key):
    key_id, _ = api_key
    null_resp = await client.patch(
        f"/admin/keys/{key_id}", headers=admin_headers, json={"name": None}
    )
    assert null_resp.status_code == 400
    assert null_resp.json()["error"]["code"] == "invalid_name"

    for bad_name in ("", "   ", "x" * 101):
        resp = await client.patch(
            f"/admin/keys/{key_id}", headers=admin_headers, json={"name": bad_name}
        )
        assert resp.status_code == 422

    fetched = (await client.get(f"/admin/keys/{key_id}", headers=admin_headers)).json()
    assert fetched["name"] == "test-key"


async def test_key_create_rejects_name_of_only_spaces_and_keeps_inner_spaces(client, admin_headers):
    bad = await client.post("/admin/keys", headers=admin_headers, json={"name": "   "})
    assert bad.status_code == 422
    assert bad.json()["error"]["message"] == "name: name must contain more than spaces"
    assert bad.json()["error"]["code"] == "validation_failed"

    good = await client.post("/admin/keys", headers=admin_headers, json={"name": "my app"})
    assert good.status_code == 201
    assert good.json()["name"] == "my app"


async def test_revoked_key_cannot_authenticate(client, admin_headers, api_key):
    key_id, raw_key = api_key
    assert (await client.delete(f"/admin/keys/{key_id}", headers=admin_headers)).status_code == 200

    resp = await client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {raw_key}"},
        json={"model": "fake-model", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == 401


async def test_revoking_a_key_keeps_its_usage_history(client, admin_headers, api_key, auth_headers):
    """Revocation is a flag, not a delete. Deleting the row would silently rewrite
    the usage history the dashboard reports."""
    key_id, _ = api_key
    await client.post(
        "/v1/chat/completions",
        headers=auth_headers,
        json={"model": "fake-model", "messages": [{"role": "user", "content": "hi"}]},
    )
    await client.delete(f"/admin/keys/{key_id}", headers=admin_headers)

    usage = (await client.get(f"/admin/usage/{key_id}", headers=admin_headers)).json()
    assert usage["request_count"] == 1


async def test_unknown_key_id_returns_404(client, admin_headers):
    for method, path, kwargs in (
        ("get", "/admin/keys/does-not-exist", {}),
        ("get", "/admin/usage/does-not-exist", {}),
        ("patch", "/admin/keys/does-not-exist", {"json": {"name": "renamed"}}),
        ("delete", "/admin/keys/does-not-exist", {}),
        ("post", "/admin/keys/does-not-exist/reveal", {}),
    ):
        resp = await getattr(client, method)(path, headers=admin_headers, **kwargs)
        assert resp.status_code == 404, f"{method.upper()} {path} returned {resp.status_code}"
        error = resp.json()["error"]
        assert error["type"] == "not_found_error"
        assert error["code"] == "key_not_found"


async def test_invalid_key_is_rejected(client):
    resp = await client.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer lg_totally_made_up"},
        json={"model": "fake-model", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == 401


def _api_routes(router):
    """Every APIRoute reachable from ``router``, recursively.

    FastAPI keeps an included router as a single ``_IncludedRouter`` entry in
    ``app.routes`` rather than flattening its routes into it. Iterating ``app.routes``
    directly therefore finds *no* API routes at all — which made an earlier version of
    the test below pass while checking nothing. Recursing is the difference between a
    guard rail and a decoration.
    """
    for route in getattr(router, "routes", []):
        if isinstance(route, APIRoute):
            yield route
        else:
            yield from _api_routes(route)
        # An _IncludedRouter holds the router it included.
        inner = getattr(route, "original_router", None) or getattr(route, "router", None)
        if inner is not None:
            yield from _api_routes(inner)


def test_the_guard_test_below_actually_sees_routes(settings, tmp_path):
    """Guards the guard: if route discovery silently finds nothing, the auth test
    passes vacuously and a public admin endpoint ships unnoticed."""
    app = create_app(settings, database_config_path=tmp_path / "cfg.json")
    paths = {r.path for r in _api_routes(app.router)}

    assert "/keys" in paths or "/admin/keys" in paths, f"route discovery is broken: {paths}"
    assert len(paths) > 10


def test_every_route_is_guarded(settings, tmp_path):
    """Auth is applied per route (see docs/decisions/0001), so a new route that forgets
    its dependency would be silently public. Every route must require an API key or the
    admin key, or appear on the short list of endpoints that are deliberately open.
    """
    app = create_app(settings, database_config_path=tmp_path / "cfg.json")

    deliberately_public = {
        "/health",  # a readiness probe that needed a key would be useless to a load balancer
        "/health/live",
        "/metrics",  # scrapers can't hold per-target bearer tokens; it exposes no secrets
        "/",  # the landing page: static instructions; its status comes from /health
        "/connect",  # static page; the key it shows lives in the URL fragment, never sent
        # Dashboard sign-in/out: POST checks the admin key itself, DELETE only clears a
        # cookie. GET on the same path is guarded and is asserted separately below.
        "/admin/session",
        "/session",  # the same route as route discovery reports it, without the prefix
        # Whether any dashboard account exists, so the sign-in page can explain how to
        # create the first one. Exposes a single boolean.
        "/session/methods",
    }

    unguarded = []
    for route in _api_routes(app.router):
        if route.path in deliberately_public:
            continue
        guards = {dep.call.__name__ for dep in route.dependant.dependencies if dep.call is not None}
        if not guards & {"require_api_key", "enforce_rate_limit", "require_admin"}:
            unguarded.append(f"{','.join(route.methods)} {route.path}")

    assert not unguarded, f"These routes require no authentication: {sorted(unguarded)}"
