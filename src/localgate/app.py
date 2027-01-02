"""FastAPI application factory — wires config, database, backend, memory and routes.

Everything expensive or fallible (opening the database, creating HTTP clients) happens
in the lifespan rather than at import. That keeps ``create_app`` cheap enough for a
test to call once per test, and it means an unreachable database surfaces as a
startup failure instead of an import error with an unreadable traceback.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response
from starlette.datastructures import MutableHeaders
from starlette.requests import Request
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from localgate import __version__
from localgate.backends import available_backends
from localgate.config import Settings, load_settings
from localgate.core.backend_pool import BackendPool
from localgate.core.cache import PromptCache, RedisPromptCache
from localgate.core.db_config_store import (
    _default_config_path,
    is_database_established,
    load_database_url,
)
from localgate.core.errors import ConfigurationError, error_body, install_exception_handlers
from localgate.core.logging import configure_logging, get_logger
from localgate.core.model_info import ModelInfoCache
from localgate.core.netinfo import client_address, is_loopback_host
from localgate.core.rate_limiter import RateLimiter
from localgate.core.tunnel import TunnelManager
from localgate.db.engine import init_models, make_engine, make_session_factory
from localgate.middleware import RequestContextMiddleware

DESCRIPTION = """
An OpenAI-compatible gateway for local LLMs.

Point any OpenAI SDK at this server's `/v1` and authenticate with a localgate API key.
The gateway adds key management, per-key rate limiting, token accounting, and
RAG-backed memory that extends a small model's effective context well past its native
window.

**Authentication.** Client routes (`/v1/*`) take `Authorization: Bearer <api-key>`
or `x-api-key: <api-key>`.
Admin routes (`/admin/*`) take `X-Admin-Key: <admin-key>`.
"""


DASHBOARD_CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
    "connect-src 'self'; media-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'; "
    "form-action 'self'"
)


#: Paths that only `admin_allowed_networks` may reach.
_ADMIN_PREFIXES = ("/admin", "/dashboard", "/docs", "/redoc", "/openapi.json", "/metrics")
#: Files under /dashboard that the public landing and connect pages load.
PUBLIC_ASSETS = frozenset(
    {
        "home.css",
        "home.js",
        "connect.js",
        "font-inter.woff2",
        "font-serif.woff2",
        "font-serif-italic.woff2",
        "font-mono.woff2",
    }
)


def _is_admin_surface(path: str) -> bool:
    if path.startswith("/dashboard/") and path.rsplit("/", 1)[-1] in PUBLIC_ASSETS:
        return False
    return any(path == p or path.startswith(p + "/") for p in _ADMIN_PREFIXES) or (
        path.startswith("/dashboard")
    )


def _untrusted_response(path: str) -> Response:
    message = (
        "The dashboard and admin API are only available from trusted networks "
        "(LOCALGATE_ADMIN_ALLOWED_NETWORKS). The /v1 API works from here with an API key."
    )
    if path.startswith("/dashboard"):
        return HTMLResponse(
            f"<!doctype html><title>localgate</title><p>{message}</p>", status_code=403
        )
    return JSONResponse(
        error_body(message, "permission_error", "untrusted_network"), status_code=403
    )


class TrustedNetworksOnly:
    """The dashboard, /admin, the API docs and /metrics answer only clients on
    `admin_allowed_networks` (this machine, LANs, Tailscale by default). The
    /v1 API — what other devices are given keys for — is unaffected.

    Plain ASGI, like `RequestContextMiddleware`: a `BaseHTTPMiddleware` would stop a hung-up
    client from cancelling its backend call."""

    def __init__(self, app: ASGIApp, settings: Settings) -> None:
        self.app = app
        self.settings = settings

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            request = Request(scope)
            path = request.url.path
            if _is_admin_surface(path) and not self.settings.is_trusted_address(
                client_address(request)
            ):
                await _untrusted_response(path)(scope, receive, send)
                return
        await self.app(scope, receive, send)


class SecurityHeaders:
    """Strict headers on the dashboard and landing page: scripts and styles only from this
    origin (no inline script), no framing, no referrer leakage."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope["path"]

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                if path in ("/", "/connect") or path.startswith("/dashboard"):
                    headers.setdefault("Content-Security-Policy", DASHBOARD_CSP)
                    headers.setdefault("X-Frame-Options", "DENY")
                headers.setdefault("X-Content-Type-Options", "nosniff")
                headers.setdefault("Referrer-Policy", "no-referrer")
            await send(message)

        await self.app(scope, receive, send_with_headers)


async def _advertise(settings: Settings, logger: Any) -> Any:
    """Announce this gateway on the local network; never fail startup over it."""
    from localgate.core.discovery import Advertisement, DiscoveryUnavailable  # noqa: PLC0415
    from localgate.core.netinfo import lan_address  # noqa: PLC0415

    address = lan_address()
    if address is None:
        return None
    advertisement = Advertisement(settings.port, address)
    try:
        await advertisement.start()
    except DiscoveryUnavailable as exc:
        logger.warning("discovery_unavailable", message=str(exc))
        return None
    except Exception as exc:  # noqa: BLE001 — mDNS trouble must not stop the gateway
        logger.warning("discovery_failed", error=str(exc))
        return None
    logger.info("discovery_advertised", address=address, port=settings.port)
    return advertisement


def resolve_database_url(settings: Settings, config_path: Path | None = None) -> str:
    """A database established through the admin UI outranks ``LOCALGATE_DATABASE_URL``.

    The stored URL was connection-tested at the moment it was saved (see
    ``api/config.py``); the one in ``.env`` is just a string someone typed. Preferring
    the tested one is what makes a database "established" rather than merely
    "configured".
    """
    stored = load_database_url(config_path)
    return stored or settings.database_url


def create_app(
    settings: Settings | None = None, database_config_path: Path | None = None
) -> FastAPI:
    """Build the application.

    ``database_config_path`` lets tests point at an isolated (or absent) config file so
    a test run can never pick up the developer's real established database from the
    working directory.
    """
    settings = settings or load_settings()
    config_path = database_config_path or _default_config_path()
    active_database_url = resolve_database_url(settings, config_path)

    configure_logging(settings.log_level, settings.log_format)
    logger = get_logger("localgate")

    if settings.backend_type not in available_backends():
        raise ConfigurationError(
            f"LOCALGATE_BACKEND_TYPE is {settings.backend_type!r}, which is not installed. "
            f"Available backends: {', '.join(available_backends())}."
        )

    for spec in settings.backends:
        if spec.type not in available_backends():
            raise ConfigurationError(
                f"LOCALGATE_BACKENDS: {spec.name!r} has type {spec.type!r}, which is not "
                f"installed. Available backends: {', '.join(available_backends())}."
            )

    if not is_loopback_host(settings.host) and settings.uses_insecure_admin_key:
        raise ConfigurationError(
            f"Refusing to listen on {settings.host} with the default admin key. "
            "This would expose your gateway to the network with a key that is printed in the docs. "
            "Either set LOCALGATE_ADMIN_KEY to a real value (generate one with "
            "`openssl rand -hex 32`), or bind to 127.0.0.1 (the default) for local-only use."
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # One engine, one session factory. Every table — keys, usage, conversations,
        # memory — sits behind it, so establishing a database moves *all* of
        # localgate's data rather than an arbitrary subset of it.
        engine = make_engine(active_database_url)
        await init_models(engine)

        app.state.session_factory = make_session_factory(engine)
        # Every inference backend, each with its own fair queue. The primary also
        # does gateway-internal work (memory embeddings, summaries); with one
        # backend configured it is the only one.
        app.state.pool = BackendPool.from_settings(settings)
        app.state.backend = app.state.pool.primary.backend
        app.state.scheduler = app.state.pool.primary.scheduler
        app.state.rate_limiter = RateLimiter()
        shared: list[Any] = []
        if settings.redis_url:
            # Limits that hold across worker processes (see core/shared_limits.py).
            from localgate.core.shared_limits import (  # noqa: PLC0415
                RedisKeyLeases,
                RedisRateLimiter,
            )

            app.state.rate_limiter = RedisRateLimiter(settings.redis_url)
            leases = RedisKeyLeases(settings.redis_url, ttl=settings.backend_timeout * 2)
            for member in app.state.pool.members:
                member.scheduler.remote = leases
            shared = [app.state.rate_limiter, leases]
        app.state.model_info = ModelInfoCache()
        # The internet address (Cloudflare quick tunnel), switchable from the dashboard;
        # `serve --public` hands over the tunnel it already opened.
        app.state.tunnel = TunnelManager(settings.port)
        initial_tunnel = getattr(app.state, "initial_tunnel", None)
        if initial_tunnel is not None:
            app.state.tunnel.adopt(initial_tunnel)
        if settings.cache_enabled and settings.redis_url:
            app.state.cache = RedisPromptCache(settings.redis_url, settings.cache_ttl_seconds)
            shared.append(app.state.cache)
        else:
            app.state.cache = PromptCache(
                max_entries=settings.cache_max_entries, ttl_seconds=settings.cache_ttl_seconds
            )

        advertisement = await _advertise(settings, logger) if settings.discovery_enabled else None

        logger.info(
            "localgate_started",
            version=__version__,
            backend=settings.backend_type,
            backend_url=settings.backend_url,
            database=active_database_url.split("://", 1)[0],
            database_established=is_database_established(config_path),
            memory_enabled=settings.memory_enabled,
            cache_enabled=settings.cache_enabled,
        )
        if settings.uses_insecure_admin_key:
            logger.warning(
                "insecure_admin_key",
                message=(
                    "LOCALGATE_ADMIN_KEY is still the default placeholder. Anyone who can "
                    "reach /admin can mint API keys. Set a real key before exposing this "
                    "gateway to anything."
                ),
            )

        yield

        # Uvicorn stops accepting connections and drains in-flight requests before
        # running this, so nothing is still using these when they close. That is what
        # makes SIGTERM graceful rather than abrupt.
        if advertisement is not None:
            await advertisement.close()
        app.state.tunnel.stop()
        await app.state.pool.aclose()
        for client in shared:
            await client.aclose()
        await engine.dispose()
        logger.info("localgate_stopped")

    app = FastAPI(
        title="localgate",
        description=DESCRIPTION,
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    app.state.settings = settings
    # Expose the resolved URL separately rather than mutating the settings object,
    # so settings stays immutable and /admin/config reads from this field.
    app.state.active_database_url = active_database_url
    app.state.database_config_path = config_path

    app.add_middleware(RequestContextMiddleware, metrics_enabled=settings.metrics_enabled)
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    install_exception_handlers(app)

    app.add_middleware(TrustedNetworksOnly, settings=settings)
    app.add_middleware(SecurityHeaders)

    from localgate.api import (
        admin_ops,
        audio,
        chat,
        completions,
        config,
        conversations,
        embeddings,
        export,
        health,
        keys,
        messages,
        models,
        responses,
        share,
        usage,
    )
    from localgate.dashboard.routes import mount_connect, mount_dashboard, mount_home

    app.include_router(health.router)
    app.include_router(chat.router)
    app.include_router(audio.router)
    app.include_router(completions.router)
    app.include_router(responses.router)
    app.include_router(messages.router)
    app.include_router(embeddings.router)
    app.include_router(models.router)
    app.include_router(conversations.router)
    app.include_router(usage.self_router)
    app.include_router(keys.router, prefix="/admin")
    app.include_router(usage.router, prefix="/admin")
    app.include_router(config.router, prefix="/admin")
    app.include_router(export.router, prefix="/admin")
    app.include_router(admin_ops.session_router, prefix="/admin")
    app.include_router(admin_ops.router, prefix="/admin")
    app.include_router(share.router, prefix="/admin")

    mount_dashboard(app)
    mount_home(app)
    mount_connect(app)

    return app
