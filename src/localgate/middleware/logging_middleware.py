"""Request context: correlation IDs, access logs, and request metrics.

This is the only middleware localgate installs. Authentication, rate limiting and
token accounting are FastAPI dependencies instead, because each needs the resolved
API key and the parsed body — things a middleware would have to re-derive by hand.
See docs/decisions/0001-dependencies-over-middleware.md.
"""

from __future__ import annotations

import time
import uuid

from starlette.datastructures import Headers, MutableHeaders
from starlette.requests import Request
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from localgate.core import metrics
from localgate.core.logging import bind_request_id, get_logger

logger = get_logger("localgate.request")

REQUEST_ID_HEADER = "X-Request-ID"


class RequestContextMiddleware:
    """Tag every request with an id, log its outcome, and record its metrics.

    A plain ASGI middleware, not a `BaseHTTPMiddleware`: behind one, `request.is_disconnected()`
    never turns true, so a client that hangs up on a non-streamed reply could not stop the
    backend call (see `until_disconnected` in `core/streaming.py`).
    """

    def __init__(self, app: ASGIApp, metrics_enabled: bool = True) -> None:
        self.app = app
        self.metrics_enabled = metrics_enabled

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        # Honour an inbound id if there is one, so a request traced through a proxy
        # or another service keeps a single identity across all of their logs.
        request = Request(scope)
        request_id = Headers(scope=scope).get(REQUEST_ID_HEADER) or uuid.uuid4().hex[:16]
        bind_request_id(request_id)
        request.state.request_id = request_id

        started = time.perf_counter()
        responded = False

        async def send_with_id(message: Message) -> None:
            nonlocal responded
            if message["type"] == "http.response.start" and not responded:
                responded = True
                elapsed = time.perf_counter() - started
                status = message["status"]
                self._record(request, status, elapsed)
                MutableHeaders(scope=message)[REQUEST_ID_HEADER] = request_id
                logger.info(
                    "request_completed",
                    method=request.method,
                    path=request.url.path,
                    status=status,
                    duration_ms=round(elapsed * 1000, 2),
                )
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        except Exception:
            if not responded:
                # The exception handlers will turn this into a 5xx response, but without
                # this branch the access log and the metric would never record that the
                # request happened at all.
                elapsed = time.perf_counter() - started
                self._record(request, 500, elapsed)
                logger.exception(
                    "request_failed",
                    method=request.method,
                    path=request.url.path,
                    duration_ms=round(elapsed * 1000, 2),
                )
            raise

    def _record(self, request: Request, status_code: int, elapsed: float) -> None:
        if not self.metrics_enabled:
            return
        path = route_template(request)
        metrics.requests_total.labels(
            method=request.method, path=path, status=str(status_code)
        ).inc()
        metrics.request_duration_seconds.labels(method=request.method, path=path).observe(elapsed)


UNMATCHED = "<unmatched>"


def route_template(request: Request) -> str:
    """The low-cardinality label for a request's path.

    Two failure modes to avoid, both of which end with Prometheus running out of memory:

    * **Concrete ids.** Labelling with the raw path mints a new time series per session
      id. So path parameters are folded back into their placeholders:
      ``/v1/conversations/abc123`` becomes ``/v1/conversations/{session_id}``.

    * **Unmatched paths.** A scanner probing ``/wp-admin``, ``/.env``, ``/phpmyadmin``
      would otherwise create a series per URL it tries. Anything that matched no route
      is labelled ``<unmatched>``.

    Reconstructing from the concrete path rather than reading ``route.path`` is
    deliberate: FastAPI reports an included router's route with its *un-prefixed* path
    (``/keys``, not ``/admin/keys``), which would silently merge admin metrics with any
    same-named public route.
    """
    route = request.scope.get("route")
    if route is None:
        return UNMATCHED

    params = request.scope.get("path_params") or {}
    if not params:
        return request.url.path

    # A trailing {name:path} captures the entire suffix, including any slashes.
    # Remove it as a unit so a model named "models" cannot replace the static prefix.
    path = request.scope["path"]
    placeholders = {}
    for name, value in params.items():
        if route.path.endswith(f"{{{name}:path}}"):
            path = path.removesuffix(f"/{value}") + f"/{{{name}}}"
        else:
            placeholders[str(value)] = "{" + name + "}"
    return "/".join(placeholders.get(segment, segment) for segment in path.split("/"))
