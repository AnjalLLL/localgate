"""Prometheus metrics.

Collectors are defined against a private registry rather than the global default
one. The default registry is process-global state: creating two apps in one
process (which every test that builds an app does) would raise "Duplicated
timeseries in CollectorRegistry" on the second. A registry owned by this module,
cleared per app, keeps the metrics honest and the tests independent.
"""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"

REGISTRY = CollectorRegistry()

# Keep the short default buckets, but distinguish slow local model loads and replies.
_LATENCY_BUCKETS = (*Histogram.DEFAULT_BUCKETS[:-1], 20.0, 30.0, 60.0, 120.0, 300.0)

requests_total = Counter(
    "localgate_requests_total",
    "HTTP requests handled by the gateway.",
    ["method", "path", "status"],
    registry=REGISTRY,
)

request_duration_seconds = Histogram(
    "localgate_request_duration_seconds",
    "End-to-end latency of gateway requests.",
    ["method", "path"],
    buckets=_LATENCY_BUCKETS,
    registry=REGISTRY,
)

time_to_first_token_seconds = Histogram(
    "localgate_time_to_first_token_seconds",
    "Time to the first text in a streamed reply, including the wait for a free slot.",
    ["model"],
    buckets=_LATENCY_BUCKETS,
    registry=REGISTRY,
)

tokens_total = Counter(
    "localgate_tokens_total",
    "Tokens accounted by the gateway, by direction.",
    ["model", "direction"],  # direction: prompt | completion
    registry=REGISTRY,
)

backend_errors_total = Counter(
    "localgate_backend_errors_total",
    "Failed calls to the inference backend.",
    ["backend"],
    registry=REGISTRY,
)

cache_events_total = Counter(
    "localgate_cache_events_total",
    "Prompt cache lookups, by outcome.",
    ["outcome"],  # hit | miss
    registry=REGISTRY,
)

rate_limited_total = Counter(
    "localgate_rate_limited_total",
    "Requests rejected because the calling key exceeded its rate limit.",
    registry=REGISTRY,
)

backend_up = Gauge(
    "localgate_backend_up",
    "1 if the inference backend answered its last health check, else 0.",
    registry=REGISTRY,
)

backend_reachable = Gauge(
    "localgate_backend_reachable",
    "1 if the named inference backend answered its last health check, else 0.",
    ["backend"],
    registry=REGISTRY,
)

inference_active = Gauge(
    "localgate_inference_active",
    "Inference requests currently running on a backend.",
    ["backend"],
    registry=REGISTRY,
)

inference_queued = Gauge(
    "localgate_inference_queued",
    "Inference requests waiting for a free slot.",
    ["backend"],
    registry=REGISTRY,
)

queue_rejected_total = Counter(
    "localgate_queue_rejected_total",
    "Requests turned away with 503 because the queue was full or the wait timed out.",
    ["backend", "reason"],
    registry=REGISTRY,
)


def render() -> bytes:
    """Serialize the current metric values in the Prometheus text format."""
    return generate_latest(REGISTRY)
