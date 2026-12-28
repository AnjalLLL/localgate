"""Latency histograms retain resolution for slow local inference."""

import pytest
from prometheus_client import Histogram

from localgate.core import metrics


@pytest.mark.parametrize(
    ("histogram", "metric_name", "labels"),
    [
        (
            metrics.request_duration_seconds,
            "localgate_request_duration_seconds",
            {"method": "TEST", "path": "/latency-buckets-test"},
        ),
        (
            metrics.time_to_first_token_seconds,
            "localgate_time_to_first_token_seconds",
            {"model": "latency-buckets-test"},
        ),
    ],
)
def test_latency_histograms_distinguish_slow_requests(
    histogram: Histogram, metric_name: str, labels: dict[str, str]
) -> None:
    try:
        histogram.labels(**labels).observe(45)
        bucket = f"{metric_name}_bucket"
        assert metrics.REGISTRY.get_sample_value(bucket, {**labels, "le": "30.0"}) == 0
        assert metrics.REGISTRY.get_sample_value(bucket, {**labels, "le": "60.0"}) == 1
        assert metrics.REGISTRY.get_sample_value(bucket, {**labels, "le": "300.0"}) == 1
        assert metrics.REGISTRY.get_sample_value(bucket, {**labels, "le": "+Inf"}) == 1
    finally:
        histogram.remove(*labels.values())
