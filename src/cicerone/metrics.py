"""Prometheus metrics for serve, events and trigger (default global registry)."""

from __future__ import annotations

import logging
import time
from http import HTTPMethod

from prometheus_client import Counter, Gauge, Histogram

logger = logging.getLogger(__name__)

REQUESTS_TOTAL = Counter(
    "cicerone_requests_total",
    "HTTP requests handled by the serve process",
    ["endpoint", "method", "status"],
)
REQUEST_LATENCY_SECONDS = Histogram(
    "cicerone_request_latency_seconds",
    "HTTP request latency for serve routes",
    ["endpoint"],
)
CACHE_HITS_TOTAL = Counter(
    "cicerone_cache_hits_total",
    "Recommendation lookups that returned rows for the requested user",
)
CACHE_MISSES_TOTAL = Counter(
    "cicerone_cache_misses_total",
    "Recommendation lookups with no rows for the requested user",
)
CACHE_AGE_SECONDS = Gauge(
    "cicerone_cache_age_seconds",
    "Seconds since the last successful recommendations cache refresh",
)
CACHE_REFRESH_TOTAL = Counter(
    "cicerone_cache_refresh_total",
    "Background cache refresh outcomes",
    ["status"],
)
CACHE_REFRESH_DURATION_SECONDS = Histogram(
    "cicerone_cache_refresh_duration_seconds",
    "Time taken by a background cache refresh",
)
RETRAIN_TRIGGER_TOTAL = Counter(
    "cicerone_retrain_trigger_total",
    "Retrain trigger attempts (per replica)",
    ["source", "status"],
)
RECOMMENDATIONS_SERVED_TOTAL = Counter(
    "cicerone_recommendations_served_total",
    "Recommendation source tiers used to satisfy a request",
    ["source"],
)
RECOMMENDATIONS_EXPERIMENT_TOTAL = Counter(
    "cicerone_recommendations_experiment_total",
    "Recommendation lookups attributed to an experiment variant",
    ["experiment_id", "variant"],
)
EVENTS_SOURCE_CONNECTED = Gauge(
    "cicerone_events_source_connected",
    "Event source connectivity (1 connected, 0 otherwise); 0 when events disabled",
)
EVENTS_SOURCE_LAG = Gauge(
    "cicerone_events_source_lag",
    "Event source backlog behind the consume cursor; -1 when unknown or events disabled",
)
CONSUMED_HISTORY_FAILURES_TOTAL = Counter(
    "cicerone_consumed_history_failures_total",
    "Failed [input] history reads; items the user already consumed may have been served",
)
EVENTS_FLUSH_TOTAL = Counter(
    "cicerone_events_flush_total",
    "Incremental micro-batch flush outcomes",
    ["status"],
)
EVENTS_FLUSH_EVENTS_TOTAL = Counter(
    "cicerone_events_flush_events_total",
    "Events successfully applied by incremental flushes",
)
EVENTS_LAST_SUCCESS_TIMESTAMP_SECONDS = Gauge(
    "cicerone_events_last_success_timestamp_seconds",
    "Unix time of the last successful incremental flush (0 if never)",
)
EVENTS_TICK_ERRORS_TOTAL = Counter(
    "cicerone_events_tick_errors_total",
    "Unhandled exceptions in the event worker tick loop, and flush failures after a committed write",
)
EVENTS_REPLAYED_TOTAL = Counter(
    "cicerone_events_replayed_total",
    "Redelivered events already applied by an earlier write, acked without applying",
)
EVENTS_LOCK_TOTAL = Counter(
    "cicerone_events_lock_total",
    "Incremental apply-lease acquire attempts",
    ["status"],
)
EVENTS_LEADER = Gauge(
    "cicerone_events_leader",
    "1 when this replica currently owns the incremental apply lock (0 otherwise)",
)
EVENTS_APPLY_BUSY_TOTAL = Counter(
    "cicerone_events_apply_busy_total",
    "Incremental flushes skipped because a lock was busy",
    ["reason"],
)
TRACK_INGEST_TOTAL = Counter(
    "cicerone_track_ingest_total",
    "POST /track ingest outcomes",
    ["kind", "status"],
)
SERVE_APPENDS_DROPPED_TOTAL = Counter(
    "cicerone_serve_appends_dropped_total",
    "Serve exposure and impression appends dropped because the append queue was full",
    ["kind"],
)
UP = Gauge("cicerone_up", "Serve process liveness (always 1 while running)")
UP.set(1)

METRICS_TOKEN_HEADER = "X-Metrics-Token"

_RETRAIN_SOURCES = frozenset({"webhook", "poll", "cron", "s3-poll", "manual"})
_EVENTS_FLUSH_STATUSES = frozenset({"success", "busy", "error"})
_EVENTS_LOCK_STATUSES = frozenset({"acquired", "skip"})
_EVENTS_APPLY_BUSY_REASONS = frozenset({"lock", "retrain"})
_TRACK_KINDS = frozenset({"impression", "click", "other"})
_TRACK_STATUSES = frozenset({"accepted", "error"})
_HTTP_METHODS = frozenset(HTTPMethod)

_SOURCE_TO_METRIC: dict[str, str] = {
    "personalized": "collaborative",
    "blended": "collaborative",
    "item_based": "item_based",
    "sequential": "sequential",
    "ease": "ease",
    "als": "als",
    "popular_fallback": "popular",
    "popular_in_category": "popular_in_category",
    "latest": "latest",
    "random": "random",
}

_last_successful_refresh_at: float | None = None

# Default gauges when events are off / not yet refreshed by the worker.
EVENTS_SOURCE_CONNECTED.set(0)
EVENTS_SOURCE_LAG.set(-1)
EVENTS_LAST_SUCCESS_TIMESTAMP_SECONDS.set(0)
EVENTS_LEADER.set(0)


def record_request(*, route_path: str | None, method: str, status: int, duration_seconds: float) -> None:
    endpoint = route_path if route_path is not None else "unmatched"
    label_method = method if method in _HTTP_METHODS else "other"
    REQUESTS_TOTAL.labels(endpoint=endpoint, method=label_method, status=str(status)).inc()
    REQUEST_LATENCY_SECONDS.labels(endpoint=endpoint).observe(duration_seconds)


def record_cache_hit() -> None:
    CACHE_HITS_TOTAL.inc()


def record_cache_miss() -> None:
    CACHE_MISSES_TOTAL.inc()


def observe_cache_refresh(*, duration_seconds: float, success: bool) -> None:
    global _last_successful_refresh_at
    CACHE_REFRESH_TOTAL.labels(status="success" if success else "failure").inc()
    CACHE_REFRESH_DURATION_SECONDS.observe(duration_seconds)
    if success:
        _last_successful_refresh_at = time.time()


def update_cache_age_gauge() -> None:
    if _last_successful_refresh_at is None:
        CACHE_AGE_SECONDS.set(0)
        return
    CACHE_AGE_SECONDS.set(max(0.0, time.time() - _last_successful_refresh_at))


def record_retrain_trigger(triggered_by: str, *, accepted: bool) -> None:
    source = triggered_by if triggered_by in _RETRAIN_SOURCES else "other"
    status = "accepted" if accepted else "debounced"
    RETRAIN_TRIGGER_TOTAL.labels(source=source, status=status).inc()


def record_recommendations_served(stored_sources: set[str]) -> None:
    seen: set[str] = set()
    for stored in stored_sources:
        metric_source = _SOURCE_TO_METRIC.get(stored)
        if metric_source is None or metric_source in seen:
            continue
        seen.add(metric_source)
        RECOMMENDATIONS_SERVED_TOTAL.labels(source=metric_source).inc()


def record_experiment_served(experiment_id: str, variant: str) -> None:
    RECOMMENDATIONS_EXPERIMENT_TOTAL.labels(experiment_id=experiment_id, variant=variant).inc()


def _bounded_label(what: str, value: str, allowed: frozenset[str], fallback: str) -> str:
    if value in allowed:
        return value
    logger.warning("Unknown %s %r; recording as %s", what, value, fallback)
    return fallback


def record_events_flush(*, status: str, events: int = 0) -> None:
    label = _bounded_label("events flush status", status, _EVENTS_FLUSH_STATUSES, "error")
    EVENTS_FLUSH_TOTAL.labels(status=label).inc()
    if label == "success" and events > 0:
        EVENTS_FLUSH_EVENTS_TOTAL.inc(events)
        EVENTS_LAST_SUCCESS_TIMESTAMP_SECONDS.set(time.time())


def record_consumed_history_failure() -> None:
    CONSUMED_HISTORY_FAILURES_TOTAL.inc()


def record_events_tick_error() -> None:
    EVENTS_TICK_ERRORS_TOTAL.inc()


def record_events_replayed(count: int) -> None:
    EVENTS_REPLAYED_TOTAL.inc(count)


def record_events_lock(*, status: str) -> None:
    label = _bounded_label("events lock status", status, _EVENTS_LOCK_STATUSES, "skip")
    EVENTS_LOCK_TOTAL.labels(status=label).inc()


def update_events_leader(is_leader: bool) -> None:
    EVENTS_LEADER.set(1 if is_leader else 0)


def record_events_apply_busy(*, reason: str) -> None:
    label = _bounded_label("events apply busy reason", reason, _EVENTS_APPLY_BUSY_REASONS, "lock")
    EVENTS_APPLY_BUSY_TOTAL.labels(reason=label).inc()


def update_events_source_health(*, connected: bool, lag: int | None) -> None:
    EVENTS_SOURCE_CONNECTED.set(1 if connected else 0)
    EVENTS_SOURCE_LAG.set(-1 if lag is None else max(0, int(lag)))


def record_serve_append_dropped(kind: str) -> None:
    SERVE_APPENDS_DROPPED_TOTAL.labels(kind=kind).inc()


def record_track_ingest(*, kind: str, status: str, count: int = 1) -> None:
    if count <= 0:
        return
    label_kind = kind if kind in _TRACK_KINDS else "other"
    label_status = status if status in _TRACK_STATUSES else "error"
    TRACK_INGEST_TOTAL.labels(kind=label_kind, status=label_status).inc(count)
