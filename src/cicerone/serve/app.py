"""Serve mode: read API over precomputed recommendations (no live inference)."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import AsyncIterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import cache, partial
from typing import Any
from uuid import uuid4

import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.openapi.utils import get_openapi
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from cicerone import __version__
from cicerone.config import Settings, load_settings
from cicerone.config.constants import (
    DEFAULT_SERVE_BATCH_USERS,
    DEFAULT_SERVE_ITEM_SCORES_LIMIT,
    DEFAULT_SERVE_ITEM_SCORES_MAX,
    DEFAULT_SERVE_MAX_K,
    SURFACE_RECOMMENDATIONS,
    TRACK_KIND_IMPRESSION,
)
from cicerone.errors import OPTIONAL_STORE_READ_ERRORS, STORE_OPEN_ERRORS, try_load
from cicerone.events.consumed import ConsumedOverlay
from cicerone.events.webhook import WebhookEventSource
from cicerone.events.worker import EventWorker
from cicerone.experiment.assignment import AssignmentOverlay, assign_user, snapshot_variant_names
from cicerone.experiment.evaluate import exposure_row
from cicerone.experiment.store import build_experiment_store
from cicerone.failure_cleanup import cleanup_after_failure
from cicerone.feature_config import FeatureConfig
from cicerone.http_auth import optional_bearer_deps
from cicerone.http_security import SecurityHeadersMiddleware, token_equals
from cicerone.io.base import (
    ManifestReader,
    RecommendationReader,
    UserHistoryReader,
    recommendations_for_users,
)
from cicerone.io.catalog import CatalogStore
from cicerone.io.recommendation_schema import SOURCE_COLUMN
from cicerone.io.surfaces_reader import EmptySurfacesReader, SurfacesReader
from cicerone.item_scores import page_item_scores
from cicerone.locks import WriteFence, WriterLockBusyError, build_dataset_writer_lock
from cicerone.metrics import (
    METRICS_TOKEN_HEADER,
    record_experiment_served,
    record_recommendations_served,
    record_request,
    record_serve_append_dropped,
    update_cache_age_gauge,
    update_events_source_health,
)
from cicerone.reasons import parse_reasons
from cicerone.refreshed_value import RefreshedValue
from cicerone.serve.bootstrap_events import EventsRuntime, start_events_runtime
from cicerone.serve.catalog_routes import attach_catalog_events_openapi, mount_catalog_routes
from cicerone.serve.code_samples import (
    HEALTH_PATH,
    ITEM_SCORES_PATH,
    RECOMMENDATIONS_BATCH_PATH,
    RECOMMENDATIONS_PATH,
    attach_code_samples,
)
from cicerone.serve.consumed import consumed_item_ids, consumed_item_ids_for_users
from cicerone.serve.events_routes import EVENTS_INGEST, attach_ingest_openapi, mount_events_routes
from cicerone.serve.item_filters import configure_reader_item_filters, load_optional_feature_config
from cicerone.serve.recommendations import build_recommendation_service, read_assignment_overlay
from cicerone.serve.surfaces import mount_surface_routes
from cicerone.serve_schemas import (
    ErrorDetail,
    HealthResponse,
    ItemScore,
    ItemScoresResponse,
    RecommendationItem,
    RecommendationsBatchRequest,
    RecommendationsBatchResponse,
    RecommendationsResponse,
    SurfaceItem,
)
from cicerone.track.normalize import NormalizedTrack
from cicerone.track.routes import TRACK_INGEST, mount_track_routes
from cicerone.track.store import open_track_store
from cicerone.track.store_db import require_track_ingest_database

logger = logging.getLogger(__name__)


_APPEND_BUSY_ATTEMPTS = 3
# Appends waiting for the writer thread; a request past this drops its append.
_MAX_PENDING_APPENDS = 1000


def _append_with_busy_retry(write: Any, *, label: str, user_id: str) -> None:
    last: BaseException | None = None
    for attempt in range(1, _APPEND_BUSY_ATTEMPTS + 1):
        try:
            write()
            return
        except WriterLockBusyError as exc:
            last = exc
            logger.warning(
                "%s busy for user_id=%r (attempt %d/%d)",
                label,
                user_id,
                attempt,
                _APPEND_BUSY_ATTEMPTS,
            )
            time.sleep(0.05 * attempt)
        except Exception:
            # Append-pool thread's top level: nobody reads the future.
            logger.exception("Failed to %s for user_id=%r", label, user_id)
            return
    logger.error("Failed to %s for user_id=%r after retries: %s", label, user_id, last)


SERVE_API_TITLE = "Cicerone Serve API"
SERVE_API_VERSION = __version__
SERVE_API_DESCRIPTION = f"""
HTTP API over **precomputed** recommendations written by the batch job, plus
catalog writes against a writable `[input]` store.

There is no live inference in the request path: `GET {RECOMMENDATIONS_PATH}`
looks up rows already stored in the configured output (dataset parquet or DB).

When `[events]` is enabled with `kind = "webhook"`, `POST /events` accepts
interaction events for micro-batch incremental updates (write-through to the
same output store). See `docs/incremental-events.md`.

When `[track]` is enabled, `POST /track` accepts recommendation impressions
and clicks (not used for training). `surface` names the list a row came from.
See `docs/evaluation.md`.

`GET /item-scores` returns catalog-wide popular/latest weights for search
indexers. See `docs/search-weights.md`.

`GET /recommendations` can hide items from the user's live `[input]` events
(`[serve].exclude_consumed`) and fill short lists from popular/latest
(`[serve].fallback_fill`) when hide or availability filters drop rows.
`POST /recommendations/batch` is the same lookup for many users.
Catalog writes live under `/users`, `/items`, and `/catalog/events`.
Named surfaces: `GET /popular`, `GET /latest`, `GET /similar/{{item_id}}`,
`POST /session/recommendations`.

Interactive docs: `/docs` (Swagger UI) and `/redoc` (includes language
code samples via ``x-codeSamples``). Machine-readable schema: `/openapi.json`.
A checked-in copy lives at `docs/openapi/serve.openapi.json` (regenerate with
`cicerone export-openapi`).
""".strip()


def _refresh_step(step: RecommendationReader | SurfacesReader | RefreshedValue[Any]) -> bool:
    # Readers are pluggable; one failed step must not end the loop.
    try:
        return step.refresh() is not False
    except Exception:
        logger.exception("Background refresh of %s failed; retrying next tick", type(step).__name__)
        return False


def _start_refresh_loop(
    reader: RecommendationReader,
    interval_seconds: float,
    *,
    generated_at_cache: RefreshedValue[str | None] | None = None,
    surfaces: SurfacesReader | None = None,
    overlay_cache: RefreshedValue[AssignmentOverlay] | None = None,
) -> None:
    def _loop() -> None:
        while True:
            time.sleep(interval_seconds)
            reader_ok = _refresh_step(reader)
            if surfaces is not None:
                _refresh_step(surfaces)
            # A stamp from a newer manifest must not label recommendations the reader kept.
            if generated_at_cache is not None and reader_ok and not _refresh_step(generated_at_cache):
                # Without a fresh stamp the header is omitted rather than left stale.
                generated_at_cache.set(None)
            if overlay_cache is not None:
                _refresh_step(overlay_cache)

    threading.Thread(target=_loop, daemon=True).start()


def _read_generated_at(manifest_reader: ManifestReader | None) -> str | None:
    if manifest_reader is None:
        return None
    latest = try_load(
        "read latest manifest for generated_at; omitting header",
        manifest_reader.read_latest,
        None,
        log=logger,
        errors=OPTIONAL_STORE_READ_ERRORS,
    )
    if not latest:
        return None
    value = latest.get("generated_at")
    return str(value) if value is not None else None


def create_app(
    settings: Settings,
    reader: RecommendationReader,
    *,
    manifest_reader: ManifestReader | None = None,
    feature_config: FeatureConfig | None = None,
    event_source: WebhookEventSource | None = None,
    events_worker: EventWorker | None = None,
    history_reader: UserHistoryReader | None = None,
    catalog: CatalogStore | None = None,
    surfaces: SurfacesReader | None = None,
    consumed: ConsumedOverlay | None = None,
) -> FastAPI:
    if settings.track.enabled and settings.output.kind == "db":
        require_track_ingest_database(settings.output.options)
    # One writer thread keeps appends ordered and off the request threadpool.
    append_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cicerone-serve-append")
    append_slots = threading.BoundedSemaphore(_MAX_PENDING_APPENDS)

    def submit_append(write: Any, *, kind: str, label: str, user_id: str) -> None:
        if not append_slots.acquire(blocking=False):
            record_serve_append_dropped(kind)
            logger.warning("Dropped %s append for user_id=%r: append queue is full", kind, user_id)
            return
        append_pool.submit(_append_with_busy_retry, write, label=label, user_id=user_id).add_done_callback(
            lambda _done: append_slots.release()
        )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            append_pool.shutdown(wait=True)

    app = FastAPI(
        title=SERVE_API_TITLE,
        version=SERVE_API_VERSION,
        description=SERVE_API_DESCRIPTION,
        lifespan=lifespan,
    )
    app.add_middleware(SecurityHeadersMiddleware)
    dependencies = optional_bearer_deps(settings.serve.auth_token)
    generated_at_cache = RefreshedValue(lambda: _read_generated_at(manifest_reader))
    generated_at_cache.refresh()
    app.state.generated_at_cache = generated_at_cache
    app.state.events_worker = events_worker
    experiment_store = build_experiment_store(settings)
    overlay_cache: RefreshedValue[AssignmentOverlay] = RefreshedValue(
        lambda: read_assignment_overlay(settings, experiment_store), initial=(None, None)
    )
    _refresh_step(overlay_cache)
    app.state.assignment_overlay_cache = overlay_cache
    track_store = (
        open_track_store(settings, fence=WriteFence(build_dataset_writer_lock(settings)))
        if settings.track.enabled
        else None
    )
    if track_store is not None:
        track_store.log_redis_location()
    overlay = (
        consumed
        if consumed is not None
        else ConsumedOverlay(max_items_per_user=settings.serve.consumed_lookback)
    )
    surfaces_reader = surfaces if surfaces is not None else EmptySurfacesReader()
    recommendation_service = build_recommendation_service(settings, reader, feature_config, overlay_cache.get)
    items_cache = recommendation_service.items_cache

    @app.middleware("http")
    async def record_request_metrics(request: Request, call_next):
        if request.url.path == "/metrics":
            return await call_next(request)
        start = time.perf_counter()
        response = await call_next(request)
        route = request.scope.get("route")
        record_request(
            route_path=route.path if route is not None else None,
            method=request.method,
            status=response.status_code,
            duration_seconds=time.perf_counter() - start,
        )
        return response

    @app.get(
        HEALTH_PATH,
        response_model=HealthResponse,
        tags=["health"],
        summary="Liveness probe",
    )
    def health() -> HealthResponse:
        return HealthResponse(status="ok")

    if settings.serve.metrics_enabled:

        @app.get("/metrics", tags=["metrics"], include_in_schema=False)
        def metrics(request: Request) -> Response:
            metrics_token = settings.serve.metrics_token
            if not metrics_token or not token_equals(
                request.headers.get(METRICS_TOKEN_HEADER), metrics_token
            ):
                raise HTTPException(status_code=401, detail="Invalid or missing metrics token")
            update_cache_age_gauge()
            # Event source lag/connected are refreshed by the worker loop (not on scrape).
            if request.app.state.events_worker is None:
                update_events_source_health(connected=False, lag=None)
            return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    def _log_impressions(
        items: Sequence[RecommendationItem | SurfaceItem],
        *,
        user_id: str,
        surface: str,
        generated_at: str | None,
        experiment_id: str | None = None,
        variant: str | None = None,
    ) -> None:
        if not settings.serve.log_impressions or track_store is None or not items:
            return
        occurred = datetime.now(UTC)
        rows = [
            NormalizedTrack(
                kind=TRACK_KIND_IMPRESSION,
                user_id=user_id,
                item_id=item.item_id,
                rank=item.rank,
                occurred_at=occurred,
                event_id=str(uuid4()),
                variant=variant,
                experiment_id=experiment_id,
                generated_at=generated_at,
                surface=surface,
            ).as_row()
            for item in items
        ]
        submit_append(
            partial(track_store.append_accepted_rows, rows),
            kind="impression",
            label="append serve impressions",
            user_id=user_id,
        )

    def _recommend_for_user(
        user_id: str,
        *,
        top_k: int,
        category: str | None,
        exclude_unavailable: bool,
        hide_consumed: bool,
        items_snapshot: Any,
        generated_at: str | None,
        recs: Any | None = None,
        fallback_recs: Any | None = None,
        assignment: tuple[str | None, str | None] | None = None,
        consumed_ids: set[str] | None = None,
    ) -> RecommendationsResponse | None:
        if not hide_consumed:
            consumed_ids = set()
        elif consumed_ids is None:
            consumed_ids = consumed_item_ids(
                user_id,
                history=history_reader,
                overlay=overlay,
                lookback=settings.serve.consumed_lookback,
            )
        served = recommendation_service.get(
            user_id,
            top_k,
            category=category,
            exclude_unavailable=exclude_unavailable,
            consumed_ids=consumed_ids,
            items_snapshot=items_snapshot,
            recs=recs,
            fallback_recs=fallback_recs,
            assignment=assignment,
        )
        if served is None:
            return None
        filtered = served.recs
        experiment_id, variant = served.experiment_id, served.variant
        if not filtered.empty and SOURCE_COLUMN in filtered.columns:
            record_recommendations_served(set(filtered[SOURCE_COLUMN].astype(str)))
        if experiment_id and variant:
            record_experiment_served(experiment_id, variant)
            if settings.experiment.log_exposures and experiment_store is not None:
                exposure = exposure_row(
                    user_id=user_id,
                    experiment_id=experiment_id,
                    variant=variant,
                    generated_at=generated_at,
                )
                submit_append(
                    partial(experiment_store.append_exposures, [exposure]),
                    kind="exposure",
                    label="append experiment exposure",
                    user_id=user_id,
                )
        items = [
            RecommendationItem(
                item_id=str(row.item_id),
                rank=int(row.rank),
                score=float(row.score),
                source=str(row.source),
                reasons=parse_reasons(getattr(row, "reasons", None)),
            )
            for row in filtered.itertuples(index=False)
        ]
        _log_impressions(
            items,
            user_id=user_id,
            surface=SURFACE_RECOMMENDATIONS,
            generated_at=generated_at,
            experiment_id=experiment_id,
            variant=variant,
        )
        return RecommendationsResponse(
            generated_at=generated_at,
            user_id=user_id,
            fallback=served.used_fallback,
            experiment_id=experiment_id,
            variant=variant,
            items=items,
        )

    @app.get(
        RECOMMENDATIONS_PATH,
        response_model=RecommendationsResponse,
        dependencies=dependencies,
        tags=["recommendations"],
        summary="Precomputed top-K recommendations for a user",
        responses={
            400: {"model": ErrorDetail, "description": "Conflicting limit and k"},
            401: {"model": ErrorDetail, "description": "Missing or invalid bearer token"},
            404: {"model": ErrorDetail, "description": "No rows and no cold-start fallback"},
        },
    )
    def get_recommendations(
        user_id: str,
        response: Response,
        limit: int | None = Query(
            default=None, gt=0, le=DEFAULT_SERVE_MAX_K, description="Top-K rows to return"
        ),
        k: int | None = Query(
            default=None, gt=0, le=DEFAULT_SERVE_MAX_K, description="Alias for limit (back-compat)"
        ),
        category: str | None = Query(
            default=None,
            description="Keep only items whose configured category column matches this value",
        ),
        exclude_unavailable: bool = Query(
            default=True,
            description="Re-apply item_availability_filters against the items snapshot",
        ),
        exclude_consumed: bool | None = Query(
            default=None,
            description="Drop items in the user's live input/incremental events",
        ),
    ) -> RecommendationsResponse:
        if limit is not None and k is not None and limit != k:
            raise HTTPException(
                status_code=400,
                detail="limit and k disagree; pass only one (or the same value)",
            )
        if limit is not None:
            top_k = limit
        elif k is not None:
            top_k = k
        else:
            top_k = settings.serve.default_k
        hide_consumed = settings.serve.exclude_consumed if exclude_consumed is None else exclude_consumed
        generated_at = generated_at_cache.get()
        body = _recommend_for_user(
            user_id,
            top_k=top_k,
            category=category,
            exclude_unavailable=exclude_unavailable,
            hide_consumed=hide_consumed,
            items_snapshot=items_cache.get(),
            generated_at=generated_at,
        )
        if body is None:
            raise HTTPException(status_code=404, detail=f"No recommendations for user_id={user_id!r}")
        if generated_at is not None:
            response.headers["X-Generated-At"] = str(generated_at)
        return body

    @app.post(
        RECOMMENDATIONS_BATCH_PATH,
        response_model=RecommendationsBatchResponse,
        dependencies=dependencies,
        tags=["recommendations"],
        summary="Precomputed top-K recommendations for many users",
        responses={
            400: {"model": ErrorDetail, "description": "Blank user_id"},
            401: {"model": ErrorDetail, "description": "Missing or invalid bearer token"},
        },
    )
    def post_recommendations_batch(
        body: RecommendationsBatchRequest,
        response: Response,
    ) -> RecommendationsBatchResponse:
        raw_ids = [str(user_id).strip() for user_id in body.user_ids]
        if any(not user_id for user_id in raw_ids):
            raise HTTPException(status_code=400, detail="user_ids must be non-blank")
        user_ids = list(dict.fromkeys(raw_ids))
        if len(user_ids) > DEFAULT_SERVE_BATCH_USERS:
            raise HTTPException(
                status_code=400,
                detail=f"user_ids must have at most {DEFAULT_SERVE_BATCH_USERS} distinct values",
            )
        top_k = settings.serve.default_k if body.limit is None else body.limit
        hide_consumed = (
            settings.serve.exclude_consumed if body.exclude_consumed is None else body.exclude_consumed
        )
        items_snapshot = items_cache.get()
        items = items_snapshot[0]
        generated_at = generated_at_cache.get()
        consumed_by_user = (
            consumed_item_ids_for_users(
                user_ids,
                history=history_reader,
                overlay=overlay,
                lookback=settings.serve.consumed_lookback,
            )
            if hide_consumed
            else {}
        )
        request_can_filter = bool(
            items is not None
            and not items.empty
            and (body.category is not None or (body.exclude_unavailable and items_cache.availability_filters))
        )
        fetch_k = top_k * 5 if request_can_filter or hide_consumed else top_k
        assignment_overlay = overlay_cache.get()
        # One snapshot read per request, and only if some user's assignment needs it.
        snapshot_names = cache(partial(snapshot_variant_names, reader))
        assignments: dict[str, tuple[str | None, str | None]] = {}
        by_variant: dict[str | None, list[str]] = {}
        for user_id in user_ids:
            assignment = assign_user(settings, user_id, assignment_overlay, snapshot_names)
            assignments[user_id] = assignment
            by_variant.setdefault(assignment[1], []).append(user_id)
        recs_by_user: dict[str, Any] = {}
        fallback_by_variant: dict[str | None, Any] = {}
        for variant, ids in by_variant.items():
            recs_by_user.update(recommendations_for_users(reader, ids, fetch_k, variant=variant))
            fallback_by_variant[variant] = reader.get_cold_start_fallback(fetch_k, variant=variant)
        users: list[RecommendationsResponse] = []
        for user_id in user_ids:
            row = _recommend_for_user(
                user_id,
                top_k=top_k,
                category=body.category,
                exclude_unavailable=body.exclude_unavailable,
                hide_consumed=hide_consumed,
                items_snapshot=items_snapshot,
                generated_at=generated_at,
                recs=recs_by_user.get(user_id),
                fallback_recs=fallback_by_variant[assignments[user_id][1]],
                assignment=assignments[user_id],
                consumed_ids=consumed_by_user.get(user_id, set()) if hide_consumed else None,
            )
            users.append(
                row
                if row is not None
                else RecommendationsResponse(
                    generated_at=generated_at, user_id=user_id, fallback=False, items=[]
                )
            )
        if generated_at is not None:
            response.headers["X-Generated-At"] = str(generated_at)
        return RecommendationsBatchResponse(generated_at=generated_at, users=users)

    @app.get(
        ITEM_SCORES_PATH,
        response_model=ItemScoresResponse,
        dependencies=dependencies,
        tags=["item-scores"],
        summary="Catalog popular and latest scores for search ranking",
        responses={
            401: {"model": ErrorDetail, "description": "Missing or invalid bearer token"},
        },
    )
    def get_item_scores(
        limit: int = Query(
            default=DEFAULT_SERVE_ITEM_SCORES_LIMIT,
            gt=0,
            le=DEFAULT_SERVE_ITEM_SCORES_MAX,
            description="Page size",
        ),
        cursor: str | None = Query(default=None, description="Seek after this item_id"),
        item_id: str | None = Query(default=None, description="Single catalog id"),
    ) -> ItemScoresResponse:
        scores, ids = reader.get_item_scores_snapshot()
        page, next_cursor = page_item_scores(
            scores,
            limit=limit,
            cursor=cursor,
            item_id=item_id,
            ids=ids,
        )
        return ItemScoresResponse(
            items=[
                ItemScore(
                    item_id=str(row.item_id),
                    popular_score=float(row.popular_score),
                    latest_score=float(row.latest_score),
                    n_users=int(row.n_users),
                )
                for row in page.itertuples(index=False)
            ],
            next_cursor=next_cursor,
        )

    mount_events_routes(app, settings, event_source=event_source)
    mount_track_routes(app, settings, track_store)
    mount_catalog_routes(app, settings, catalog=catalog, overlay=overlay)

    def _surface_filter_ctx() -> dict:
        snap_items, snap_available, snap_by_category = items_cache.get()
        return {
            "items": snap_items,
            "available_ids": snap_available,
            "ids_by_category": snap_by_category,
            "category_column": items_cache.category_column,
            "on_missing_category_column": recommendation_service.warn_missing_category_column,
            "history": history_reader,
            "overlay": overlay,
            "generated_at": generated_at_cache.get,
        }

    mount_surface_routes(
        app,
        settings,
        surfaces=surfaces_reader,
        filter_ctx=_surface_filter_ctx,
        log_impressions=_log_impressions,
    )

    def custom_openapi() -> dict:
        if app.openapi_schema is not None:
            return app.openapi_schema
        schema = get_openapi(
            title=app.title,
            version=app.version,
            description=app.description,
            routes=app.routes,
        )
        schema.setdefault("components", {}).setdefault("headers", {})["X-Generated-At"] = {
            "description": "ISO timestamp from the last job-run manifest (mirrors body.generated_at)",
            "schema": {"type": "string", "example": "2026-08-04T03:00:00+00:00"},
        }
        for path, method in ((RECOMMENDATIONS_PATH, "get"), (RECOMMENDATIONS_BATCH_PATH, "post")):
            rec_responses = schema.get("paths", {}).get(path, {}).get(method, {}).get("responses", {})
            ok = rec_responses.get("200")
            if isinstance(ok, dict):
                ok.setdefault("headers", {})["X-Generated-At"] = {
                    "$ref": "#/components/headers/X-Generated-At",
                }
        attach_code_samples(schema)
        attach_ingest_openapi(schema, EVENTS_INGEST)
        attach_catalog_events_openapi(schema)
        attach_ingest_openapi(schema, TRACK_INGEST)
        app.openapi_schema = schema
        return app.openapi_schema

    app.openapi = custom_openapi  # type: ignore[method-assign]
    return app


@dataclass(frozen=True)
class ServeRuntime:
    app: FastAPI
    reader: RecommendationReader
    surfaces: SurfacesReader
    events: EventsRuntime


def build_serve_runtime(settings: Settings) -> ServeRuntime:
    """The serve app on the configured stores, with its events runtime started."""
    from cicerone.io.factory import (
        build_catalog_store,
        build_input_source,
        build_manifest_reader,
        build_recommendation_reader,
        build_surfaces_reader,
    )

    reader = build_recommendation_reader(settings.output)
    manifest_reader = build_manifest_reader(settings.output)
    feature_config = load_optional_feature_config(settings)
    configure_reader_item_filters(settings, reader, feature_config)
    overlay = ConsumedOverlay(max_items_per_user=settings.serve.consumed_lookback)
    history_reader = try_load(
        "open [input] for consumed-item hide",
        partial(build_input_source, settings.input),
        None,
        log=logger,
        errors=STORE_OPEN_ERRORS,
    )
    catalog = try_load(
        "open [input] catalog store",
        partial(build_catalog_store, settings.input),
        None,
        log=logger,
        errors=STORE_OPEN_ERRORS,
    )
    surfaces = build_surfaces_reader(settings.output)
    events_runtime = start_events_runtime(
        settings,
        feature_config=feature_config,
        reader=reader,
        consumed=overlay,
        catalog=catalog,
    )
    app = create_app(
        settings,
        reader,
        manifest_reader=manifest_reader,
        feature_config=feature_config,
        event_source=events_runtime.webhook_source,
        events_worker=events_runtime.worker,
        history_reader=history_reader,
        catalog=catalog,
        surfaces=surfaces,
        consumed=overlay,
    )
    return ServeRuntime(app, reader, surfaces, events_runtime)


def main() -> None:
    settings = load_settings()
    if settings.mode != "serve":
        raise RuntimeError(f"job.mode is {settings.mode!r}; cicerone serve requires mode = 'serve'")

    runtime = build_serve_runtime(settings)
    app = runtime.app
    _start_refresh_loop(
        runtime.reader,
        settings.serve.refresh_interval_seconds,
        generated_at_cache=app.state.generated_at_cache,
        surfaces=runtime.surfaces,
        overlay_cache=app.state.assignment_overlay_cache,
    )
    try:
        uvicorn.run(app, host=settings.serve.host, port=settings.serve.port)
    except BaseException:
        cleanup_after_failure(runtime.events.stop, "Event runtime stop after a serve error failed", logger)
        raise
    runtime.events.stop()
