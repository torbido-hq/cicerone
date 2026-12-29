"""Popular / latest / similar / session recommend routes."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query

from cicerone.config import Settings
from cicerone.config.constants import (
    DEFAULT_SERVE_MAX_K,
    SURFACE_LATEST,
    SURFACE_POPULAR,
    SURFACE_SESSION,
    SURFACE_SIMILAR,
)
from cicerone.http_auth import optional_bearer_deps
from cicerone.io.recommendation_schema import ITEM_COLUMN, RANK_COLUMN, SCORE_COLUMN, SOURCE_COLUMN
from cicerone.io.surfaces_reader import SurfacesReader, similar_as_surface
from cicerone.metrics import record_recommendations_served
from cicerone.serve.consumed import consumed_item_ids, drop_consumed
from cicerone.serve.item_filters import filter_recommendations
from cicerone.serve_schemas import (
    ErrorDetail,
    SessionRecommendRequest,
    SessionRecommendResponse,
    SimilarResponse,
    SurfaceItem,
    SurfaceResponse,
)

logger = logging.getLogger(__name__)

_SURFACE_AUTH: dict[int | str, dict[str, Any]] = {
    401: {"model": ErrorDetail, "description": "Missing or invalid bearer token"},
}

POPULAR_PATH = "/popular"
LATEST_PATH = "/latest"
SIMILAR_PATH = "/similar/{item_id}"
SESSION_PATH = "/session/recommendations"


def _top_k(limit: int | None, default_k: int) -> int:
    return min(limit or default_k, DEFAULT_SERVE_MAX_K)


def frame_to_items(frame: pd.DataFrame, source_default: str) -> list[SurfaceItem]:
    if frame.empty:
        return []
    items: list[SurfaceItem] = []
    for index, row in enumerate(frame.itertuples(index=False), start=1):
        item_id = str(getattr(row, ITEM_COLUMN, ""))
        if not item_id:
            continue
        rank = getattr(row, RANK_COLUMN, index)
        score = getattr(row, SCORE_COLUMN, 0.0)
        source = getattr(row, SOURCE_COLUMN, source_default)
        items.append(
            SurfaceItem(
                item_id=item_id,
                rank=int(rank) if rank is not None else index,
                score=float(score) if score is not None else 0.0,
                source=str(source or source_default),
            )
        )
    for index, item in enumerate(items, start=1):
        item.rank = index
    return items


def mount_surface_routes(
    app: FastAPI,
    settings: Settings,
    *,
    surfaces: SurfacesReader,
    filter_ctx: Callable[[], dict[str, Any]],
    log_impressions: Callable[..., None],
) -> None:
    dependencies = optional_bearer_deps(settings.serve.auth_token)

    def _filter_surface(
        frame: pd.DataFrame, *, category: str | None, exclude_unavailable: bool
    ) -> pd.DataFrame:
        ctx = filter_ctx()
        return filter_recommendations(
            frame,
            items=ctx["items"],
            available_ids=ctx["available_ids"],
            category=category,
            category_column=ctx["category_column"],
            exclude_unavailable=exclude_unavailable,
            ids_by_category=ctx["ids_by_category"],
            on_missing_category_column=ctx["on_missing_category_column"],
        )

    def _maybe_hide(frame: pd.DataFrame, user_id: str | None) -> pd.DataFrame:
        if not user_id or not settings.serve.exclude_consumed:
            return frame
        ctx = filter_ctx()
        consumed = consumed_item_ids(
            user_id,
            history=ctx.get("history"),
            overlay=ctx.get("overlay"),
            lookback=settings.serve.consumed_lookback,
        )
        return drop_consumed(frame, consumed)

    def _record(frame: pd.DataFrame, source: str) -> None:
        if SOURCE_COLUMN in frame.columns:
            stored = {str(value) for value in frame[SOURCE_COLUMN].tolist() if str(value)}
        else:
            stored = set()
        record_recommendations_served(stored or {source})

    def _serve(frame: pd.DataFrame, source: str, *, surface: str, user_id: str | None) -> dict[str, Any]:
        _record(frame, source)
        items = frame_to_items(frame, source)
        generated_at = filter_ctx()["generated_at"]()
        track_user = (user_id or "").strip()
        if track_user:
            log_impressions(items, user_id=track_user, surface=surface, generated_at=generated_at)
        return {"generated_at": generated_at, "surface": surface, "items": items}

    @app.get(
        POPULAR_PATH,
        response_model=SurfaceResponse,
        dependencies=dependencies,
        tags=["recommendations"],
        summary="Precomputed popular items",
        responses={
            **_SURFACE_AUTH,
            404: {"model": ErrorDetail, "description": "No popular snapshot"},
        },
    )
    def get_popular(
        limit: int | None = Query(default=None, gt=0, le=DEFAULT_SERVE_MAX_K),
        category: str | None = Query(default=None),
        exclude_unavailable: bool = Query(default=True),
        user_id: str | None = Query(default=None),
    ) -> SurfaceResponse:
        top_k = _top_k(limit, settings.serve.default_k)
        rows = surfaces.get_popular(max(top_k * 5, top_k))
        rows = _filter_surface(rows, category=category, exclude_unavailable=exclude_unavailable)
        rows = _maybe_hide(rows, user_id).head(top_k)
        if rows.empty:
            raise HTTPException(status_code=404, detail="No popular recommendations")
        return SurfaceResponse(**_serve(rows, "popular_fallback", surface=SURFACE_POPULAR, user_id=user_id))

    @app.get(
        LATEST_PATH,
        response_model=SurfaceResponse,
        dependencies=dependencies,
        tags=["recommendations"],
        summary="Precomputed latest items",
        responses={
            **_SURFACE_AUTH,
            404: {"model": ErrorDetail, "description": "No latest snapshot"},
        },
    )
    def get_latest(
        limit: int | None = Query(default=None, gt=0, le=DEFAULT_SERVE_MAX_K),
        category: str | None = Query(default=None),
        exclude_unavailable: bool = Query(default=True),
        user_id: str | None = Query(default=None),
    ) -> SurfaceResponse:
        top_k = _top_k(limit, settings.serve.default_k)
        rows = surfaces.get_latest(max(top_k * 5, top_k))
        rows = _filter_surface(rows, category=category, exclude_unavailable=exclude_unavailable)
        rows = _maybe_hide(rows, user_id).head(top_k)
        if rows.empty:
            raise HTTPException(status_code=404, detail="No latest recommendations")
        return SurfaceResponse(**_serve(rows, "latest", surface=SURFACE_LATEST, user_id=user_id))

    @app.get(
        SIMILAR_PATH,
        response_model=SimilarResponse,
        dependencies=dependencies,
        tags=["recommendations"],
        summary="Items similar to a catalog item",
        responses={
            **_SURFACE_AUTH,
            404: {"model": ErrorDetail, "description": "No neighbors for this item"},
        },
    )
    def get_similar(
        item_id: str,
        limit: int | None = Query(default=None, gt=0, le=DEFAULT_SERVE_MAX_K),
        category: str | None = Query(default=None),
        exclude_unavailable: bool = Query(default=True),
        user_id: str | None = Query(default=None),
    ) -> SimilarResponse:
        top_k = _top_k(limit, settings.serve.default_k)
        neighbors = surfaces.get_similar(item_id, max(top_k * 5, top_k))
        rows = similar_as_surface(neighbors)
        rows = _filter_surface(rows, category=category, exclude_unavailable=exclude_unavailable)
        rows = drop_consumed(rows, {str(item_id)})
        rows = _maybe_hide(rows, user_id).head(top_k)
        if rows.empty:
            raise HTTPException(status_code=404, detail=f"No similar items for item_id={item_id!r}")
        return SimilarResponse(
            item_id=item_id, **_serve(rows, "item_based", surface=SURFACE_SIMILAR, user_id=user_id)
        )

    @app.post(
        SESSION_PATH,
        response_model=SessionRecommendResponse,
        dependencies=dependencies,
        tags=["recommendations"],
        summary="Recommend from an anonymous session via item neighbors",
        responses={
            **_SURFACE_AUTH,
            400: {"model": ErrorDetail, "description": "Session has no item ids"},
            404: {"model": ErrorDetail, "description": "No session neighbors or popular fallback"},
        },
    )
    def post_session(body: SessionRecommendRequest) -> SessionRecommendResponse:
        session_ids = list(dict.fromkeys(str(item_id) for item_id in body.items if str(item_id).strip()))
        if not session_ids:
            raise HTTPException(status_code=400, detail="Session must include at least one item_id")
        if len(session_ids) > DEFAULT_SERVE_MAX_K:
            raise HTTPException(
                status_code=400,
                detail=f"Session may include at most {DEFAULT_SERVE_MAX_K} item ids",
            )
        top_k = settings.serve.default_k
        fetch_k = max(top_k * 5, top_k)
        getter = getattr(surfaces, "get_similar_many", None)
        if callable(getter):
            by_item = getter(session_ids, fetch_k)
        else:
            by_item = {item_id: surfaces.get_similar(item_id, fetch_k) for item_id in session_ids}
        parts: list[pd.DataFrame] = []
        for item_id in session_ids:
            neighbors = similar_as_surface(by_item.get(item_id, pd.DataFrame()))
            if not neighbors.empty:
                parts.append(neighbors)
        used_fallback = False
        merged = pd.DataFrame()
        if parts:
            merged = pd.concat(parts, ignore_index=True)
            if SCORE_COLUMN in merged.columns:
                merged = merged.sort_values(SCORE_COLUMN, ascending=False, kind="mergesort")
            merged = merged.drop_duplicates(subset=[ITEM_COLUMN], keep="first")
            merged = _filter_surface(merged, category=None, exclude_unavailable=True)
            merged = drop_consumed(merged, set(session_ids)).head(top_k)
        if merged.empty:
            used_fallback = True
            merged = surfaces.get_popular(fetch_k)
            merged = _filter_surface(merged, category=None, exclude_unavailable=True)
            merged = drop_consumed(merged, set(session_ids)).head(top_k)
        if merged.empty:
            raise HTTPException(status_code=404, detail="No session recommendations")
        source = "popular_fallback" if used_fallback else "item_based"
        return SessionRecommendResponse(
            fallback=used_fallback,
            **_serve(merged, source, surface=SURFACE_SESSION, user_id=body.user_id),
        )
