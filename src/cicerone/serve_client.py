"""Thin HTTP client for the serve read API (stdlib urllib + shared Pydantic models)."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from cicerone.serve_schemas import (
    HealthResponse,
    ItemScoresResponse,
    RecommendationsBatchResponse,
    RecommendationsResponse,
    SessionRecommendResponse,
    SimilarResponse,
    SurfaceResponse,
    TrackIngestResponse,
)


def _surface_params(
    *,
    limit: int | None,
    category: str | None,
    exclude_unavailable: bool | None,
    user_id: str | None,
) -> dict[str, str]:
    params: dict[str, str] = {}
    if limit is not None:
        params["limit"] = str(limit)
    if category is not None:
        params["category"] = category
    if exclude_unavailable is not None:
        params["exclude_unavailable"] = "true" if exclude_unavailable else "false"
    if user_id is not None:
        params["user_id"] = user_id
    return params


class ServeClientError(Exception):
    """Raised when the serve API returns a non-success HTTP status."""

    def __init__(self, status_code: int, detail: str, *, body: Any = None) -> None:
        self.status_code = status_code
        self.detail = detail
        self.body = body
        super().__init__(f"HTTP {status_code}: {detail}")


class ServeClient:
    """HTTP client for the Cicerone recommendation API (``cicerone serve``)."""

    def __init__(
        self,
        base_url: str,
        *,
        token: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout

    def health(self) -> HealthResponse:
        return HealthResponse.model_validate(self._request("GET", "/health"))

    def recommendations(
        self,
        user_id: str,
        *,
        limit: int | None = None,
        k: int | None = None,
        category: str | None = None,
        exclude_unavailable: bool | None = None,
        exclude_consumed: bool | None = None,
    ) -> RecommendationsResponse:
        params: dict[str, str] = {}
        if limit is not None:
            params["limit"] = str(limit)
        if k is not None:
            params["k"] = str(k)
        if category is not None:
            params["category"] = category
        if exclude_unavailable is not None:
            params["exclude_unavailable"] = "true" if exclude_unavailable else "false"
        if exclude_consumed is not None:
            params["exclude_consumed"] = "true" if exclude_consumed else "false"
        path = f"/recommendations/{urllib.parse.quote(str(user_id), safe='')}"
        return RecommendationsResponse.model_validate(self._request("GET", path, params=params))

    def recommendations_batch(
        self,
        user_ids: list[str],
        *,
        limit: int | None = None,
        category: str | None = None,
        exclude_unavailable: bool | None = None,
        exclude_consumed: bool | None = None,
    ) -> RecommendationsBatchResponse:
        payload: dict[str, Any] = {"user_ids": user_ids}
        if limit is not None:
            payload["limit"] = limit
        if category is not None:
            payload["category"] = category
        if exclude_unavailable is not None:
            payload["exclude_unavailable"] = exclude_unavailable
        if exclude_consumed is not None:
            payload["exclude_consumed"] = exclude_consumed
        return RecommendationsBatchResponse.model_validate(
            self._request("POST", "/recommendations/batch", json_body=payload)
        )

    def item_scores(
        self,
        *,
        limit: int | None = None,
        cursor: str | None = None,
        item_id: str | None = None,
    ) -> ItemScoresResponse:
        params: dict[str, str] = {}
        if limit is not None:
            params["limit"] = str(limit)
        if cursor is not None:
            params["cursor"] = cursor
        if item_id is not None:
            params["item_id"] = item_id
        return ItemScoresResponse.model_validate(self._request("GET", "/item-scores", params=params))

    def popular(
        self,
        *,
        limit: int | None = None,
        category: str | None = None,
        exclude_unavailable: bool | None = None,
        user_id: str | None = None,
    ) -> SurfaceResponse:
        params = _surface_params(
            limit=limit,
            category=category,
            exclude_unavailable=exclude_unavailable,
            user_id=user_id,
        )
        return SurfaceResponse.model_validate(self._request("GET", "/popular", params=params))

    def latest(
        self,
        *,
        limit: int | None = None,
        category: str | None = None,
        exclude_unavailable: bool | None = None,
        user_id: str | None = None,
    ) -> SurfaceResponse:
        params = _surface_params(
            limit=limit,
            category=category,
            exclude_unavailable=exclude_unavailable,
            user_id=user_id,
        )
        return SurfaceResponse.model_validate(self._request("GET", "/latest", params=params))

    def similar(
        self,
        item_id: str,
        *,
        limit: int | None = None,
        category: str | None = None,
        exclude_unavailable: bool | None = None,
        user_id: str | None = None,
    ) -> SimilarResponse:
        params = _surface_params(
            limit=limit,
            category=category,
            exclude_unavailable=exclude_unavailable,
            user_id=user_id,
        )
        path = f"/similar/{urllib.parse.quote(str(item_id), safe='')}"
        return SimilarResponse.model_validate(self._request("GET", path, params=params))

    def session(self, items: list[str], *, user_id: str | None = None) -> SessionRecommendResponse:
        body: dict[str, Any] = {"items": items}
        if user_id is not None:
            body["user_id"] = user_id
        return SessionRecommendResponse.model_validate(
            self._request("POST", "/session/recommendations", json_body=body)
        )

    def track(
        self, payload: dict[str, Any] | list[dict[str, Any]], *, surface: str | None = None
    ) -> TrackIngestResponse:
        """Send impressions or clicks; ``surface`` applies to every event that does not name its own."""
        if surface is not None:
            events = payload if isinstance(payload, list) else payload.get("events", [payload])
            payload = [
                {**event, "surface": surface if event.get("surface") is None else event["surface"]}
                for event in events
            ]
        return TrackIngestResponse.model_validate(self._request("POST", "/track", json_body=payload))

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, str] | None = None,
        json_body: Any | None = None,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        if params:
            url = f"{url}?{urllib.parse.urlencode(params)}"
        headers = {"Accept": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        data = None
        if json_body is not None:
            data = json.dumps(json_body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(url, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read().decode("utf-8")
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8")
            body: Any
            try:
                body = json.loads(raw) if raw else None
            except json.JSONDecodeError:
                body = raw
            detail: Any = None
            if isinstance(body, dict):
                detail = body.get("detail") or body.get("message")
            if not detail:
                detail = raw or exc.reason
            raise ServeClientError(exc.code, str(detail), body=body) from exc
