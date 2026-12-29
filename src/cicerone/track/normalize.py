"""Normalize track payloads into rows (impressions/clicks)."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from cicerone.config.constants import (
    SURFACE_RECOMMENDATIONS,
    TRACK_KIND_CLICK,
    TRACK_KIND_IMPRESSION,
    TRACK_KINDS,
    TRACK_SURFACES,
)
from cicerone.events.normalize import EventNormalizeError, parse_occurred_at, supplied_event_id

_REQUIRED = ("kind", "user_id", "item_id", "occurred_at")


class TrackNormalizeError(ValueError):
    """Invalid track payload."""


@dataclass(frozen=True)
class NormalizedTrack:
    kind: str
    user_id: str
    item_id: str
    rank: int | None
    occurred_at: datetime
    event_id: str
    variant: str | None
    experiment_id: str | None
    generated_at: str | None
    surface: str = SURFACE_RECOMMENDATIONS

    def as_row(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "user_id": self.user_id,
            "item_id": self.item_id,
            "rank": self.rank,
            "occurred_at": self.occurred_at.isoformat(),
            "event_id": self.event_id,
            "variant": self.variant,
            "experiment_id": self.experiment_id,
            "generated_at": self.generated_at,
            "surface": self.surface,
        }


def _as_mapping(payload: Any) -> Mapping[str, Any]:
    if isinstance(payload, Mapping):
        return payload
    raise TrackNormalizeError("track event must be a JSON object")


def _optional_str(raw: Mapping[str, Any], key: str) -> str | None:
    value = raw.get(key)
    if value in (None, ""):
        return None
    return str(value).strip() or None


def track_surface(row: Mapping[str, Any]) -> str:
    """The list a row came from; rows written before surfaces existed came from recommendations."""
    surface = row.get("surface")
    return SURFACE_RECOMMENDATIONS if surface is None else str(surface).strip().lower()


def recommendation_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if track_surface(row) == SURFACE_RECOMMENDATIONS]


def _parse_rank(value: Any) -> int | None:
    if value in (None, ""):
        return None
    try:
        rank = int(value)
    except (TypeError, ValueError) as exc:
        raise TrackNormalizeError("rank must be an integer") from exc
    if rank < 1:
        raise TrackNormalizeError("rank must be >= 1")
    return rank


def normalize_track(payload: Any) -> NormalizedTrack:
    raw = _as_mapping(payload)
    missing = [key for key in _REQUIRED if raw.get(key) in (None, "")]
    if missing:
        raise TrackNormalizeError(f"missing required field(s): {', '.join(missing)}")
    kind = str(raw["kind"]).strip().lower()
    if kind not in TRACK_KINDS:
        raise TrackNormalizeError(f"kind must be one of {list(TRACK_KINDS)}, got {kind!r}")
    user_id = str(raw["user_id"]).strip()
    item_id = str(raw["item_id"]).strip()
    if not user_id or not item_id:
        raise TrackNormalizeError("user_id and item_id must be non-empty")
    try:
        occurred_at = parse_occurred_at(raw["occurred_at"])
    except EventNormalizeError as exc:
        raise TrackNormalizeError(str(exc)) from exc
    rank = _parse_rank(raw.get("rank"))
    if kind == TRACK_KIND_IMPRESSION and rank is None:
        raise TrackNormalizeError("impression requires rank >= 1")
    variant = _optional_str(raw, "variant")
    experiment_id = _optional_str(raw, "experiment_id")
    generated_at = _optional_str(raw, "generated_at")
    surface = track_surface(raw)
    if surface not in TRACK_SURFACES:
        raise TrackNormalizeError(f"surface must be one of {list(TRACK_SURFACES)}, got {surface!r}")
    event_id = supplied_event_id(raw)
    if event_id is None:
        event_id = _stable_event_id(
            kind=kind,
            user_id=user_id,
            item_id=item_id,
            occurred_at=_occurred_stamp(occurred_at),
            rank=rank,
            variant=variant,
            experiment_id=experiment_id,
            generated_at=generated_at,
            surface=surface,
        )
    return NormalizedTrack(
        kind=kind,
        user_id=user_id,
        item_id=item_id,
        rank=rank,
        occurred_at=occurred_at,
        event_id=event_id,
        variant=variant,
        experiment_id=experiment_id,
        generated_at=generated_at,
        surface=surface,
    )


def assign_missing_event_id(row: Mapping[str, Any]) -> dict[str, Any]:
    item = dict(row)
    if str(item.get("event_id") or ""):
        return item
    rank_raw = item.get("rank")
    try:
        rank = int(rank_raw) if rank_raw not in (None, "") else None
    except (TypeError, ValueError):
        rank = None
    item["event_id"] = _stable_event_id(
        kind=str(item.get("kind") or ""),
        user_id=str(item.get("user_id") or ""),
        item_id=str(item.get("item_id") or ""),
        occurred_at=_occurred_stamp(item.get("occurred_at")),
        rank=rank,
        variant=_optional_str(item, "variant"),
        experiment_id=_optional_str(item, "experiment_id"),
        generated_at=_optional_str(item, "generated_at"),
        surface=track_surface(item),
    )
    return item


def _occurred_stamp(value: Any) -> str:
    if isinstance(value, datetime):
        return value.isoformat()
    if value in (None, ""):
        return ""
    try:
        return parse_occurred_at(value).isoformat()
    except EventNormalizeError:
        return str(value)


def _stable_event_id(
    *,
    kind: str,
    user_id: str,
    item_id: str,
    occurred_at: str,
    rank: int | None,
    variant: str | None,
    experiment_id: str | None,
    generated_at: str | None,
    surface: str,
) -> str:
    parts: tuple[str, ...] = (
        kind,
        user_id,
        item_id,
        occurred_at,
        "" if rank is None else str(rank),
        variant or "",
        experiment_id or "",
        generated_at or "",
    )
    if surface != SURFACE_RECOMMENDATIONS:
        # Left out for recommendations so ids derived before surfaces existed stay the same.
        parts = (*parts, surface)
    return str(uuid5(NAMESPACE_URL, json.dumps(parts, separators=(",", ":"))))


__all__ = [
    "TRACK_KIND_CLICK",
    "TRACK_KIND_IMPRESSION",
    "NormalizedTrack",
    "TrackNormalizeError",
    "assign_missing_event_id",
    "normalize_track",
    "recommendation_rows",
    "track_surface",
]
