"""Pydantic models for the serve API — drive FastAPI's OpenAPI schema."""

from __future__ import annotations

from pydantic import BaseModel, Field

from cicerone.config.constants import DEFAULT_SERVE_BATCH_USERS, DEFAULT_SERVE_MAX_K, TRACK_SURFACES


class HealthResponse(BaseModel):
    status: str = Field(examples=["ok"])


class SourceContribution(BaseModel):
    label: str = Field(description="Strategy source label", examples=["personalized"])
    rank: int | None = Field(default=None, ge=1, description="Rank of this item within that strategy")
    weight: float | None = Field(default=None, description="Combiner weight for this source")
    contribution: float | None = Field(
        default=None,
        description="RRF term weight/(rrf_k+rank); null under priority combine",
    )


class BoostHit(BaseModel):
    name: str = Field(description="Boost rule name from features.toml")
    factor: float = Field(description="Multiplier applied by this rule")


class SimilarItem(BaseModel):
    item_id: str = Field(description="History item that shares catalog attributes")
    score: float = Field(description="Jaccard overlap of item feature tokens")


class MatchedAttribute(BaseModel):
    column: str = Field(description="Item feature column")
    value: str = Field(description="Shared feature value")


class RecommendationReasons(BaseModel):
    sources: list[SourceContribution] = Field(default_factory=list)
    boosts: list[BoostHit] = Field(default_factory=list)
    similar_items: list[SimilarItem] = Field(default_factory=list)
    matched_attributes: list[MatchedAttribute] = Field(default_factory=list)


class RecommendationItem(BaseModel):
    item_id: str = Field(description="Catalog item identifier")
    rank: int = Field(ge=1, description="1-based position in the returned list")
    score: float = Field(description="Score from the batch job (strategy- or blend-specific)")
    source: str = Field(
        description=(
            "Origin label: personalized, item_based, sequential, ease, als, content_fallback, "
            "popular_fallback, popular_in_category, latest, random, or blended when more than one "
            "list voted. An incremental flush labels only its event-derived boost rows incremental; "
            "preserved and refilled rows keep their own labels. Weighted fusion joins labels in "
            "models order, e.g. popular_fallback+latest."
        ),
        examples=["blended"],
    )
    reasons: RecommendationReasons | None = Field(
        default=None,
        description="Why this item was ranked: contributing sources, boosts, similar history items",
    )


class RecommendationsResponse(BaseModel):
    generated_at: str | None = Field(
        default=None,
        description="ISO timestamp from the last job-run manifest (also sent as X-Generated-At)",
        examples=["2026-08-04T03:00:00+00:00"],
    )
    user_id: str = Field(description="Echo of the requested user_id path parameter")
    fallback: bool = Field(
        description="True when the cold-start list was used because the user had no personal rows",
    )
    items: list[RecommendationItem] = Field(description="Ordered top-K recommendations")
    experiment_id: str | None = Field(
        default=None,
        description="Active experiment id when [experiment] is enabled; null otherwise",
        examples=["rrf-vs-blend-2026-08"],
    )
    variant: str | None = Field(
        default=None,
        description="Sticky assignment for this user_id when an experiment is active; null otherwise",
        examples=["control"],
    )


class RecommendationsBatchRequest(BaseModel):
    user_ids: list[str] = Field(
        min_length=1,
        max_length=DEFAULT_SERVE_BATCH_USERS,
        description="User ids to look up. Order is preserved; duplicates are dropped.",
    )
    limit: int | None = Field(
        default=None,
        gt=0,
        le=DEFAULT_SERVE_MAX_K,
        description="Top-K rows per user; default is [serve].default_k",
    )
    category: str | None = Field(
        default=None,
        description="Keep only items whose configured category column matches this value",
    )
    exclude_unavailable: bool = Field(
        default=True,
        description="Re-apply item_availability_filters against the items snapshot",
    )
    exclude_consumed: bool | None = Field(
        default=None,
        description="Drop items in each user's live input/incremental events",
    )


class RecommendationsBatchResponse(BaseModel):
    generated_at: str | None = Field(
        default=None,
        description="ISO timestamp from the last job-run manifest (also sent as X-Generated-At)",
        examples=["2026-08-04T03:00:00+00:00"],
    )
    users: list[RecommendationsResponse] = Field(
        description="One GET /recommendations body per requested user_id, same order",
    )


class ItemScore(BaseModel):
    item_id: str = Field(description="Catalog item identifier")
    popular_score: float = Field(description="Sum of weighted interactions for this item")
    latest_score: float = Field(description="Same sum restricted to the latest window (14 days)")
    n_users: int = Field(description="Distinct users in the full (non-window) interactions", ge=0)


class ItemScoresResponse(BaseModel):
    items: list[ItemScore] = Field(description="Catalog scores, ordered by item_id")
    next_cursor: str | None = Field(
        default=None,
        description="Pass as cursor to fetch the next page; null when this page is last",
    )


class ErrorDetail(BaseModel):
    detail: str


class ValidationErrorItem(BaseModel):
    """One Pydantic validation failure (matches ``ValidationError.errors()`` entries)."""

    type: str
    loc: list[str | int]
    msg: str
    input: object | None = None
    ctx: dict[str, object] | None = None


class ValidationErrorDetail(BaseModel):
    """Structured 400 body when ingest fails Pydantic field validation."""

    detail: list[ValidationErrorItem]


class InteractionEvent(BaseModel):
    user_id: str = Field(description="User identifier")
    item_id: str = Field(description="Item identifier")
    event_type: str = Field(
        description=(
            "Types missing from features.toml [event_weights] carry no weight; "
            "without a features.toml, every type counts as a signal and quantity's size "
            "affects only the popular ranking, except online refresh, which uses the "
            "artifact's config"
        ),
    )
    quantity: int = Field(default=1, ge=1, description="Optional count; default 1")
    occurred_at: str | int | float = Field(
        description=(
            "ISO-8601 timestamp with timezone (Z or explicit offset), or Unix epoch "
            "seconds (UTC); converted to UTC"
        ),
        examples=["2026-08-13T12:00:00Z", 1724000000],
    )
    event_id: str | None = Field(default=None, description="Optional idempotency id")
    idempotency_key: str | None = Field(default=None, description="Alias for event_id")


class EventsIngestRequest(BaseModel):
    events: list[InteractionEvent] = Field(description="Batch of interaction events")


class EventsIngestResponse(BaseModel):
    accepted: int = Field(
        description=(
            "Novel events queued in the webhook source. Not flushed, not written, "
            "and not yet visible on GET /recommendations"
        )
    )
    event_ids: list[str] = Field(description="Assigned or provided event ids")


class TrackEvent(BaseModel):
    kind: str = Field(description="impression or click")
    user_id: str = Field(description="User identifier")
    item_id: str = Field(description="Item identifier on the recommendation list")
    rank: int | None = Field(
        default=None,
        ge=1,
        description="1-based list slot; required for impression; not the CTR join key",
    )
    occurred_at: str | int | float = Field(
        description=(
            "ISO-8601 timestamp with timezone (Z or explicit offset), or Unix epoch "
            "seconds (UTC); converted to UTC"
        ),
        examples=["2026-08-28T12:00:00Z", 1724000000],
    )
    event_id: str | None = Field(default=None, description="Optional idempotency id")
    idempotency_key: str | None = Field(default=None, description="Alias for event_id")
    variant: str | None = Field(default=None, description="Experiment variant when known")
    experiment_id: str | None = Field(default=None, description="Experiment id when known")
    generated_at: str | None = Field(default=None, description="Recommendation batch timestamp")
    surface: str | None = Field(
        default=None,
        description=(
            f"List the item was shown on: {', '.join(TRACK_SURFACES)}. "
            "Send the surface from the response body; omitted means recommendations"
        ),
        examples=["popular"],
    )


class TrackIngestRequest(BaseModel):
    events: list[TrackEvent] = Field(description="Batch of impression/click events")


class TrackIngestResponse(BaseModel):
    accepted: int = Field(description="Number of new rows written (duplicates skipped)")
    event_ids: list[str] = Field(description="Event ids of newly written rows")


class CatalogRowResponse(BaseModel):
    row: dict[str, object]


class CatalogWriteResponse(BaseModel):
    accepted: int = Field(ge=0)


class CatalogEventsResponse(BaseModel):
    user_id: str
    events: list[dict[str, object]]


class SurfaceItem(BaseModel):
    item_id: str
    rank: int = Field(ge=1)
    score: float
    source: str


class SurfaceResponse(BaseModel):
    generated_at: str | None = None
    surface: str | None = Field(
        default=None,
        description="Name of this list; send it back as surface on POST /track",
    )
    items: list[SurfaceItem]


class SimilarResponse(SurfaceResponse):
    item_id: str


class SessionRecommendRequest(BaseModel):
    items: list[str] = Field(
        default_factory=list,
        max_length=DEFAULT_SERVE_MAX_K,
        description="Item ids in this anonymous session",
    )
    user_id: str | None = Field(
        default=None,
        description=(
            "User or session id to log impressions under when [serve].log_impressions is on; "
            "it does not change the list, and without it nothing is logged"
        ),
    )


class SessionRecommendResponse(SurfaceResponse):
    fallback: bool = Field(description="True when no usable neighbor remained and popular was used")
