"""CTR/CVR attribution from impression and click tracks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

import pandas as pd

from cicerone.config.constants import SURFACE_RECOMMENDATIONS, TRACK_KIND_CLICK, TRACK_KIND_IMPRESSION
from cicerone.evaluation.metrics import (
    SliceMetrics,
    coalesce_column,
    distinct_priors_by_user,
    fill_blank_ids,
    merge_asof_events,
    metrics_by_impression_dimensions,
    metrics_for_impression_slice,
    normalized_frame,
    with_join_keys,
    with_str_ids,
)
from cicerone.io.recommendation_schema import (
    ITEM_COLUMN,
    RANK_COLUMN,
    SOURCE_COLUMN,
    USER_COLUMN,
    VARIANT_COLUMN,
)
from cicerone.track.normalize import track_surface

DEFAULT_CONVERSION_TYPE = "purchase"


@dataclass(frozen=True)
class TrackEvalReport:
    overall: SliceMetrics
    by_rank: dict[str, SliceMetrics] = field(default_factory=dict)
    by_source: dict[str, SliceMetrics] = field(default_factory=dict)
    by_variant: dict[str, SliceMetrics] = field(default_factory=dict)
    by_surface: dict[str, SliceMetrics] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "overall": self.overall.as_dict(),
            "by_rank": {key: value.as_dict() for key, value in sorted(self.by_rank.items())},
            "by_source": {key: value.as_dict() for key, value in sorted(self.by_source.items())},
            "by_variant": {key: value.as_dict() for key, value in sorted(self.by_variant.items())},
            "by_surface": {key: value.as_dict() for key, value in sorted(self.by_surface.items())},
        }


def conversion_event_types(
    configured: Sequence[str],
    *,
    primary_metric: str,
) -> tuple[str, ...]:
    if configured:
        return tuple(configured)
    if primary_metric in {"weighted", "ctr", "conversion"}:
        return (DEFAULT_CONVERSION_TYPE,)
    return (primary_metric,)


def filter_events_by_types(frame: pd.DataFrame, event_types: Sequence[str] | None) -> pd.DataFrame:
    if not event_types or frame.empty or "event_type" not in frame.columns:
        return frame
    return frame[frame["event_type"].astype(str).isin(set(event_types))]


def conversion_events(
    events: pd.DataFrame,
    configured: Sequence[str],
    *,
    primary_metric: str,
) -> pd.DataFrame:
    return filter_events_by_types(events, conversion_event_types(configured, primary_metric=primary_metric))


def variant_blank(values: pd.Series) -> pd.Series:
    return values.isna() | values.astype(str).str.strip().eq("")


def annotate_impression_source(
    impressions: pd.DataFrame, recommendations: pd.DataFrame | None
) -> pd.DataFrame:
    if impressions.empty:
        return impressions
    frame = impressions.copy()
    if recommendations is None or recommendations.empty or SOURCE_COLUMN not in recommendations.columns:
        if SOURCE_COLUMN not in frame.columns:
            frame[SOURCE_COLUMN] = None
        return frame
    recs = with_str_ids(recommendations)
    join_keys = [USER_COLUMN, ITEM_COLUMN]
    if VARIANT_COLUMN in frame.columns and VARIANT_COLUMN in recs.columns:
        blank = variant_blank(frame[VARIANT_COLUMN])
        rec_blank = variant_blank(recs[VARIANT_COLUMN])
        if bool(blank.any()):
            parts: list[pd.DataFrame] = []
            if bool((~blank).any()):
                parts.append(
                    annotate_impression_source(frame.loc[~blank].copy(), recs.loc[~rec_blank].copy())
                )
            parts.append(
                annotate_impression_source(frame.loc[blank].copy(), recs.drop(columns=[VARIANT_COLUMN]))
            )
            return pd.concat(parts, ignore_index=True)
        recs = recs.loc[~rec_blank].copy()
        if recs.empty:
            if SOURCE_COLUMN not in frame.columns:
                frame[SOURCE_COLUMN] = None
            return frame
        join_keys.append(VARIANT_COLUMN)
    keep = [USER_COLUMN, ITEM_COLUMN, SOURCE_COLUMN]
    if VARIANT_COLUMN in recs.columns:
        keep.append(VARIANT_COLUMN)
    if "generated_at" in recs.columns:
        keep.append("generated_at")
        recs["generated_at"] = pd.to_datetime(recs["generated_at"], utc=True, errors="coerce")
    recs = recs.loc[:, [column for column in keep if column in recs.columns]]
    if "generated_at" in recs.columns:
        recs = recs.sort_values("generated_at", kind="mergesort", na_position="first")
    latest = recs.drop_duplicates(subset=join_keys, keep="last")
    source_cols = [*join_keys, SOURCE_COLUMN]
    latest_source = latest.loc[:, source_cols]
    if "generated_at" in recs.columns and "generated_at" in frame.columns:
        frame["generated_at"] = pd.to_datetime(frame["generated_at"], utc=True, errors="coerce")
        snap = recs.dropna(subset=["generated_at"]).drop_duplicates(
            subset=[*join_keys, "generated_at"], keep="last"
        )
        merged = frame.merge(snap, on=[*join_keys, "generated_at"], how="left", suffixes=("", "_rec"))
        coalesce_column(merged, SOURCE_COLUMN)
        coalesce_column(merged, VARIANT_COLUMN)
        missing = merged["generated_at"].isna()
        if bool(missing.any()):
            filled = merged.loc[missing, join_keys].merge(
                latest_source, on=join_keys, how="left", suffixes=("", "_latest")
            )
            coalesce_column(filled, SOURCE_COLUMN)
            if SOURCE_COLUMN not in merged.columns:
                merged[SOURCE_COLUMN] = None
            if SOURCE_COLUMN in filled.columns:
                existing = merged.loc[missing, SOURCE_COLUMN]
                incoming = pd.Series(filled[SOURCE_COLUMN].to_numpy(), index=existing.index)
                merged.loc[missing, SOURCE_COLUMN] = existing.where(existing.notna(), incoming)
        return merged
    if "generated_at" not in recs.columns:
        merged = frame.merge(latest, on=join_keys, how="left", suffixes=("", "_rec"))
        coalesce_column(merged, SOURCE_COLUMN)
        coalesce_column(merged, VARIANT_COLUMN)
        return merged
    merged = frame.merge(latest_source, on=join_keys, how="left", suffixes=("", "_rec"))
    coalesce_column(merged, SOURCE_COLUMN)
    return merged


@dataclass(frozen=True)
class _ClickFrames:
    impressions: pd.DataFrame
    clicks: pd.DataFrame
    matched_clicks: pd.DataFrame
    window: timedelta


def _prepare_click_frames(
    track_rows: Sequence[Mapping[str, Any]] | pd.DataFrame,
    *,
    window_hours: float,
    recommendations: pd.DataFrame | None = None,
    annotate_source: bool = False,
) -> _ClickFrames | None:
    rows = normalized_frame(track_rows)
    window = timedelta(hours=float(window_hours))
    if rows.empty or "kind" not in rows.columns:
        return None
    impressions = rows[rows["kind"].astype(str) == TRACK_KIND_IMPRESSION].copy()
    clicks = rows[rows["kind"].astype(str) == TRACK_KIND_CLICK].copy()
    impressions = with_join_keys(impressions)
    if impressions.empty:
        return None
    clicks = with_join_keys(clicks)
    if annotate_source:
        impressions = annotate_impression_source(impressions, recommendations)
        impressions = impressions.copy()
    impressions = fill_blank_ids(impressions)
    if not clicks.empty:
        clicks = fill_blank_ids(clicks)
    matched_clicks = merge_asof_events(clicks, impressions, window=window) if not clicks.empty else clicks
    return _ClickFrames(impressions, clicks, matched_clicks, window)


@dataclass(frozen=True)
class _AttributedFrames:
    impressions: pd.DataFrame
    matched_clicks: pd.DataFrame
    view_conversions: pd.DataFrame
    click_conversions: pd.DataFrame

    def overall(self) -> SliceMetrics:
        return metrics_for_impression_slice(
            self.impressions, self.matched_clicks, self.view_conversions, self.click_conversions
        )


def _attribute(prepared: _ClickFrames | None, conv: pd.DataFrame) -> _AttributedFrames | None:
    if prepared is None:
        return None
    return _AttributedFrames(
        impressions=prepared.impressions,
        matched_clicks=prepared.matched_clicks,
        view_conversions=(
            merge_asof_events(conv, prepared.impressions, window=prepared.window) if not conv.empty else conv
        ),
        click_conversions=_click_conversions(conv, prepared.matched_clicks, prepared.window),
    )


def _rows_by_surface(rows: pd.DataFrame) -> dict[str, pd.DataFrame]:
    if rows.empty:
        return {}
    if "surface" not in rows.columns:
        return {SURFACE_RECOMMENDATIONS: rows}
    named = rows.assign(
        surface=[track_surface({"surface": None if pd.isna(name) else name}) for name in rows["surface"]]
    )
    return {str(surface): group for surface, group in named.groupby("surface")}


def evaluate_tracking(
    *,
    track_rows: Sequence[Mapping[str, Any]] | pd.DataFrame,
    conversions: pd.DataFrame,
    recommendations: pd.DataFrame | None = None,
    window_hours: float = 24.0,
) -> TrackEvalReport:
    """Score ``recommendations`` rows; other surfaces appear only in ``by_surface``."""
    empty = SliceMetrics(0, 0, 0, 0, 0.0, 0.0, 0.0, 0)
    conv = normalized_frame(conversions)
    conv = with_join_keys(conv) if not conv.empty and "event_type" in conv.columns else pd.DataFrame()
    rows = _rows_by_surface(normalized_frame(track_rows))
    main_rows = rows.pop(SURFACE_RECOMMENDATIONS, pd.DataFrame())
    by_surface: dict[str, SliceMetrics] = {}
    for surface, surface_rows in rows.items():
        # Attributed apart from the other lists: a click counts only for the list it came from.
        attributed = _attribute(_prepare_click_frames(surface_rows, window_hours=window_hours), conv)
        if attributed is not None:
            by_surface[surface] = attributed.overall()
    main = _attribute(
        _prepare_click_frames(
            main_rows, window_hours=window_hours, recommendations=recommendations, annotate_source=True
        ),
        conv,
    )
    if main is None:
        if by_surface:
            by_surface[SURFACE_RECOMMENDATIONS] = empty
        return TrackEvalReport(overall=empty, by_surface=by_surface)
    overall = main.overall()
    sliced = metrics_by_impression_dimensions(
        main.impressions,
        main.matched_clicks,
        main.view_conversions,
        main.click_conversions,
        (RANK_COLUMN, SOURCE_COLUMN, VARIANT_COLUMN),
    )
    return TrackEvalReport(
        overall=overall,
        by_rank=sliced.get(RANK_COLUMN, {}),
        by_source=sliced.get(SOURCE_COLUMN, {}),
        by_variant=sliced.get(VARIANT_COLUMN, {}),
        by_surface={SURFACE_RECOMMENDATIONS: overall, **by_surface},
    )


def _click_conversions(conv: pd.DataFrame, matched_clicks: pd.DataFrame, window: timedelta) -> pd.DataFrame:
    """Conversions after a click, keyed to the clicked impression so one impression counts once."""
    if conv.empty or matched_clicks.empty:
        return conv.iloc[0:0]
    by_impression = matched_clicks.assign(event_id=matched_clicks["prior_event_id"])
    return merge_asof_events(conv, by_impression, window=window)


def user_track_outcomes(
    *,
    track_rows: Sequence[Mapping[str, Any]] | pd.DataFrame,
    conversions: pd.DataFrame,
    primary_metric: str,
    attribution: str,
    window_hours: float,
) -> dict[str, float]:
    """Per-user CTR or attributed CVR (conversions / impressions) for experiments."""
    report_users: dict[str, float] = {}
    prepared = _prepare_click_frames(track_rows, window_hours=window_hours)
    if prepared is None:
        return report_users
    impressions = prepared.impressions
    matched_clicks = prepared.matched_clicks
    window = prepared.window
    conv = with_join_keys(normalized_frame(conversions))
    if attribution == "click":
        attributed = _click_conversions(conv, matched_clicks, window)
    else:
        attributed = merge_asof_events(conv, impressions, window=window) if not conv.empty else conv.iloc[0:0]
    impression_counts = impressions.groupby(USER_COLUMN).size()
    click_counts = distinct_priors_by_user(matched_clicks)
    conversion_counts = distinct_priors_by_user(attributed)
    for user_id, n_imp in impression_counts.items():
        user = str(user_id)
        n_clicks = float(click_counts.get(user, 0)) if not click_counts.empty else 0.0
        n_conv = float(conversion_counts.get(user, 0)) if not conversion_counts.empty else 0.0
        if primary_metric == "ctr":
            capped_clicks = min(n_clicks, float(n_imp))
            report_users[user] = capped_clicks / float(n_imp)
        else:
            capped = min(n_conv, float(n_imp))
            report_users[user] = capped / float(n_imp)
    return report_users
