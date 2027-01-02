"""Dashboard Quality page: CTR/CVR and optional production replay."""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any, TypeVar

import pandas as pd
from pydantic import TypeAdapter, ValidationError

from cicerone.config import Settings
from cicerone.errors import (
    OPTIONAL_EVAL_ERRORS,
    OPTIONAL_IO_ERRORS,
    OPTIONAL_STORE_READ_ERRORS,
    log_caught,
    try_load,
)
from cicerone.evaluation.context import (
    conversion_events_for_settings,
    generated_ats_from_track,
    load_metric_events,
    prefer_history,
)
from cicerone.evaluation.served import ServedEvalReport
from cicerone.evaluation.tracking import conversion_event_types, evaluate_tracking
from cicerone.events.store import load_recommendations_for_users
from cicerone.io.base import ManifestReader
from cicerone.io.recommendation_schema import ITEM_COLUMN, SOURCE_COLUMN, USER_COLUMN, VARIANT_COLUMN
from cicerone.track.normalize import recommendation_rows
from cicerone.track.store import TrackStore, open_track_store
from cicerone.track.store_common import lookback_since

logger = logging.getLogger(__name__)
_CATALOG_PREFIXES = ("CatalogCoverage", "MeanInvUserFreq", "AvgRecPopularity")
_DIVERSITY_PREFIXES = ("IntraListDiversity", "Serendipity")
# Replay metrics compared with the previous run.
_DELTA_PREFIXES = {
    "ndcg": "NDCG",
    "coverage": "CatalogCoverage",
    "miuf": "MeanInvUserFreq",
    "popularity": "AvgRecPopularity",
    "ild": "IntraListDiversity",
    "serendipity": "Serendipity",
}
_TRACK_REC_COLUMNS = (USER_COLUMN, ITEM_COLUMN, SOURCE_COLUMN, VARIANT_COLUMN, "generated_at")
_SERVED_EVAL = TypeAdapter(ServedEvalReport)
T = TypeVar("T")


def _parse_section(adapter: TypeAdapter[T], raw: Any) -> T | None:
    if raw is None or raw == "":
        return None
    try:
        # Manifests hold the section as a JSON string, the stored report as an object.
        return adapter.validate_json(raw) if isinstance(raw, str) else adapter.validate_python(raw)
    except ValidationError as exc:
        log_caught("Ignoring an unreadable eval section", exc, log=logger)
        return None


def quality_context(settings: Settings, reader: ManifestReader | None = None) -> dict[str, Any]:
    store = open_track_store(settings)
    report: dict[str, Any] | None = None
    error: str | None = None
    try:
        report = store.read_eval()
    except OPTIONAL_IO_ERRORS as exc:
        log_caught("Failed to read track eval report", exc, log=logger)
        error = "Could not load quality metrics."
    track_eval = None
    served_eval = None
    if isinstance(report, dict):
        raw_track = report.get("track_eval")
        track_eval = raw_track if isinstance(raw_track, dict) else None
        served_eval = _parse_section(_SERVED_EVAL, report.get("served_eval"))
    used_live_track = False
    if track_eval is None and settings.track.enabled:
        track_eval = _live_track_eval(settings, store)
        used_live_track = track_eval is not None
        if used_live_track:
            error = None
    empty_track = (not settings.track.enabled) or _no_impressions(track_eval)
    track_as_of = None
    track_live = used_live_track
    if not used_live_track:
        if isinstance(report, dict):
            raw_as_of = report.get("generated_at")
            if isinstance(raw_as_of, str) and raw_as_of:
                track_as_of = raw_as_of
        if track_as_of is None and served_eval is not None:
            track_as_of = served_eval.generated_at or None
    ranking_metrics, catalog_metrics, diversity_metrics = _split_replay_metrics(served_eval)
    recent_runs: list[dict[str, Any]] = []
    history_single = False
    if reader is not None:
        history = try_load(
            "read manifests for Quality history",
            partial(reader.read_recent, settings.dashboard.history_limit),
            [],
            log=logger,
            errors=OPTIONAL_STORE_READ_ERRORS,
        )
        recent_runs = _quality_history(history)
        history_single = len(recent_runs) == 1 and settings.output.kind == "dataset"
    current_stamp = _eval_stamp(report.get("generated_at") if isinstance(report, dict) else None)
    if current_stamp is None:
        current_stamp = _eval_stamp(served_eval.generated_at) if served_eval else None
    return {
        "track_enabled": settings.track.enabled,
        "eval_enabled": settings.eval.enabled,
        "log_impressions": settings.serve.log_impressions,
        "track_eval": track_eval,
        "served_eval": served_eval,
        "ranking_metrics": ranking_metrics,
        "catalog_metrics": catalog_metrics,
        "diversity_metrics": diversity_metrics,
        "track_as_of": track_as_of,
        "track_live": track_live,
        "replay_metric_names": _source_metric_names(served_eval),
        "quality_deltas": _quality_deltas(
            track_eval,
            served_eval,
            recent_runs,
            track_live=used_live_track,
            current_stamp=current_stamp,
        ),
        "quality_history": recent_runs,
        "quality_history_single": history_single,
        "rank_curve_inverted": _rank_curve_inverted(track_eval, settings.track.min_impressions),
        "error": error,
        "empty_track": empty_track,
    }


def _source_metric_names(served_eval: ServedEvalReport | None) -> list[str]:
    if served_eval is None:
        return []
    return list(dict.fromkeys(name for metrics in served_eval.by_source.values() for name in metrics))


def _split_replay_metrics(
    served_eval: ServedEvalReport | None,
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    ranking: dict[str, float] = {}
    catalog: dict[str, float] = {}
    diversity: dict[str, float] = {}
    for name, value in (served_eval.metrics if served_eval else {}).items():
        if name.startswith(_CATALOG_PREFIXES):
            catalog[name] = value
        elif name.startswith(_DIVERSITY_PREFIXES):
            diversity[name] = value
        else:
            ranking[name] = value
    return ranking, catalog, diversity


def _parse_eval_blob(raw: object) -> dict[str, Any] | None:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _overall_float(track_eval: dict[str, Any] | None, key: str) -> float | None:
    if not track_eval:
        return None
    overall = track_eval.get("overall")
    if not isinstance(overall, dict):
        return None
    try:
        return float(overall[key])
    except (KeyError, TypeError, ValueError):
        return None


def _metric_at_largest_k(
    served_eval: ServedEvalReport | None, prefix: str
) -> tuple[str | None, float | None]:
    metrics = served_eval.metrics if served_eval else {}
    parts = {name: name.partition("@") for name in metrics}
    cutoffs = {k: name for name, (stem, _, k) in parts.items() if stem == prefix and k.isdecimal()}
    if not cutoffs:
        return None, None
    name = cutoffs[max(cutoffs, key=lambda k: (len(k), k))]
    return name, metrics[name]


def _quality_history(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run in history:
        if run.get("triggered_by") == "incremental":
            continue
        status = run.get("status")
        if status not in (None, "success"):
            continue
        track_eval = _parse_eval_blob(run.get("track_eval"))
        served_eval = _parse_section(_SERVED_EVAL, run.get("served_eval"))
        if track_eval is None and served_eval is None:
            continue
        ndcg_name, ndcg = _metric_at_largest_k(served_eval, "NDCG")
        coverage_name, coverage = _metric_at_largest_k(served_eval, "CatalogCoverage")
        rows.append(
            {
                "generated_at": run.get("generated_at"),
                "track_eval": track_eval,
                "served_eval": served_eval,
                "ctr": _overall_float(track_eval, "ctr"),
                "cvr_click": _overall_float(track_eval, "cvr_click"),
                "ndcg": ndcg,
                "ndcg_name": ndcg_name,
                "coverage": coverage,
                "coverage_name": coverage_name,
            }
        )
    return rows


def _format_delta_rate(current: float | None, previous: float | None) -> str:
    if current is None or previous is None:
        return "—"
    delta = current - previous
    return f"{'+' if delta > 0 else ''}{delta * 100:.2f} pp"


def _format_delta_metric(current: float | None, previous: float | None) -> str:
    if current is None or previous is None:
        return "—"
    delta = current - previous
    return f"{'+' if delta > 0 else ''}{delta:.4f}"


def _eval_stamp(value: object) -> str | None:
    if isinstance(value, str) and value:
        return value
    return None


def _previous_run(
    history: list[dict[str, Any]], served_eval: ServedEvalReport | None, *, current_stamp: str | None
) -> dict[str, Any] | None:
    """The newest run before the current report, which is usually in ``history`` itself."""
    if current_stamp is None:
        return history[1] if len(history) > 1 else None
    served_at = served_eval.generated_at if served_eval else None
    for row in history:
        row_stamp = _eval_stamp(row.get("generated_at"))
        if row_stamp and row_stamp > current_stamp:
            continue
        if served_at and row["served_eval"] and row["served_eval"].generated_at == served_at:
            continue
        return row
    return None


def _quality_deltas(
    track_eval: dict[str, Any] | None,
    served_eval: ServedEvalReport | None,
    history: list[dict[str, Any]],
    *,
    track_live: bool,
    current_stamp: str | None = None,
) -> dict[str, str | None]:
    previous = _previous_run(history, served_eval, current_stamp=current_stamp) or {}
    # Live metrics are newer than every stored run.
    track_previous = next(iter(history), {}) if track_live else previous
    out: dict[str, str | None] = {
        rate: _format_delta_rate(_overall_float(track_eval, rate), track_previous.get(rate))
        for rate in ("ctr", "cvr_click")
    }
    for key, prefix in _DELTA_PREFIXES.items():
        name, value = _metric_at_largest_k(served_eval, prefix)
        previous_name, previous_value = _metric_at_largest_k(previous.get("served_eval"), prefix)
        out[f"{key}_name"] = name
        out[key] = _format_delta_metric(value, previous_value if name == previous_name else None)
    return out


def _rank_curve_inverted(track_eval: dict[str, Any] | None, min_impressions: int) -> bool:
    if not track_eval:
        return False
    by_rank = track_eval.get("by_rank")
    if not isinstance(by_rank, dict):
        return False
    floor = min_impressions if min_impressions > 0 else 100
    points: list[tuple[int, float]] = []
    for rank, raw in by_rank.items():
        if not isinstance(raw, dict):
            continue
        try:
            impressions = int(raw.get("n_impressions") or 0)
            if impressions < floor:
                continue
            points.append((int(rank), float(raw["ctr"])))
        except (TypeError, ValueError, KeyError):
            continue
    points.sort()
    if len(points) < 2:
        return False
    return any(left[1] < right[1] for left, right in zip(points, points[1:], strict=False))


def _no_impressions(track_eval: dict[str, Any] | None) -> bool:
    if not track_eval:
        return True
    by_surface = track_eval.get("by_surface")
    slices = [track_eval.get("overall"), *(by_surface.values() if isinstance(by_surface, dict) else ())]
    return not any(isinstance(row, dict) and int(row.get("n_impressions") or 0) > 0 for row in slices)


def _recommendations_for_track(settings: Settings, rows: list[dict[str, Any]]) -> pd.DataFrame | None:
    user_ids = list(dict.fromkeys(str(row[USER_COLUMN]) for row in rows if row.get(USER_COLUMN)))
    frame = load_recommendations_for_users(settings.output, user_ids)
    if frame.empty:
        return None
    keep = [column for column in _TRACK_REC_COLUMNS if column in frame.columns]
    if not keep:
        return None
    return frame.loc[:, keep]


def _live_track_eval(settings: Settings, store: TrackStore) -> dict[str, Any] | None:
    try:
        since = lookback_since(settings.track.attribution_window_hours)
        rows = store.read_rows(since=since)
    except OPTIONAL_IO_ERRORS as exc:
        log_caught("Failed to read track rows for Quality", exc, log=logger)
        return None
    if not rows:
        return None
    conversions = pd.DataFrame()
    recs = None
    try:
        list_rows = recommendation_rows(rows)
        wanted = generated_ats_from_track(list_rows)

        def _load_conversions() -> pd.DataFrame:
            types = conversion_event_types(
                settings.track.conversion_event_types,
                primary_metric=settings.experiment.primary_metric,
            )
            return conversion_events_for_settings(
                load_metric_events(settings, event_types=types, since=since),
                settings,
            )

        def _load_recs() -> pd.DataFrame | None:
            return _recommendations_for_track(settings, list_rows)

        def _load_history() -> pd.DataFrame | None:
            if not wanted:
                return None
            return store.read_history(generated_ats=wanted)

        with ThreadPoolExecutor(max_workers=3) as pool:
            conv_f = pool.submit(
                try_load,
                "load conversions for live Quality metrics",
                _load_conversions,
                pd.DataFrame(),
                log=logger,
            )
            recs_f = pool.submit(
                try_load, "load recommendations for live Quality metrics", _load_recs, None, log=logger
            )
            hist_f = pool.submit(
                try_load, "read recommendation history for Quality", _load_history, None, log=logger
            )
            conversions = conv_f.result()
            recs = prefer_history(hist_f.result(), recs_f.result())
    except OPTIONAL_IO_ERRORS as exc:
        log_caught("Failed to load conversions for live Quality metrics", exc, log=logger)
    try:
        return evaluate_tracking(
            track_rows=rows,
            conversions=conversions,
            recommendations=recs,
            window_hours=settings.track.attribution_window_hours,
        ).as_dict()
    except OPTIONAL_EVAL_ERRORS as exc:
        log_caught("Failed to compute live track eval", exc, log=logger)
        return None
