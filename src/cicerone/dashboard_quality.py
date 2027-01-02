"""Dashboard Quality page: CTR/CVR and optional production replay."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from decimal import Decimal
from functools import partial
from itertools import pairwise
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
from cicerone.evaluation.tracking import TrackEvalReport, conversion_event_types, evaluate_tracking
from cicerone.events.store import load_recommendations_for_users
from cicerone.io.base import ManifestReader
from cicerone.io.recommendation_schema import ITEM_COLUMN, SOURCE_COLUMN, USER_COLUMN, VARIANT_COLUMN
from cicerone.track.normalize import recommendation_rows
from cicerone.track.store import TrackStore, open_track_store
from cicerone.track.store_common import iso_utc, lookback_since

logger = logging.getLogger(__name__)
_CATALOG_PREFIXES = ("CatalogCoverage", "MeanInvUserFreq", "AvgRecPopularity")
_DIVERSITY_PREFIXES = ("IntraListDiversity", "Serendipity")
_TRACK_REC_COLUMNS = (USER_COLUMN, ITEM_COLUMN, SOURCE_COLUMN, VARIANT_COLUMN, "generated_at")
_TRACK_EVAL = TypeAdapter(TrackEvalReport)
_SERVED_EVAL = TypeAdapter(ServedEvalReport)
# Replay metrics compared with the previous run.
_DELTA_PREFIXES = {
    "ndcg": "NDCG",
    "coverage": "CatalogCoverage",
    "miuf": "MeanInvUserFreq",
    "popularity": "AvgRecPopularity",
    "ild": "IntraListDiversity",
    "serendipity": "Serendipity",
}
T = TypeVar("T")


@dataclass(frozen=True)
class EvalReport:
    """One job's scores, from the stored report or from its manifest."""

    generated_at: str | None = None
    track_eval: TrackEvalReport | None = None
    served_eval: ServedEvalReport | None = None

    @property
    def served_at(self) -> str | None:
        return iso_utc(self.served_eval.generated_at) if self.served_eval else None

    @property
    def stamp(self) -> str | None:
        return self.generated_at or self.served_at

    @property
    def ctr(self) -> float | None:
        return self.track_eval.overall.ctr if self.track_eval else None

    @property
    def cvr_click(self) -> float | None:
        return self.track_eval.overall.cvr_click if self.track_eval else None


def _parse_report(raw: Mapping[str, Any]) -> EvalReport:
    return EvalReport(
        # A manifest table made by hand can hold a datetime.
        generated_at=iso_utc(raw.get("generated_at")),
        track_eval=_parse_section(_TRACK_EVAL, raw.get("track_eval")),
        served_eval=_parse_section(_SERVED_EVAL, raw.get("served_eval")),
    )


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
    report = EvalReport()
    error: str | None = None
    try:
        report = _parse_report(store.read_eval() or {})
    except OPTIONAL_IO_ERRORS as exc:
        log_caught("Failed to read track eval report", exc, log=logger)
        error = "Could not load quality metrics."
    track_eval, served_eval = report.track_eval, report.served_eval
    track_live = False
    if track_eval is None and settings.track.enabled:
        track_eval = _live_track_eval(settings, store)
        track_live = track_eval is not None
        if track_live:
            error = None
    ranking_metrics, catalog_metrics, diversity_metrics = _split_replay_metrics(served_eval)
    recent_runs: list[EvalReport] = []
    if reader is not None:
        history = try_load(
            "read manifests for Quality history",
            partial(reader.read_recent, settings.dashboard.history_limit),
            [],
            log=logger,
            errors=OPTIONAL_STORE_READ_ERRORS,
        )
        recent_runs = _scored_runs(history)
    return {
        "track_enabled": settings.track.enabled,
        "eval_enabled": settings.eval.enabled,
        "log_impressions": settings.serve.log_impressions,
        "track_eval": track_eval,
        "served_eval": served_eval,
        "ranking_metrics": ranking_metrics,
        "catalog_metrics": catalog_metrics,
        "diversity_metrics": diversity_metrics,
        "track_as_of": None if track_live else report.stamp,
        "track_live": track_live,
        "replay_metric_names": _source_metric_names(served_eval),
        "quality_deltas": _quality_deltas(
            EvalReport(report.generated_at, track_eval, served_eval), recent_runs, track_live=track_live
        ),
        "quality_history": [_history_row(run) for run in recent_runs],
        "quality_history_single": len(recent_runs) == 1 and settings.output.kind == "dataset",
        "rank_curve_inverted": _rank_curve_inverted(track_eval, settings.track.min_impressions),
        "error": error,
        "empty_track": (not settings.track.enabled) or _no_impressions(track_eval),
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


def _metric_at_largest_k(
    served_eval: ServedEvalReport | None, prefix: str
) -> tuple[str | None, float | None]:
    metrics = served_eval.metrics if served_eval else {}
    parts = {name: name.partition("@") for name in metrics}
    cutoffs = {k: name for name, (stem, _, k) in parts.items() if stem == prefix and k.isdecimal()}
    if not cutoffs:
        return None, None
    # Decimal, because int() refuses more than 4300 digits.
    name = cutoffs[max(cutoffs, key=Decimal)]
    return name, metrics[name]


def _scored_runs(history: list[dict[str, Any]]) -> list[EvalReport]:
    runs = [
        _parse_report(run)
        for run in history
        if run.get("triggered_by") != "incremental" and run.get("status") in (None, "success")
    ]
    return [run for run in runs if run.track_eval or run.served_eval]


def _history_row(run: EvalReport) -> dict[str, Any]:
    ndcg_name, ndcg = _metric_at_largest_k(run.served_eval, "NDCG")
    coverage_name, coverage = _metric_at_largest_k(run.served_eval, "CatalogCoverage")
    return {
        "generated_at": run.generated_at,
        "ctr": run.ctr,
        "cvr_click": run.cvr_click,
        "ndcg": ndcg,
        "ndcg_name": ndcg_name,
        "coverage": coverage,
        "coverage_name": coverage_name,
    }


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


def _previous_run(current: EvalReport, history: list[EvalReport]) -> EvalReport | None:
    """The newest run before ``current``, which is usually in ``history`` itself."""
    if current.stamp is None:
        return history[1] if len(history) > 1 else None
    for run in history:
        if run.generated_at and run.generated_at > current.stamp:
            continue
        if run.served_at and run.served_at == current.served_at:
            continue
        return run
    return None


def _quality_deltas(
    current: EvalReport, history: list[EvalReport], *, track_live: bool
) -> dict[str, str | None]:
    previous = _previous_run(current, history) or EvalReport()
    # Live metrics are newer than every stored run.
    track_previous = next(iter(history), EvalReport()) if track_live else previous
    out: dict[str, str | None] = {
        "ctr": _format_delta_rate(current.ctr, track_previous.ctr),
        "cvr_click": _format_delta_rate(current.cvr_click, track_previous.cvr_click),
    }
    for key, prefix in _DELTA_PREFIXES.items():
        name, value = _metric_at_largest_k(current.served_eval, prefix)
        previous_name, previous_value = _metric_at_largest_k(previous.served_eval, prefix)
        out[f"{key}_name"] = name
        out[key] = _format_delta_metric(value, previous_value if name == previous_name else None)
    return out


def _rank_curve_inverted(track_eval: TrackEvalReport | None, min_impressions: int) -> bool:
    if track_eval is None:
        return False
    floor = min_impressions if min_impressions > 0 else 100
    points = sorted((rank, row.ctr) for rank, row in track_eval.by_rank.items() if row.n_impressions >= floor)
    return any(left[1] < right[1] for left, right in pairwise(points))


def _no_impressions(track_eval: TrackEvalReport | None) -> bool:
    if track_eval is None:
        return True
    return not any(row.n_impressions for row in (track_eval.overall, *track_eval.by_surface.values()))


def _recommendations_for_track(settings: Settings, rows: list[dict[str, Any]]) -> pd.DataFrame | None:
    user_ids = list(dict.fromkeys(str(row[USER_COLUMN]) for row in rows if row.get(USER_COLUMN)))
    frame = load_recommendations_for_users(settings.output, user_ids)
    if frame.empty:
        return None
    keep = [column for column in _TRACK_REC_COLUMNS if column in frame.columns]
    if not keep:
        return None
    return frame.loc[:, keep]


def _live_track_eval(settings: Settings, store: TrackStore) -> TrackEvalReport | None:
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
        )
    except OPTIONAL_EVAL_ERRORS as exc:
        log_caught("Failed to compute live track eval", exc, log=logger)
        return None
