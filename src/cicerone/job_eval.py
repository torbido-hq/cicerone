"""Previous-run scoring, input load, and track persistence for a job run."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypeVar

import pandas as pd

from cicerone.blending import COLD_START_USER_ID
from cicerone.config import IOSettings, Settings
from cicerone.config.constants import ALLOCATION_THOMPSON, TRACK_KIND_IMPRESSION
from cicerone.errors import OPTIONAL_EVAL_ERRORS, OPTIONAL_IO_ERRORS, try_load
from cicerone.evaluation import (
    conversion_event_types,
    conversion_events_for_settings,
    evaluate_served,
    evaluate_tracking,
    generated_ats_from_track,
    recs_from_impressions,
    replay_ks,
)
from cicerone.evaluation.context import concat_history, stamp_recommendations
from cicerone.events.store import load_recommendations_frame
from cicerone.experiment.assignment import assign_user
from cicerone.experiment.store import ExperimentStore
from cicerone.feature_config import load_feature_config
from cicerone.io.base import InputSource
from cicerone.io.factory import build_manifest_reader
from cicerone.io.recommendation_schema import USER_COLUMN, VARIANT_COLUMN, pick_fallback_variant
from cicerone.locks import LockBackend, WriteFence
from cicerone.track.normalize import recommendation_rows
from cicerone.track.store import TrackStore, open_track_store
from cicerone.track.store_common import DASHBOARD_TRACK_FLOOR_HOURS, lookback_since
from cicerone.values import utc_stamp

logger = logging.getLogger(__name__)


T = TypeVar("T")
U = TypeVar("U")
D = TypeVar("D")
E = TypeVar("E")


def _item_feature_specs(settings: Settings) -> tuple[tuple[str, str], ...]:
    try:
        config = load_feature_config(settings.feature_config_path)
    except (OSError, ValueError, TypeError, KeyError):
        return ()
    return tuple((column.column, column.type) for column in config.item_features)


def try_load_pair(
    left_label: str,
    left: Callable[[], T],
    left_default: D,
    right_label: str,
    right: Callable[[], U],
    right_default: E,
    *,
    parallel: bool,
) -> tuple[T | D, U | E]:
    if not parallel:
        return (
            try_load(left_label, left, left_default, log=logger),
            try_load(right_label, right, right_default, log=logger),
        )
    with ThreadPoolExecutor(max_workers=2) as pool:
        left_f = pool.submit(try_load, left_label, left, left_default, log=logger)
        right_f = pool.submit(try_load, right_label, right, right_default, log=logger)
        return left_f.result(), right_f.result()


def replay_assignments(
    settings: Settings,
    recs: pd.DataFrame,
    track_rows: Sequence[Mapping[str, Any]],
) -> dict[str, str] | None:
    if recs.empty or VARIANT_COLUMN not in recs.columns:
        return None
    names = {str(value) for value in recs[VARIANT_COLUMN].dropna().astype(str) if str(value)}
    if len(names) <= 1:
        return None
    assigned: dict[str, str] = {}
    timed: list[tuple[tuple[int, str], str, str]] = []
    for row in track_rows:
        if str(row.get("kind") or "") != TRACK_KIND_IMPRESSION:
            continue
        user_id = str(row.get("user_id") or "")
        variant = str(row.get("variant") or "")
        if not user_id or variant not in names:
            continue
        stamp = utc_stamp(row.get("occurred_at"))
        if stamp is None:
            continue
        timed.append(((int(stamp.value), str(row.get("event_id") or "")), user_id, variant))
    for _key, user_id, variant in sorted(timed, key=lambda item: item[0]):
        assigned.setdefault(user_id, variant)
    if settings.experiment.enabled:
        overlay = ExperimentStore(settings.output).assignment_overlay(settings.experiment.id)
        snapshot = tuple(sorted(names))
        for raw_user in recs[USER_COLUMN].astype(str).unique():
            user_id = str(raw_user)
            if user_id in assigned or user_id == COLD_START_USER_ID:
                continue
            _experiment_id, assigned_variant = assign_user(settings, user_id, overlay, lambda: snapshot)
            if assigned_variant:
                assigned[user_id] = assigned_variant
    else:
        pick = pick_fallback_variant(list(names))
        if pick:
            for user_id in recs[USER_COLUMN].astype(str).unique():
                assigned.setdefault(str(user_id), pick)
    return assigned or None


def retrain_fence(lock: LockBackend | None, fence_check: Callable[[], bool] | None) -> WriteFence:
    return WriteFence(lock, fence_check, "retrain lock lost before write", "retrain")


def persist_track_outputs(
    store: TrackStore,
    *,
    kind: str,
    eval_report: Mapping[str, Any],
    recommendations: pd.DataFrame | None,
    generated_at: str,
) -> None:
    tasks: list[tuple[str, Callable[[], Any]]] = [
        ("write track eval", lambda: store.write_eval(eval_report)),
    ]
    if recommendations is not None:
        tasks.append(
            (
                "append recommendation history",
                lambda: store.append_history(recommendations, generated_at=generated_at),
            )
        )
    fence = getattr(store, "fence", None)

    def _run_serial() -> None:
        for label, fn in tasks:
            try_load(label, fn, None, log=logger)

    if fence is not None and fence.lock is not None:
        with fence.hold():
            _run_serial()
        return
    if kind == "db":
        _run_serial()
        return
    with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
        futures = [pool.submit(try_load, label, fn, None, log=logger) for label, fn in tasks]
        for future in futures:
            future.result()


def job_track_since(settings: Settings) -> str | None:
    need_track = settings.track.enabled or (
        settings.experiment.enabled and settings.experiment.allocation == ALLOCATION_THOMPSON
    )
    if not need_track:
        return None
    window_hours = float(settings.track.attribution_window_hours)
    floor = pd.Timestamp(lookback_since(window_hours=window_hours, floor_hours=DASHBOARD_TRACK_FLOOR_HOURS))
    thompson = settings.experiment.enabled and settings.experiment.allocation == ALLOCATION_THOMPSON
    if not thompson:
        return floor.isoformat()
    try:
        state = ExperimentStore(settings.output).read_state()
    except OPTIONAL_IO_ERRORS:
        return None
    if not isinstance(state, dict):
        return None
    started = str(state.get("window_started_at") or "").strip()
    stamp = pd.to_datetime(started, utc=True, errors="coerce") if started else pd.NaT
    if pd.isna(stamp):
        return None
    earliest = min(floor, stamp - pd.Timedelta(hours=window_hours))
    return earliest.isoformat()


def score_previous_run(
    settings: Settings,
    events: pd.DataFrame,
    last_manifest: dict[str, Any] | None,
    items: pd.DataFrame | None = None,
    *,
    preloaded_track: list[dict[str, Any]] | None = None,
    preloaded_recs: pd.DataFrame | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if not settings.track.enabled and not settings.eval.enabled:
        return None, None
    previous_generated_at = None
    if last_manifest:
        previous_generated_at = last_manifest.get("generated_at")
        previous_generated_at = str(previous_generated_at) if previous_generated_at else None
    store = open_track_store(settings)

    def _load_recs() -> pd.DataFrame | None:
        recs = load_recommendations_frame(settings.output)
        if recs is not None and recs.empty:
            return None
        return recs

    def _load_track() -> list[dict[str, Any]]:
        if not settings.track.enabled:
            return []
        return store.read_rows(since=job_track_since(settings))

    previous_recs: pd.DataFrame | None
    loaded_track: list[dict[str, Any]] | None
    if preloaded_recs is None and preloaded_track is None:
        previous_recs, loaded_track = try_load_pair(
            "load previous recommendations for eval",
            _load_recs,
            None,
            "read track rows",
            _load_track,
            None,
            parallel=settings.output.kind != "db",
        )
    else:
        if preloaded_recs is None:
            previous_recs = try_load("load previous recommendations for eval", _load_recs, None, log=logger)
        else:
            previous_recs = None if preloaded_recs.empty else preloaded_recs
        if not settings.track.enabled:
            loaded_track = []
        elif preloaded_track is None:
            loaded_track = try_load("read track rows", _load_track, None, log=logger)
        else:
            loaded_track = list(preloaded_track)
    # A failed read is not an empty log: scoring it would replace the last report with zeros.
    track_read_failed = loaded_track is None
    track_rows = loaded_track or []
    # Replay scores GET /recommendations lists; other surfaces only reach the track report.
    list_rows = recommendation_rows(track_rows)
    wanted = generated_ats_from_track(list_rows, previous_generated_at)
    history = None
    if wanted:

        def _load_history() -> pd.DataFrame | None:
            loaded = store.read_history(generated_ats=wanted)
            if loaded is not None and loaded.empty:
                return None
            return loaded

        history = try_load("read recommendation history", _load_history, None, log=logger)
    recs_for_track = concat_history(history, stamp_recommendations(previous_recs, previous_generated_at))
    assigned: dict[str, str] | None = None
    replay_failed = False
    if (
        settings.eval.enabled
        and previous_recs is not None
        and previous_generated_at
        and not track_read_failed
    ):
        # Wrapped in a tuple so a failed replay (None) differs from "no assignments".
        replayed = try_load(
            "compute served eval",
            lambda: (replay_assignments(settings, previous_recs, list_rows),),
            None,
            log=logger,
            errors=OPTIONAL_EVAL_ERRORS,
        )
        if replayed is None:
            replay_failed = True
        else:
            assigned = replayed[0]

    def _compute_track() -> dict[str, Any] | None:
        if not settings.track.enabled or track_read_failed:
            return None

        def _track() -> dict[str, Any]:
            conversions = conversion_events_for_settings(events, settings)
            return evaluate_tracking(
                track_rows=track_rows,
                conversions=conversions,
                recommendations=recs_for_track,
                window_hours=settings.track.attribution_window_hours,
            ).as_dict()

        return try_load("compute track eval", _track, None, log=logger, errors=OPTIONAL_EVAL_ERRORS)

    def _compute_served() -> dict[str, Any] | None:
        if replay_failed or not settings.eval.enabled or previous_recs is None or not previous_generated_at:
            return None
        if track_read_failed:
            # Assignments and impressions come from the track log; keep the previous report.
            return None

        def _served() -> dict[str, Any] | None:
            types = settings.eval.event_types or conversion_event_types(
                settings.track.conversion_event_types,
                primary_metric=settings.experiment.primary_metric,
            )
            impression_recs = recs_from_impressions(
                list_rows,
                generated_at=previous_generated_at,
                recommendations=previous_recs,
            )
            report = evaluate_served(
                previous_recs,
                events,
                generated_at=previous_generated_at,
                ks=replay_ks(settings.eval.ks, top_k=settings.top_k),
                event_types=types,
                history=None if not impression_recs.empty else history,
                catalog=items,
                assigned=assigned,
                item_features=_item_feature_specs(settings),
                impressions=impression_recs if not impression_recs.empty else None,
            )
            return report.as_dict() if report is not None else None

        return try_load("compute served eval", _served, None, log=logger, errors=OPTIONAL_EVAL_ERRORS)

    run_both = bool(
        settings.track.enabled
        and settings.eval.enabled
        and previous_recs is not None
        and previous_generated_at
    )
    if run_both:
        with ThreadPoolExecutor(max_workers=2) as pool:
            track_f = pool.submit(_compute_track)
            served_f = pool.submit(_compute_served)
            return track_f.result(), served_f.result()
    return _compute_track(), _compute_served()


def read_input(
    source: InputSource, output: IOSettings
) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None, dict[str, Any] | None]:
    with ThreadPoolExecutor(max_workers=4) as executor:
        events_future = executor.submit(source.read_events)
        users_future = executor.submit(source.read_users)
        items_future = executor.submit(source.read_items)
        manifest_future = executor.submit(
            try_load,
            "read last manifest",
            lambda: build_manifest_reader(output).read_latest(),
            None,
            log=logger,
        )
        return (
            events_future.result(),
            users_future.result(),
            items_future.result(),
            manifest_future.result(),
        )
