from __future__ import annotations

import re

import pandas as pd
import pytest
from pyarrow.lib import ArrowNotImplementedError, ArrowTypeError
from sqlalchemy.dialects import postgresql
from support.dates import RECENT_DAY
from support.fakes import patch_module_ref, raising
from support.settings import local_output, make_settings

from cicerone.blending import COLD_START_USER_ID
from cicerone.config import IOSettings
from cicerone.evaluation.context import (
    EVENT_METRIC_COLUMNS,
    _filter_events_since,
    concat_history,
    generated_ats_from_track,
    load_metric_events,
    prefer_history,
    stamp_recommendations,
)
from cicerone.evaluation.served import (
    evaluate_served,
    filter_events_to_recommended,
    recs_from_impressions,
    replay_ks,
)
from cicerone.evaluation.tracking import (
    conversion_event_types,
    conversion_events,
    evaluate_tracking,
    filter_events_by_types,
    user_track_outcomes,
)


class _FakeEngine:
    dialect = postgresql.dialect()

    def dispose(self) -> None:
        return None


class Boom(Exception):
    pass


def _patch_metric_sql(monkeypatch: pytest.MonkeyPatch, read_sql) -> None:
    monkeypatch.setattr("cicerone.evaluation.context.engine_for", lambda *_args, **_kwargs: _FakeEngine())
    patch_module_ref(monkeypatch, "cicerone.evaluation.context.pd", read_sql=read_sql)


def _track(*rows: dict) -> list[dict]:
    return list(rows)


def test_evaluate_tracking_ctr_and_conversion_window() -> None:
    impressions_clicks = _track(
        {
            "kind": "impression",
            "user_id": "alice",
            "item_id": "ipa",
            "rank": 1,
            "occurred_at": "2026-08-28T12:00:00Z",
            "event_id": "imp-1",
            "source": "personalized",
            "variant": "control",
        },
        {
            "kind": "impression",
            "user_id": "alice",
            "item_id": "stout",
            "rank": 2,
            "occurred_at": "2026-08-28T12:00:00Z",
            "event_id": "imp-2",
            "source": "popular_fallback",
            "variant": "control",
        },
        {
            "kind": "click",
            "user_id": "alice",
            "item_id": "ipa",
            "occurred_at": "2026-08-28T12:05:00Z",
            "event_id": "clk-1",
        },
        {
            "kind": "click",
            "user_id": "bob",
            "item_id": "orphan",
            "occurred_at": "2026-08-28T12:05:00Z",
            "event_id": "clk-orphan",
        },
    )
    conversions = pd.DataFrame(
        [
            {
                "user_id": "alice",
                "item_id": "ipa",
                "event_type": "purchase",
                "occurred_at": "2026-08-28T13:00:00Z",
            },
            {
                "user_id": "alice",
                "item_id": "stout",
                "event_type": "purchase",
                "occurred_at": "2026-08-30T12:00:00Z",
            },
        ]
    )
    recs = pd.DataFrame(
        [
            {"user_id": "alice", "item_id": "ipa", "source": "personalized", "rank": 1},
            {"user_id": "alice", "item_id": "stout", "source": "popular_fallback", "rank": 2},
        ]
    )
    report = evaluate_tracking(
        track_rows=impressions_clicks,
        conversions=conversions,
        recommendations=recs,
        window_hours=24.0,
    )
    assert report.overall.n_impressions == 2
    assert report.overall.n_clicks == 1
    assert report.overall.ctr == pytest.approx(0.5)
    assert report.overall.n_conversions_click == 1
    assert report.overall.n_conversions_view == 1
    assert "1" in report.by_rank
    assert report.by_rank["1"].ctr == pytest.approx(1.0)
    assert report.by_source["personalized"].n_impressions == 1
    late = evaluate_tracking(
        track_rows=impressions_clicks,
        conversions=conversions,
        window_hours=0.5,
    )
    assert late.overall.n_conversions_view == 0
    assert late.overall.n_conversions_click == 0


def test_evaluate_tracking_slices_by_impression_event_id() -> None:
    rows = _track(
        {
            "kind": "impression",
            "user_id": "alice",
            "item_id": "ipa",
            "rank": 1,
            "occurred_at": "2026-08-28T12:00:00Z",
            "event_id": "imp-rank-1",
            "source": "personalized",
            "variant": "control",
        },
        {
            "kind": "impression",
            "user_id": "alice",
            "item_id": "ipa",
            "rank": 5,
            "occurred_at": "2026-08-28T12:10:00Z",
            "event_id": "imp-rank-5",
            "source": "popular_fallback",
            "variant": "treatment",
        },
        {
            "kind": "click",
            "user_id": "alice",
            "item_id": "ipa",
            "occurred_at": "2026-08-28T12:11:00Z",
            "event_id": "clk-1",
        },
    )
    conversions = pd.DataFrame(
        [
            {
                "user_id": "alice",
                "item_id": "ipa",
                "event_type": "purchase",
                "occurred_at": "2026-08-28T12:12:00Z",
            }
        ]
    )
    report = evaluate_tracking(track_rows=rows, conversions=conversions, window_hours=24.0)
    assert report.overall.n_impressions == 2
    assert report.overall.n_clicks == 1
    assert report.by_rank["1"].n_clicks == 0
    assert report.by_rank["5"].n_clicks == 1
    assert report.by_source["personalized"].n_clicks == 0
    assert report.by_source["popular_fallback"].n_clicks == 1
    assert report.by_variant["control"].n_clicks == 0
    assert report.by_variant["treatment"].n_clicks == 1
    assert report.by_rank["5"].n_conversions_click == 1
    assert report.by_rank["1"].n_conversions_click == 0
    assert report.overall.n_conversions_click == 1
    assert report.overall.cvr_click == pytest.approx(0.5)


def test_evaluate_tracking_empty_and_helpers() -> None:
    empty = evaluate_tracking(track_rows=[], conversions=pd.DataFrame())
    assert empty.overall.n_impressions == 0
    assert conversion_event_types((), primary_metric="weighted") == ("purchase",)
    assert conversion_event_types((), primary_metric="ctr") == ("purchase",)
    assert conversion_event_types((), primary_metric="view") == ("view",)
    assert conversion_event_types(("purchase", "save"), primary_metric="ctr") == ("purchase", "save")
    events = pd.DataFrame(
        [
            {"user_id": "a", "item_id": "i1", "event_type": "purchase"},
            {"user_id": "b", "item_id": "i2", "event_type": "view"},
        ]
    )
    purchases = conversion_events(events, (), primary_metric="ctr")
    assert list(purchases["event_type"]) == ["purchase"]
    assert filter_events_by_types(events, None).equals(events)
    assert generated_ats_from_track(
        [{"generated_at": "2026-09-01T00:00:00Z"}, {"generated_at": ""}],
        "2026-09-02T00:00:00Z",
        None,
    ) == {"2026-09-01T00:00:00Z", "2026-09-02T00:00:00Z"}
    current = pd.DataFrame([{"user_id": "a", "item_id": "i1"}])
    stamped = stamp_recommendations(current, "2026-09-01T00:00:00Z")
    assert stamped is not None
    assert list(stamped["generated_at"]) == ["2026-09-01T00:00:00Z"]
    history = pd.DataFrame([{"user_id": "b", "item_id": "i2"}])
    combined = concat_history(history, stamped)
    assert combined is not None
    assert len(combined) == 2
    assert prefer_history(history, current).equals(history)
    assert prefer_history(pd.DataFrame(), current).equals(current)
    assert replay_ks((), top_k=10) == (5, 10)
    assert replay_ks((3, 3, 20), top_k=10) == (3,)
    assert replay_ks((0, 99), top_k=10) == (10,)


def test_user_track_outcomes_ctr_and_conversion() -> None:
    rows = _track(
        {
            "kind": "impression",
            "user_id": "alice",
            "item_id": "ipa",
            "occurred_at": "2026-08-28T12:00:00Z",
            "event_id": "imp-1",
        },
        {
            "kind": "click",
            "user_id": "alice",
            "item_id": "ipa",
            "occurred_at": "2026-08-28T12:01:00Z",
            "event_id": "clk-1",
        },
    )
    conversions = pd.DataFrame(
        [
            {
                "user_id": "alice",
                "item_id": "ipa",
                "event_type": "purchase",
                "occurred_at": "2026-08-28T12:10:00Z",
            }
        ]
    )
    ctr = user_track_outcomes(
        track_rows=rows,
        conversions=conversions,
        primary_metric="ctr",
        attribution="click",
        window_hours=24,
    )
    assert ctr["alice"] == pytest.approx(1.0)
    conv = user_track_outcomes(
        track_rows=rows,
        conversions=conversions,
        primary_metric="conversion",
        attribution="impression",
        window_hours=24,
    )
    assert conv["alice"] == pytest.approx(1.0)


def test_user_track_outcomes_conversion_is_rate_not_count() -> None:
    rows = _track(
        {
            "kind": "impression",
            "user_id": "alice",
            "item_id": "ipa",
            "occurred_at": "2026-08-28T12:00:00Z",
            "event_id": "imp-1",
        },
        {
            "kind": "impression",
            "user_id": "alice",
            "item_id": "stout",
            "occurred_at": "2026-08-28T12:00:01Z",
            "event_id": "imp-2",
        },
    )
    conversions = pd.DataFrame(
        [
            {
                "user_id": "alice",
                "item_id": "ipa",
                "event_type": "purchase",
                "occurred_at": "2026-08-28T12:10:00Z",
            }
        ]
    )
    conv = user_track_outcomes(
        track_rows=rows,
        conversions=conversions,
        primary_metric="conversion",
        attribution="impression",
        window_hours=24,
    )
    assert conv["alice"] == pytest.approx(0.5)


def test_evaluate_tracking_caps_conversions_at_impressions() -> None:
    rows = _track(
        {
            "kind": "impression",
            "user_id": "alice",
            "item_id": "ipa",
            "rank": 1,
            "occurred_at": "2026-08-28T12:00:00Z",
            "event_id": "imp-1",
        }
    )
    conversions = pd.DataFrame(
        [
            {
                "user_id": "alice",
                "item_id": "ipa",
                "event_type": "purchase",
                "occurred_at": "2026-08-28T12:10:00Z",
            },
            {
                "user_id": "alice",
                "item_id": "ipa",
                "event_type": "purchase",
                "occurred_at": "2026-08-28T12:20:00Z",
            },
        ]
    )
    report = evaluate_tracking(track_rows=rows, conversions=conversions, window_hours=24)
    assert report.overall.n_impressions == 1
    assert report.overall.n_conversions_view == 1
    assert report.overall.cvr_view == pytest.approx(1.0)


def test_filter_events_to_recommended_excludes_cold_start() -> None:
    recs = pd.DataFrame(
        [
            {"user_id": "alice", "item_id": "ipa", "variant": "control"},
            {"user_id": COLD_START_USER_ID, "item_id": "stout", "variant": "control"},
            {"user_id": "bob", "item_id": "lager", "variant": "treatment"},
        ]
    )
    events = pd.DataFrame(
        [
            {"user_id": "alice", "item_id": "ipa", "event_type": "purchase"},
            {"user_id": "alice", "item_id": "other", "event_type": "purchase"},
            {"user_id": COLD_START_USER_ID, "item_id": "stout", "event_type": "purchase"},
            {"user_id": "bob", "item_id": "lager", "event_type": "purchase"},
        ]
    )
    filtered = filter_events_to_recommended(events, recs, assigned={"alice": "control", "bob": "control"})
    assert list(filtered["item_id"]) == ["ipa"]


def test_evaluate_served_hit_rate_and_history() -> None:
    recs = pd.DataFrame(
        [
            {"user_id": "alice", "item_id": "ipa", "rank": 1, "source": "personalized"},
            {"user_id": "alice", "item_id": "stout", "rank": 2, "source": "personalized"},
            {"user_id": COLD_START_USER_ID, "item_id": "lager", "rank": 1, "source": "popular_fallback"},
        ]
    )
    events = pd.DataFrame(
        [
            {
                "user_id": "alice",
                "item_id": "ipa",
                "event_type": "purchase",
                "occurred_at": "2026-08-28T12:00:00Z",
            },
            {
                "user_id": "alice",
                "item_id": "old",
                "event_type": "purchase",
                "occurred_at": "2026-08-27T12:00:00Z",
            },
        ]
    )
    report = evaluate_served(
        recs,
        events,
        generated_at="2026-08-28T03:00:00+00:00",
        ks=(1, 2),
        event_types=("purchase",),
    )
    assert report is not None
    assert report.n_users == 1
    assert report.metrics["HitRate@1"] == pytest.approx(1.0)
    assert "MAP@1" in report.metrics
    old_recs = pd.DataFrame(
        [
            {
                "user_id": "alice",
                "item_id": "miss",
                "rank": 1,
                "source": "personalized",
                "generated_at": "2026-08-20T00:00:00Z",
            }
        ]
    )
    new_recs = recs.copy()
    new_recs["generated_at"] = "2026-08-28T03:00:00+00:00"
    history = pd.concat([old_recs, new_recs], ignore_index=True)
    later_events = pd.DataFrame(
        [
            {
                "user_id": "alice",
                "item_id": "ipa",
                "event_type": "purchase",
                "occurred_at": "2026-08-28T12:00:00Z",
            }
        ]
    )
    replayed = evaluate_served(
        old_recs,
        later_events,
        generated_at="2026-08-20T00:00:00Z",
        ks=(1,),
        event_types=("purchase",),
        history=history,
    )
    assert replayed is not None
    assert replayed.metrics["HitRate@1"] == pytest.approx(1.0)


def test_evaluate_served_drops_seen_pairs_from_truth() -> None:
    recs = pd.DataFrame(
        [{"user_id": "alice", "item_id": "ipa", "rank": 1, "score": 1.0, "source": "popular_fallback"}]
    )
    events = pd.DataFrame(
        [
            {
                "user_id": "alice",
                "item_id": "ipa",
                "event_type": "purchase",
                "occurred_at": "2026-08-27T12:00:00Z",
            },
            {
                "user_id": "alice",
                "item_id": "ipa",
                "event_type": "purchase",
                "occurred_at": "2026-08-28T12:00:00Z",
            },
        ]
    )
    report = evaluate_served(
        recs,
        events,
        generated_at="2026-08-28T03:00:00+00:00",
        ks=(1,),
        event_types=("purchase",),
    )
    assert report is not None
    assert report.metrics["HitRate@1"] == pytest.approx(0.0)


def test_evaluate_served_uses_impression_lists() -> None:
    job = pd.DataFrame(
        [
            {"user_id": "alice", "item_id": "stout", "rank": 1, "score": 1.0, "source": "personalized"},
            {"user_id": "bob", "item_id": "lager", "rank": 1, "score": 0.5, "source": "popular_fallback"},
        ]
    )
    impressions = recs_from_impressions(
        [
            {
                "kind": "impression",
                "user_id": "alice",
                "item_id": "ipa",
                "rank": 1,
                "generated_at": "2026-08-28T03:00:00+00:00",
            },
            {
                "kind": "impression",
                "user_id": "bob",
                "item_id": "lager",
                "rank": 1,
                "generated_at": "2026-08-20T00:00:00Z",
            },
        ],
        generated_at="2026-08-28T03:00:00+00:00",
        recommendations=job,
    )
    assert list(impressions["item_id"]) == ["ipa"]
    events = pd.DataFrame(
        [
            {
                "user_id": "alice",
                "item_id": "ipa",
                "event_type": "purchase",
                "occurred_at": "2026-08-28T12:00:00Z",
            },
            {
                "user_id": "bob",
                "item_id": "lager",
                "event_type": "purchase",
                "occurred_at": "2026-08-28T12:00:00Z",
            },
        ]
    )
    report = evaluate_served(
        job,
        events,
        generated_at="2026-08-28T03:00:00+00:00",
        ks=(1,),
        event_types=("purchase",),
        impressions=impressions,
    )
    assert report is not None
    assert report.n_users == 1
    assert report.metrics["HitRate@1"] == pytest.approx(1.0)


def test_recs_from_impressions_drops_undated_when_job_stamped() -> None:
    frame = recs_from_impressions(
        [
            {"kind": "impression", "user_id": "alice", "item_id": "ipa", "rank": 1},
            {
                "kind": "impression",
                "user_id": "bob",
                "item_id": "lager",
                "rank": 1,
                "generated_at": "2026-08-28T03:00:00+00:00",
            },
        ],
        generated_at="2026-08-28T03:00:00+00:00",
    )
    assert list(frame["user_id"]) == ["bob"]


def test_recs_from_impressions_keeps_each_variant_source() -> None:
    job = pd.DataFrame(
        [
            {
                "user_id": "alice",
                "item_id": "ipa",
                "rank": 1,
                "score": 1.0,
                "source": "control_model",
                "variant": "control",
            },
            {
                "user_id": "alice",
                "item_id": "ipa",
                "rank": 1,
                "score": 0.4,
                "source": "treatment_model",
                "variant": "treatment",
            },
        ]
    )
    frame = recs_from_impressions(
        [
            {"kind": "impression", "user_id": "alice", "item_id": "ipa", "rank": 1, "variant": "control"},
            {"kind": "impression", "user_id": "alice", "item_id": "ipa", "rank": 1, "variant": "treatment"},
            {"kind": "impression", "user_id": "alice", "item_id": "ipa", "rank": 2},
        ],
        recommendations=job,
    )
    stamped = frame.dropna(subset=["variant"]).set_index("variant")
    assert stamped.loc["control", "source"] == "control_model"
    assert stamped.loc["treatment", "source"] == "treatment_model"
    blank = frame[frame["variant"].isna()]
    assert list(blank["source"]) == ["control_model"]
    assert len(frame) == 3


def test_recs_from_impressions_blank_variant_uses_latest_snapshot() -> None:
    job = pd.DataFrame(
        [
            {
                "user_id": "alice",
                "item_id": "ipa",
                "rank": 1,
                "score": 1.0,
                "source": "old_model",
                "variant": "control",
                "generated_at": "2026-08-20T00:00:00Z",
            },
            {
                "user_id": "alice",
                "item_id": "ipa",
                "rank": 1,
                "score": 0.4,
                "source": "new_model",
                "variant": "treatment",
                "generated_at": "2026-08-28T00:00:00Z",
            },
        ]
    )
    frame = recs_from_impressions(
        [
            {"kind": "impression", "user_id": "alice", "item_id": "ipa", "rank": 1, "variant": "control"},
            {"kind": "impression", "user_id": "alice", "item_id": "ipa", "rank": 2},
        ],
        recommendations=job,
    )
    blank = frame[frame["variant"].isna()]
    assert list(blank["source"]) == ["new_model"]
    stamped = frame.dropna(subset=["variant"])
    assert list(stamped["source"]) == ["old_model"]


def test_recs_from_impressions_matches_equivalent_utc_stamps() -> None:
    frame = recs_from_impressions(
        [
            {
                "kind": "impression",
                "user_id": "alice",
                "item_id": "ipa",
                "rank": 1,
                "generated_at": "2026-08-28T03:00:00Z",
            }
        ],
        generated_at="2026-08-28T03:00:00+00:00",
    )
    assert list(frame["item_id"]) == ["ipa"]


def test_evaluate_served_empty_events_uses_impression_n_users() -> None:
    job = pd.DataFrame(
        [
            {"user_id": "alice", "item_id": "ipa", "rank": 1, "score": 1.0, "source": "personalized"},
            {"user_id": "bob", "item_id": "lager", "rank": 1, "score": 0.5, "source": "popular_fallback"},
        ]
    )
    impressions = pd.DataFrame([{"user_id": "alice", "item_id": "ipa", "rank": 1, "score": 1.0}])
    report = evaluate_served(
        job,
        pd.DataFrame(),
        generated_at="2026-08-28T03:00:00+00:00",
        ks=(1,),
        event_types=("purchase",),
        impressions=impressions,
    )
    assert report is not None
    assert report.n_users == 1
    assert report.n_users_with_events == 0


def test_evaluate_served_catalog_coverage_uses_item_catalog() -> None:
    recs = pd.DataFrame([{"user_id": "alice", "item_id": "ipa", "rank": 1, "source": "personalized"}])
    events = pd.DataFrame(
        [
            {
                "user_id": "alice",
                "item_id": "ipa",
                "event_type": "purchase",
                "occurred_at": "2026-08-28T12:00:00Z",
            }
        ]
    )
    items = pd.DataFrame([{"item_id": "ipa"}, {"item_id": "stout"}, {"item_id": "lager"}])
    report = evaluate_served(
        recs,
        events,
        generated_at=None,
        ks=(1,),
        event_types=("purchase",),
        catalog=items,
    )
    assert report is not None
    assert report.metrics["CatalogCoverage@1"] == pytest.approx(1.0 / 3.0)


def test_evaluate_served_history_without_generated_at() -> None:
    recs = pd.DataFrame([{"user_id": "alice", "item_id": "ipa", "rank": 1, "source": "personalized"}])
    history = pd.DataFrame(
        [
            {
                "user_id": "alice",
                "item_id": "stout",
                "rank": 1,
                "source": "personalized",
                "generated_at": "2026-08-20T00:00:00Z",
            }
        ]
    )
    events = pd.DataFrame(
        [
            {
                "user_id": "alice",
                "item_id": "stout",
                "event_type": "purchase",
                "occurred_at": "2026-08-21T00:00:00Z",
            }
        ]
    )
    report = evaluate_served(
        recs,
        events,
        generated_at=None,
        ks=(1,),
        event_types=("purchase",),
        history=history,
    )
    assert report is not None
    assert report.metrics["HitRate@1"] == pytest.approx(1.0)


def test_score_previous_run_fail_open(tmp_path) -> None:
    from cicerone.job_eval import score_previous_run

    settings = make_settings(
        track={"enabled": True},
        eval={"enabled": True},
        output=local_output(tmp_path),
    )
    track, served = score_previous_run(settings, pd.DataFrame(), None)
    assert track is not None
    assert track["overall"]["n_impressions"] == 0
    assert served is None


def test_score_previous_run_skips_served_eval_only_when_replay_fails(tmp_path, monkeypatch) -> None:
    from cicerone.job_eval import score_previous_run

    output = local_output(tmp_path)
    settings = make_settings(eval={"enabled": True}, output=output)
    recs = pd.DataFrame({"user_id": ["u1"], "item_id": ["i1"], "variant": ["a"]})
    assigned_seen: list[object] = []

    def _served(*_args, assigned=None, **_kwargs):
        assigned_seen.append(assigned)
        return None

    monkeypatch.setattr("cicerone.job_eval.evaluate_served", _served)

    monkeypatch.setattr("cicerone.job_eval.replay_assignments", raising(ValueError("replay")))
    score_previous_run(settings, pd.DataFrame(), {"generated_at": "t"}, preloaded_recs=recs)
    assert assigned_seen == []

    monkeypatch.setattr("cicerone.job_eval.replay_assignments", lambda *_args, **_kwargs: None)
    score_previous_run(settings, pd.DataFrame(), {"generated_at": "t"}, preloaded_recs=recs)
    assert assigned_seen == [None]


def test_score_previous_run_swallows_errors(tmp_path, monkeypatch, caplog) -> None:
    from cicerone.job_eval import score_previous_run

    output = local_output(tmp_path)
    settings = make_settings(track={"enabled": True}, eval={"enabled": True}, output=output)
    monkeypatch.setattr(
        "cicerone.job_eval.load_recommendations_frame",
        raising(OSError("recs")),
    )
    monkeypatch.setattr(
        "cicerone.job_eval.evaluate_tracking",
        raising(ValueError("track")),
    )
    with caplog.at_level("ERROR", logger="cicerone.job_eval"):
        track, served = score_previous_run(settings, pd.DataFrame(), {"generated_at": "t"})
    assert track is None
    assert served is None
    assert any(
        "Failed to load previous recommendations for eval (OSError: recs)" in record.getMessage()
        for record in caplog.records
    )


def test_score_previous_run_swallows_track_eval_errors(tmp_path, monkeypatch, caplog) -> None:
    from cicerone.job_eval import score_previous_run

    output = local_output(tmp_path)
    pd.DataFrame(
        [{"user_id": "alice", "item_id": "ipa", "rank": 1, "score": 1.0, "source": "personalized"}]
    ).to_parquet(tmp_path / "recommendations.parquet", index=False)
    settings = make_settings(track={"enabled": True}, eval={"enabled": True}, output=output)
    monkeypatch.setattr(
        "cicerone.job_eval.evaluate_tracking",
        raising(ValueError("track")),
    )
    with caplog.at_level("ERROR", logger="cicerone.job_eval"):
        track, served = score_previous_run(settings, pd.DataFrame(), {"generated_at": "t"})
    assert track is None
    assert any(
        "Failed to compute track eval (ValueError: track)" in record.getMessage() for record in caplog.records
    )


def test_evaluate_served_empty_and_as_dict() -> None:
    from cicerone.evaluation.tracking import TrackEvalReport

    assert evaluate_served(pd.DataFrame(), pd.DataFrame(), generated_at=None, ks=(5,), event_types=()) is None
    only_cold = pd.DataFrame(
        [{"user_id": COLD_START_USER_ID, "item_id": "x", "rank": 1, "source": "popular_fallback"}]
    )
    assert evaluate_served(only_cold, pd.DataFrame(), generated_at=None, ks=(5,), event_types=()) is None
    recs = pd.DataFrame([{"user_id": "alice", "item_id": "ipa", "rank": 1, "source": "personalized"}])
    empty_events = evaluate_served(recs, pd.DataFrame(), generated_at="not-a-date", ks=(1,), event_types=())
    assert empty_events is not None
    assert empty_events.n_users == 1
    dumped = empty_events.as_dict()
    assert dumped["n_users"] == 1
    metrics = TrackEvalReport(overall=evaluate_tracking(track_rows=[], conversions=pd.DataFrame()).overall)
    assert metrics.as_dict()["overall"]["n_impressions"] == 0
    no_rank = evaluate_served(
        pd.DataFrame([{"user_id": "alice", "item_id": "ipa", "source": "personalized"}]),
        pd.DataFrame(
            [
                {
                    "user_id": "bob",
                    "item_id": "other",
                    "event_type": "purchase",
                    "occurred_at": "2026-08-28T12:00:00Z",
                }
            ]
        ),
        generated_at=None,
        ks=(1,),
        event_types=("purchase",),
    )
    assert no_rank is not None
    assert no_rank.metrics["HitRate@1"] == 0.0
    filtered = filter_events_to_recommended(pd.DataFrame(), recs)
    assert filtered.empty
    clicks_only = evaluate_tracking(
        track_rows=[{"kind": "click", "user_id": "a"}],
        conversions=pd.DataFrame(),
    )
    assert clicks_only.overall.n_impressions == 0


def test_score_previous_run_served_eval(tmp_path) -> None:
    from cicerone.job_eval import score_previous_run
    from cicerone.track.normalize import normalize_track
    from cicerone.track.store import TrackStore

    output = local_output(tmp_path)
    recs = pd.DataFrame(
        [
            {"user_id": "alice", "item_id": "ipa", "rank": 1, "score": 1.0, "source": "personalized"},
        ]
    )
    recs.to_parquet(tmp_path / "recommendations.parquet", index=False)
    store = TrackStore(output)
    store.append_accepted_rows(
        [
            normalize_track(
                {
                    "kind": "impression",
                    "user_id": "alice",
                    "item_id": "ipa",
                    "rank": 1,
                    "occurred_at": f"{RECENT_DAY}T04:00:00Z",
                    "event_id": "imp-a",
                }
            ).as_row()
        ]
    )
    store.append_history(recs, generated_at=f"{RECENT_DAY}T03:00:00+00:00")
    settings = make_settings(track={"enabled": True}, eval={"enabled": True}, output=output)
    events = pd.DataFrame(
        [
            {
                "user_id": "alice",
                "item_id": "ipa",
                "event_type": "purchase",
                "occurred_at": f"{RECENT_DAY}T12:00:00Z",
            }
        ]
    )
    track, served = score_previous_run(settings, events, {"generated_at": f"{RECENT_DAY}T03:00:00+00:00"})
    assert track is not None
    assert track["overall"]["n_impressions"] == 1
    assert served is not None
    assert served["n_users"] == 1
    assert "HitRate@5" in served["metrics"] or "HitRate@10" in served["metrics"] or served["metrics"]


def test_score_previous_run_assignment_overlay_on_caller_thread(tmp_path, monkeypatch) -> None:
    import threading

    from cicerone.config.settings import ExperimentSettings, VariantSettings
    from cicerone.job_eval import score_previous_run
    from cicerone.track.normalize import normalize_track
    from cicerone.track.store import TrackStore

    output = local_output(tmp_path)
    recs = pd.DataFrame(
        [
            {
                "user_id": "alice",
                "item_id": "ipa",
                "rank": 1,
                "score": 1.0,
                "source": "personalized",
                "variant": "control",
            },
            {
                "user_id": "bob",
                "item_id": "stout",
                "rank": 1,
                "score": 1.0,
                "source": "personalized",
                "variant": "treatment",
            },
        ]
    )
    recs.to_parquet(tmp_path / "recommendations.parquet", index=False)
    store = TrackStore(output)
    store.append_accepted_rows(
        [
            normalize_track(
                {
                    "kind": "impression",
                    "user_id": "alice",
                    "item_id": "ipa",
                    "rank": 1,
                    "variant": "control",
                    "occurred_at": f"{RECENT_DAY}T04:00:00Z",
                    "event_id": "imp-a",
                }
            ).as_row()
        ]
    )
    caller = threading.get_ident()
    seen: list[int] = []

    def _overlay(self, experiment_id: str):
        del self, experiment_id
        seen.append(threading.get_ident())
        return None, None

    monkeypatch.setattr("cicerone.job.ExperimentStore.assignment_overlay", _overlay)
    settings = make_settings(
        track={"enabled": True},
        eval={"enabled": True},
        experiment=ExperimentSettings(
            enabled=True,
            id="ranking-cvr",
            variants=(
                VariantSettings(name="control", traffic=0.5),
                VariantSettings(name="treatment", traffic=0.5),
            ),
        ),
        output=output,
    )
    events = pd.DataFrame(
        [
            {
                "user_id": "alice",
                "item_id": "ipa",
                "event_type": "purchase",
                "occurred_at": f"{RECENT_DAY}T12:00:00Z",
            }
        ]
    )
    track, served = score_previous_run(settings, events, {"generated_at": f"{RECENT_DAY}T03:00:00+00:00"})
    assert seen == [caller]
    assert track is not None
    assert served is not None


def test_score_previous_run_reraises_unexpected_overlay_error(tmp_path, monkeypatch) -> None:
    from cicerone.config.settings import ExperimentSettings, VariantSettings
    from cicerone.job_eval import score_previous_run
    from cicerone.track.normalize import normalize_track
    from cicerone.track.store import TrackStore

    output = local_output(tmp_path)
    recs = pd.DataFrame(
        [
            {
                "user_id": "alice",
                "item_id": "ipa",
                "rank": 1,
                "score": 1.0,
                "source": "personalized",
                "variant": "control",
            },
            {
                "user_id": "bob",
                "item_id": "stout",
                "rank": 1,
                "score": 1.0,
                "source": "personalized",
                "variant": "treatment",
            },
        ]
    )
    recs.to_parquet(tmp_path / "recommendations.parquet", index=False)
    store = TrackStore(output)
    store.append_accepted_rows(
        [
            normalize_track(
                {
                    "kind": "impression",
                    "user_id": "alice",
                    "item_id": "ipa",
                    "rank": 1,
                    "variant": "control",
                    "occurred_at": f"{RECENT_DAY}T04:00:00Z",
                    "event_id": "imp-a",
                }
            ).as_row()
        ]
    )

    monkeypatch.setattr(
        "cicerone.experiment.store.ExperimentStore.read_state", raising(RuntimeError("state bug"))
    )
    settings = make_settings(
        track={"enabled": True},
        eval={"enabled": True},
        experiment=ExperimentSettings(
            enabled=True,
            id="ranking-cvr",
            variants=(
                VariantSettings(name="control", traffic=0.5),
                VariantSettings(name="treatment", traffic=0.5),
            ),
        ),
        output=output,
    )
    events = pd.DataFrame(
        [
            {
                "user_id": "alice",
                "item_id": "ipa",
                "event_type": "purchase",
                "occurred_at": f"{RECENT_DAY}T12:00:00Z",
            }
        ]
    )
    with pytest.raises(RuntimeError, match="state bug"):
        score_previous_run(settings, events, {"generated_at": f"{RECENT_DAY}T03:00:00+00:00"})


def test_score_previous_run_empty_history(tmp_path) -> None:
    from cicerone.job_eval import score_previous_run

    output = local_output(tmp_path)
    recs = pd.DataFrame(
        [{"user_id": "alice", "item_id": "ipa", "rank": 1, "score": 1.0, "source": "personalized"}]
    )
    recs.to_parquet(tmp_path / "recommendations.parquet", index=False)
    settings = make_settings(eval={"enabled": True}, output=output)
    events = pd.DataFrame(
        [
            {
                "user_id": "alice",
                "item_id": "ipa",
                "event_type": "purchase",
                "occurred_at": "2026-08-28T12:00:00Z",
            }
        ]
    )
    track, served = score_previous_run(settings, events, {"generated_at": "2026-08-28T03:00:00+00:00"})
    assert track is None
    assert served is not None


def test_score_previous_run_history_and_served_errors(tmp_path, monkeypatch) -> None:
    from cicerone.job_eval import score_previous_run

    output = local_output(tmp_path)
    recs = pd.DataFrame(
        [{"user_id": "alice", "item_id": "ipa", "rank": 1, "score": 1.0, "source": "personalized"}]
    )
    recs.to_parquet(tmp_path / "recommendations.parquet", index=False)
    settings = make_settings(track={"enabled": True}, eval={"enabled": True}, output=output)
    events = pd.DataFrame(
        [
            {
                "user_id": "alice",
                "item_id": "ipa",
                "event_type": "purchase",
                "occurred_at": "2026-08-28T12:00:00Z",
            }
        ]
    )
    monkeypatch.setattr(
        "cicerone.track.store.TrackStore.read_history",
        raising(OSError("history")),
    )
    track, served = score_previous_run(settings, events, {"generated_at": "2026-08-28T03:00:00+00:00"})
    assert track is not None
    assert served is not None
    monkeypatch.setattr(
        "cicerone.job_eval.evaluate_served",
        raising(ValueError("served")),
    )
    track, served = score_previous_run(settings, events, {"generated_at": "2026-08-28T03:00:00+00:00"})
    assert track is not None
    assert served is None


def test_evaluation_remaining_branches(monkeypatch, caplog) -> None:
    from datetime import timedelta

    from cicerone.evaluation.metrics import merge_asof_events
    from cicerone.evaluation.served import recs_from_history
    from cicerone.evaluation.tracking import annotate_impression_source

    empty = merge_asof_events(pd.DataFrame(), pd.DataFrame({"user_id": ["a"]}), window=timedelta(hours=1))
    assert empty.empty
    earlier = pd.DataFrame(
        {
            "user_id": ["alice"],
            "item_id": ["ipa"],
            "occurred_at": [pd.Timestamp("2026-08-28T12:00:00Z")],
        }
    )
    later = pd.DataFrame(
        {
            "user_id": ["alice"],
            "item_id": ["ipa"],
            "occurred_at": [pd.Timestamp("2026-08-28T13:00:00Z")],
        }
    )
    matched = merge_asof_events(later, earlier, window=timedelta(hours=24))
    assert len(matched) == 1
    assert annotate_impression_source(pd.DataFrame(), None).empty
    recs = pd.DataFrame(
        [{"user_id": "alice", "item_id": "ipa", "source": "personalized", "variant": "control"}]
    )
    impressions = pd.DataFrame(
        [
            {
                "kind": "impression",
                "user_id": "alice",
                "item_id": "ipa",
                "rank": 1,
                "occurred_at": "2026-08-28T12:00:00Z",
            }
        ]
    )
    annotated = annotate_impression_source(impressions, recs)
    assert annotated.iloc[0]["source"] == "personalized"
    assert annotated.iloc[0]["variant"] == "control"
    both = impressions.copy()
    both["source"] = None
    filled = annotate_impression_source(both, recs)
    assert filled.iloc[0]["source"] == "personalized"
    snapshots = pd.DataFrame(
        [
            {
                "user_id": "alice",
                "item_id": "ipa",
                "source": "popular_fallback",
                "variant": "control",
                "generated_at": "2026-08-20T00:00:00Z",
            },
            {
                "user_id": "alice",
                "item_id": "ipa",
                "source": "personalized",
                "variant": "treatment",
                "generated_at": "2026-08-28T00:00:00Z",
            },
        ]
    )
    later_imp = pd.DataFrame([{"user_id": "alice", "item_id": "ipa", "generated_at": "2026-08-28T00:00:00Z"}])
    by_snap = annotate_impression_source(later_imp, snapshots)
    assert by_snap.iloc[0]["source"] == "personalized"
    assert by_snap.iloc[0]["variant"] == "treatment"
    missing_time = evaluate_tracking(
        track_rows=[{"kind": "impression", "user_id": "a", "item_id": "i"}],
        conversions=pd.DataFrame(),
    )
    assert missing_time.overall.n_impressions == 0
    clicks_no_id = evaluate_tracking(
        track_rows=[
            {
                "kind": "impression",
                "user_id": "alice",
                "item_id": "ipa",
                "rank": 1,
                "occurred_at": "2026-08-28T12:00:00Z",
            },
            {
                "kind": "click",
                "user_id": "alice",
                "item_id": "ipa",
                "occurred_at": "2026-08-28T12:01:00Z",
            },
        ],
        conversions=pd.DataFrame(),
    )
    assert clicks_no_id.overall.n_clicks == 1
    assert (
        user_track_outcomes(
            track_rows=[],
            conversions=pd.DataFrame(),
            primary_metric="ctr",
            attribution="user",
            window_hours=24,
        )
        == {}
    )
    assert (
        user_track_outcomes(
            track_rows=[
                {"kind": "click", "user_id": "a", "item_id": "i", "occurred_at": "2026-08-28T12:00:00Z"}
            ],
            conversions=pd.DataFrame(),
            primary_metric="ctr",
            attribution="user",
            window_hours=24,
        )
        == {}
    )
    assert (
        user_track_outcomes(
            track_rows=[{"kind": "impression", "user_id": "alice", "item_id": "ipa"}],
            conversions=pd.DataFrame(),
            primary_metric="ctr",
            attribution="impression",
            window_hours=24,
        )
        == {}
    )
    assert (
        user_track_outcomes(
            track_rows=[
                {
                    "kind": "impression",
                    "user_id": "alice",
                    "item_id": "ipa",
                    "occurred_at": "2026-08-28T12:00:00Z",
                }
            ],
            conversions=pd.DataFrame([{"user_id": "alice", "item_id": "ipa", "event_type": "purchase"}]),
            primary_metric="conversion",
            attribution="impression",
            window_hours=24,
        )["alice"]
        == 0.0
    )
    outcomes = user_track_outcomes(
        track_rows=[
            {
                "kind": "impression",
                "user_id": "alice",
                "item_id": "ipa",
                "occurred_at": "2026-08-28T12:00:00Z",
            },
            {
                "kind": "click",
                "user_id": "alice",
                "item_id": "ipa",
                "occurred_at": "2026-08-28T12:01:00Z",
            },
        ],
        conversions=pd.DataFrame(),
        primary_metric="ctr",
        attribution="click",
        window_hours=24,
    )
    assert outcomes["alice"] == pytest.approx(1.0)
    recs_none_source = pd.DataFrame([{"user_id": "alice", "item_id": "ipa", "rank": 1, "source": None}])
    report = evaluate_served(
        recs_none_source,
        pd.DataFrame(
            [
                {
                    "user_id": "alice",
                    "item_id": "ipa",
                    "event_type": "purchase",
                    "occurred_at": "2026-08-28T12:00:00Z",
                }
            ]
        ),
        generated_at=None,
        ks=(1,),
        event_types=("purchase",),
    )
    assert report is not None
    hist = pd.DataFrame(
        [{"user_id": "alice", "item_id": "ipa", "rank": 1, "generated_at": "2026-08-29T00:00:00Z"}]
    )
    events = pd.DataFrame(
        [{"user_id": "alice", "item_id": "ipa", "occurred_at": pd.Timestamp("2026-08-28T00:00:00Z")}]
    )
    assert recs_from_history(hist, events).empty
    monkeypatch.setattr(
        "cicerone.evaluation.served.calc_metrics",
        raising(ValueError("x")),
    )
    with caplog.at_level("ERROR", logger="cicerone.evaluation.served"):
        failed = evaluate_served(
            pd.DataFrame([{"user_id": "alice", "item_id": "ipa", "rank": 1, "source": "personalized"}]),
            pd.DataFrame(
                [
                    {
                        "user_id": "alice",
                        "item_id": "ipa",
                        "event_type": "purchase",
                        "occurred_at": "2026-08-28T12:00:00Z",
                    }
                ]
            ),
            generated_at=None,
            ks=(1,),
            event_types=("purchase",),
        )
    assert failed is not None
    assert failed.metrics["HitRate@1"] == 1.0
    assert failed.by_source["personalized"]["HitRate@1"] == 1.0
    logged = [record.getMessage() for record in caplog.records]
    assert "RecTools calc_metrics failed for k=1 (ValueError: x)" in logged
    assert "RecTools HitRate failed for source=personalized k=1 (ValueError: x)" in logged

    monkeypatch.setattr(
        "cicerone.evaluation.served.calc_metrics",
        raising(Boom("bug")),
    )
    with pytest.raises(Boom, match="bug"):
        evaluate_served(
            pd.DataFrame([{"user_id": "alice", "item_id": "ipa", "rank": 1, "source": "personalized"}]),
            pd.DataFrame(
                [
                    {
                        "user_id": "alice",
                        "item_id": "ipa",
                        "event_type": "purchase",
                        "occurred_at": "2026-08-28T12:00:00Z",
                    }
                ]
            ),
            generated_at=None,
            ks=(1,),
            event_types=("purchase",),
        )
    monkeypatch.setattr(
        pd,
        "merge_asof",
        lambda *args, **kwargs: pd.DataFrame({"user_id": ["alice"], "item_id": ["ipa"]}),
    )
    empty_asof = merge_asof_events(later, earlier, window=timedelta(hours=24))
    assert empty_asof.empty


def test_evaluate_served_source_rectools_unexpected_propagates(monkeypatch) -> None:
    calls = {"n": 0}

    def _calc(*_args, **_kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return {"HitRate@1": 1.0}
        raise RuntimeError("source-metrics")

    monkeypatch.setattr("cicerone.evaluation.served.calc_metrics", _calc)
    with pytest.raises(RuntimeError, match="source-metrics"):
        evaluate_served(
            pd.DataFrame([{"user_id": "alice", "item_id": "ipa", "rank": 1, "source": "personalized"}]),
            pd.DataFrame(
                [
                    {
                        "user_id": "alice",
                        "item_id": "ipa",
                        "event_type": "purchase",
                        "occurred_at": "2026-08-28T12:00:00Z",
                    }
                ]
            ),
            generated_at=None,
            ks=(1,),
            event_types=("purchase",),
        )
    assert calls["n"] == 2


def test_annotate_source_latest_uses_newest_generated_at() -> None:
    from cicerone.evaluation.tracking import annotate_impression_source

    snapshots = pd.DataFrame(
        [
            {
                "user_id": "alice",
                "item_id": "ipa",
                "source": "personalized",
                "variant": "treatment",
                "generated_at": "2026-08-28T00:00:00Z",
            },
            {
                "user_id": "alice",
                "item_id": "ipa",
                "source": "popular_fallback",
                "variant": "control",
                "generated_at": "2026-08-20T00:00:00Z",
            },
        ]
    )
    impressions = pd.DataFrame([{"user_id": "alice", "item_id": "ipa"}])
    annotated = annotate_impression_source(impressions, snapshots)
    assert annotated.iloc[0]["source"] == "personalized"
    assert "variant" not in annotated.columns or pd.isna(annotated.iloc[0].get("variant"))


def test_evaluate_served_uses_assigned_variant_only() -> None:
    recs = pd.DataFrame(
        [
            {
                "user_id": "alice",
                "item_id": "control-item",
                "rank": 1,
                "source": "personalized",
                "variant": "control",
            },
            {
                "user_id": "alice",
                "item_id": "treat-item",
                "rank": 1,
                "source": "personalized",
                "variant": "treatment",
            },
        ]
    )
    events = pd.DataFrame(
        [
            {
                "user_id": "alice",
                "item_id": "treat-item",
                "event_type": "purchase",
                "occurred_at": "2026-08-28T12:00:00Z",
            }
        ]
    )
    report = evaluate_served(
        recs,
        events,
        generated_at="2026-08-28T03:00:00+00:00",
        ks=(1,),
        event_types=("purchase",),
        assigned={"alice": "control"},
    )
    assert report is not None
    assert report.metrics["HitRate@1"] == pytest.approx(0.0)


def test_evaluate_served_history_recs_respect_assignment() -> None:
    recs = pd.DataFrame(
        [
            {"user_id": "alice", "item_id": "porter", "rank": 1, "variant": "control"},
            {"user_id": "bob", "item_id": "porter", "rank": 1, "variant": "control"},
        ]
    )
    snapshot = "2026-08-28T01:00:00Z"
    history = pd.DataFrame(
        [
            {
                "user_id": "alice",
                "item_id": "lager",
                "rank": 1,
                "variant": "control",
                "generated_at": snapshot,
            },
            {
                "user_id": "alice",
                "item_id": "ipa",
                "rank": 1,
                "variant": "treatment",
                "generated_at": snapshot,
            },
            {"user_id": "bob", "item_id": "stout", "rank": 1, "variant": "control", "generated_at": snapshot},
        ]
    )
    events = pd.DataFrame(
        [
            {
                "user_id": "alice",
                "item_id": "ipa",
                "event_type": "purchase",
                "occurred_at": "2026-08-28T12:00:00Z",
            },
            {
                "user_id": "bob",
                "item_id": "stout",
                "event_type": "purchase",
                "occurred_at": "2026-08-28T12:00:00Z",
            },
        ]
    )
    report = evaluate_served(
        recs,
        events,
        generated_at=None,
        ks=(1,),
        event_types=("purchase",),
        history=history,
        assigned={"alice": "control"},
    )
    assert report is not None
    assert report.metrics["HitRate@1"] == pytest.approx(0.5)


@pytest.mark.parametrize("with_prior", [True, False])
def test_evaluate_served_popularity_metrics_need_prior_events(with_prior: bool) -> None:
    rows = [
        {
            "user_id": "alice",
            "item_id": "ipa",
            "event_type": "purchase",
            "occurred_at": "2026-08-28T12:00:00Z",
        }
    ]
    if with_prior:
        rows.append(
            {
                "user_id": "bob",
                "item_id": "ipa",
                "event_type": "purchase",
                "occurred_at": "2026-08-28T01:00:00Z",
            }
        )
    report = evaluate_served(
        pd.DataFrame([{"user_id": "alice", "item_id": "ipa", "rank": 1}]),
        pd.DataFrame(rows),
        generated_at="2026-08-28T03:00:00+00:00",
        ks=(1,),
        event_types=("purchase",),
    )
    assert report is not None
    assert "CatalogCoverage@1" in report.metrics
    assert ("MeanInvUserFreq@1" in report.metrics) is with_prior
    assert ("AvgRecPopularity@1" in report.metrics) is with_prior


def test_evaluate_tracking_orphan_click_does_not_count_click_through() -> None:
    rows = _track(
        {
            "kind": "impression",
            "user_id": "alice",
            "item_id": "ipa",
            "rank": 1,
            "occurred_at": "2026-08-28T12:00:00Z",
            "event_id": "imp-1",
        },
        {
            "kind": "click",
            "user_id": "bob",
            "item_id": "other",
            "occurred_at": "2026-08-28T12:05:00Z",
            "event_id": "clk-orphan",
        },
    )
    conversions = pd.DataFrame(
        [
            {
                "user_id": "bob",
                "item_id": "other",
                "event_type": "purchase",
                "occurred_at": "2026-08-28T12:10:00Z",
            }
        ]
    )
    report = evaluate_tracking(track_rows=rows, conversions=conversions, window_hours=24.0)
    assert report.overall.n_impressions == 1
    assert report.overall.n_clicks == 0
    assert report.overall.n_conversions_click == 0
    assert report.overall.n_conversions_view == 0
    assert report.overall.cvr_click == 0.0


def test_evaluate_tracking_overall_excludes_unattributed_click_and_conversion() -> None:
    rows = _track(
        {
            "kind": "impression",
            "user_id": "alice",
            "item_id": "ipa",
            "rank": 1,
            "occurred_at": "2026-08-28T12:00:00Z",
            "event_id": "imp-rank-1",
        },
        {
            "kind": "impression",
            "user_id": "alice",
            "item_id": "ipa",
            "rank": 5,
            "occurred_at": "2026-08-28T12:10:00Z",
            "event_id": "imp-rank-5",
        },
        {
            "kind": "click",
            "user_id": "alice",
            "item_id": "ipa",
            "occurred_at": "2026-08-28T12:11:00Z",
            "event_id": "clk-1",
        },
        {
            "kind": "click",
            "user_id": "bob",
            "item_id": "other",
            "occurred_at": "2026-08-28T12:11:00Z",
            "event_id": "clk-orphan",
        },
    )
    conversions = pd.DataFrame(
        [
            {
                "user_id": "bob",
                "item_id": "other",
                "event_type": "purchase",
                "occurred_at": "2026-08-28T12:12:00Z",
            },
            {
                "user_id": "alice",
                "item_id": "ipa",
                "event_type": "purchase",
                "occurred_at": "2026-08-28T12:12:00Z",
            },
        ]
    )
    report = evaluate_tracking(track_rows=rows, conversions=conversions, window_hours=24.0)
    assert report.overall.n_impressions == 2
    assert report.overall.n_clicks == 1
    assert report.overall.n_conversions_click == 1
    assert report.overall.n_conversions_view == 1
    assert report.by_rank["1"].n_clicks == 0
    assert report.by_rank["5"].n_clicks == 1
    assert report.by_rank["5"].n_conversions_click == 1


def test_annotate_source_unmatched_generated_at_does_not_take_later_snap() -> None:
    from cicerone.evaluation.tracking import annotate_impression_source

    snapshots = pd.DataFrame(
        [
            {
                "user_id": "alice",
                "item_id": "ipa",
                "source": "popular_fallback",
                "variant": "control",
                "generated_at": "2026-08-20T00:00:00Z",
            },
            {
                "user_id": "alice",
                "item_id": "ipa",
                "source": "personalized",
                "variant": "treatment",
                "generated_at": "2026-08-28T00:00:00Z",
            },
        ]
    )
    impressions = pd.DataFrame(
        [{"user_id": "alice", "item_id": "ipa", "generated_at": "2026-08-21T00:00:00Z"}]
    )
    annotated = annotate_impression_source(impressions, snapshots)
    assert pd.isna(annotated.iloc[0].get("source")) or annotated.iloc[0]["source"] != "personalized"


def test_evaluate_tracking_caps_ctr_at_one() -> None:
    rows = _track(
        {
            "kind": "impression",
            "user_id": "alice",
            "item_id": "ipa",
            "rank": 1,
            "occurred_at": "2026-08-28T12:00:00Z",
            "event_id": "imp-1",
        },
        {
            "kind": "click",
            "user_id": "alice",
            "item_id": "ipa",
            "occurred_at": "2026-08-28T12:01:00Z",
            "event_id": "clk-1",
        },
        {
            "kind": "click",
            "user_id": "alice",
            "item_id": "ipa",
            "occurred_at": "2026-08-28T12:02:00Z",
            "event_id": "clk-2",
        },
    )
    report = evaluate_tracking(track_rows=rows, conversions=pd.DataFrame(), window_hours=24.0)
    assert report.overall.n_impressions == 1
    assert report.overall.n_clicks == 1
    assert report.overall.ctr == pytest.approx(1.0)
    outcomes = user_track_outcomes(
        track_rows=rows,
        conversions=pd.DataFrame(),
        primary_metric="ctr",
        attribution="click",
        window_hours=24.0,
    )
    assert outcomes["alice"] == pytest.approx(1.0)


def test_evaluate_tracking_counts_unique_clicked_impressions() -> None:
    rows = _track(
        {
            "kind": "impression",
            "user_id": "alice",
            "item_id": "ipa",
            "rank": 1,
            "occurred_at": "2026-08-28T12:00:00Z",
            "event_id": "imp-1",
        },
        {
            "kind": "impression",
            "user_id": "alice",
            "item_id": "stout",
            "rank": 2,
            "occurred_at": "2026-08-28T12:00:00Z",
            "event_id": "imp-2",
        },
        {
            "kind": "click",
            "user_id": "alice",
            "item_id": "ipa",
            "occurred_at": "2026-08-28T12:01:00Z",
            "event_id": "clk-1",
        },
        {
            "kind": "click",
            "user_id": "alice",
            "item_id": "ipa",
            "occurred_at": "2026-08-28T12:02:00Z",
            "event_id": "clk-2",
        },
    )
    report = evaluate_tracking(track_rows=rows, conversions=pd.DataFrame(), window_hours=24.0)
    assert report.overall.n_impressions == 2
    assert report.overall.n_clicks == 1
    assert report.overall.ctr == pytest.approx(0.5)
    outcomes = user_track_outcomes(
        track_rows=rows,
        conversions=pd.DataFrame(),
        primary_metric="ctr",
        attribution="click",
        window_hours=24.0,
    )
    assert outcomes["alice"] == pytest.approx(0.5)


# A second click before the later conversion: one impression, two converting clicks.
@pytest.mark.parametrize("click_times", [("12:01",), ("12:01", "12:15")])
def test_evaluate_tracking_counts_unique_converted_impressions(click_times) -> None:
    rows = _track(
        *(
            {
                "kind": "impression",
                "user_id": "alice",
                "item_id": item,
                "variant": "control",
                "rank": rank,
                "occurred_at": "2026-08-28T12:00:00Z",
                "event_id": f"imp-{rank}",
            }
            for rank, item in ((1, "ipa"), (2, "stout"))
        ),
        *(
            {
                "kind": "click",
                "user_id": "alice",
                "item_id": "ipa",
                "occurred_at": f"2026-08-28T{at}:00Z",
                "event_id": f"clk-{at}",
            }
            for at in click_times
        ),
    )
    conversions = pd.DataFrame(
        [
            {"user_id": "alice", "item_id": "ipa", "event_type": "purchase", "occurred_at": at}
            for at in ("2026-08-28T12:10:00Z", "2026-08-28T12:20:00Z")
        ]
    )
    report = evaluate_tracking(track_rows=rows, conversions=conversions, window_hours=24.0)
    for metrics in (report.overall, report.by_variant["control"]):
        assert metrics.n_impressions == 2
        assert metrics.n_conversions_view == 1
        assert metrics.n_conversions_click == 1
        assert metrics.cvr_view == pytest.approx(0.5)
    for attribution in ("impression", "click"):
        outcomes = user_track_outcomes(
            track_rows=rows,
            conversions=conversions,
            primary_metric="conversion",
            attribution=attribution,
            window_hours=24.0,
        )
        assert outcomes["alice"] == pytest.approx(0.5)


def test_evaluate_tracking_blank_event_ids_count_separately() -> None:
    rows = _track(
        {
            "kind": "impression",
            "user_id": "alice",
            "item_id": "ipa",
            "rank": 1,
            "occurred_at": "2026-08-28T12:00:00Z",
            "event_id": "",
        },
        {
            "kind": "impression",
            "user_id": "alice",
            "item_id": "stout",
            "rank": 2,
            "occurred_at": "2026-08-28T12:00:00Z",
            "event_id": "",
        },
        {
            "kind": "click",
            "user_id": "alice",
            "item_id": "ipa",
            "occurred_at": "2026-08-28T12:01:00Z",
            "event_id": "clk-1",
        },
        {
            "kind": "click",
            "user_id": "alice",
            "item_id": "stout",
            "occurred_at": "2026-08-28T12:02:00Z",
            "event_id": "clk-2",
        },
    )
    report = evaluate_tracking(track_rows=rows, conversions=pd.DataFrame(), window_hours=24.0)
    assert report.overall.n_impressions == 2
    assert report.overall.n_clicks == 2
    outcomes = user_track_outcomes(
        track_rows=rows,
        conversions=pd.DataFrame(),
        primary_metric="ctr",
        attribution="click",
        window_hours=24.0,
    )
    assert outcomes["alice"] == pytest.approx(1.0)


def test_evaluate_tracking_leaves_out_future_events() -> None:
    future = (pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=1)).isoformat()
    rows = _track(
        {"kind": "impression", "user_id": "alice", "item_id": "ipa", "occurred_at": "2026-08-28T12:00:00Z"},
        {"kind": "impression", "user_id": "bob", "item_id": "ipa", "occurred_at": future},
    )
    conversions = pd.DataFrame(
        [{"user_id": "alice", "item_id": "ipa", "event_type": "purchase", "occurred_at": future}]
    )
    report = evaluate_tracking(track_rows=rows, conversions=conversions, window_hours=24 * 365 * 10)
    assert report.overall.n_impressions == 1
    assert report.overall.n_conversions_view == 0


def test_evaluate_tracking_blank_event_id_cannot_collide_with_explicit_id() -> None:
    rows = _track(
        *(
            {
                "kind": "impression",
                "user_id": "alice",
                "item_id": item,
                "rank": rank,
                "variant": "control",
                "occurred_at": "2026-08-28T12:00:00Z",
                "event_id": event_id,
            }
            for item, rank, event_id in (("ipa", 1, "imp-1"), ("stout", 2, ""))
        ),
    )
    conversions = pd.DataFrame(
        [
            {
                "user_id": "alice",
                "item_id": item,
                "event_type": "purchase",
                "occurred_at": "2026-08-28T12:10:00Z",
            }
            for item in ("ipa", "stout")
        ]
    )
    report = evaluate_tracking(track_rows=rows, conversions=conversions, window_hours=24.0)
    for metrics in (report.overall, report.by_variant["control"]):
        assert metrics.n_conversions_view == 2


def test_distinct_priors_by_group_without_prior_key_is_empty() -> None:
    from cicerone.evaluation.metrics import _distinct_priors_by_group

    frame = pd.DataFrame({"__dimension": ["variant"], "__dimension_value": ["control"]})
    assert _distinct_priors_by_group(frame).empty


def test_annotate_source_does_not_invent_variant_from_later_snap() -> None:
    from cicerone.evaluation.tracking import annotate_impression_source

    snapshots = pd.DataFrame(
        [
            {
                "user_id": "alice",
                "item_id": "ipa",
                "source": "popular_fallback",
                "variant": "control",
                "generated_at": "2026-08-20T00:00:00Z",
            },
            {
                "user_id": "alice",
                "item_id": "ipa",
                "source": "personalized",
                "variant": "treatment",
                "generated_at": "2026-08-28T00:00:00Z",
            },
        ]
    )
    impressions = pd.DataFrame([{"user_id": "alice", "item_id": "ipa"}])
    annotated = annotate_impression_source(impressions, snapshots)
    assert "variant" not in annotated.columns or pd.isna(annotated.iloc[0].get("variant"))


def test_annotate_source_untimestamped_keeps_latest_source() -> None:
    from cicerone.evaluation.tracking import annotate_impression_source

    snapshots = pd.DataFrame(
        [
            {
                "user_id": "alice",
                "item_id": "ipa",
                "source": "popular_fallback",
                "variant": "control",
                "generated_at": "2026-08-20T00:00:00Z",
            },
            {
                "user_id": "alice",
                "item_id": "ipa",
                "source": "personalized",
                "variant": "treatment",
                "generated_at": "2026-08-28T00:00:00Z",
            },
        ]
    )
    impressions = pd.DataFrame([{"user_id": "alice", "item_id": "ipa", "generated_at": None}])
    annotated = annotate_impression_source(impressions, snapshots)
    assert annotated.iloc[0]["source"] == "personalized"
    assert "variant" not in annotated.columns or pd.isna(annotated.iloc[0].get("variant"))


def test_annotate_source_untimestamped_keeps_existing_source() -> None:
    from cicerone.evaluation.tracking import annotate_impression_source

    snapshots = pd.DataFrame(
        [
            {
                "user_id": "alice",
                "item_id": "ipa",
                "source": "personalized",
                "variant": "treatment",
                "generated_at": "2026-08-28T00:00:00Z",
            }
        ]
    )
    impressions = pd.DataFrame(
        [{"user_id": "alice", "item_id": "ipa", "generated_at": None, "source": "logged"}]
    )
    annotated = annotate_impression_source(impressions, snapshots)
    assert annotated.iloc[0]["source"] == "logged"
    assert "variant" not in annotated.columns or pd.isna(annotated.iloc[0].get("variant"))


def test_annotate_source_untimestamped_does_not_clear_source_without_match() -> None:
    from cicerone.evaluation.tracking import annotate_impression_source

    snapshots = pd.DataFrame(
        [
            {
                "user_id": "bob",
                "item_id": "stout",
                "source": "personalized",
                "generated_at": "2026-08-28T00:00:00Z",
            }
        ]
    )
    impressions = pd.DataFrame(
        [{"user_id": "alice", "item_id": "ipa", "generated_at": None, "source": "logged"}]
    )
    annotated = annotate_impression_source(impressions, snapshots)
    assert annotated.iloc[0]["source"] == "logged"


def test_annotate_source_matches_shared_item_by_variant() -> None:
    from cicerone.evaluation.tracking import annotate_impression_source

    recs = pd.DataFrame(
        [
            {
                "user_id": "alice",
                "item_id": "ipa",
                "source": "control_model",
                "variant": "control",
                "generated_at": "2026-08-28T00:00:00Z",
            },
            {
                "user_id": "alice",
                "item_id": "ipa",
                "source": "treatment_model",
                "variant": "treatment",
                "generated_at": "2026-08-28T00:00:00Z",
            },
            {
                "user_id": "alice",
                "item_id": "ipa",
                "source": "later_control",
                "variant": "control",
                "generated_at": "2026-08-29T00:00:00Z",
            },
        ]
    )
    impressions = pd.DataFrame(
        [
            {
                "user_id": "alice",
                "item_id": "ipa",
                "variant": "control",
                "generated_at": "2026-08-28T00:00:00Z",
            },
            {
                "user_id": "alice",
                "item_id": "ipa",
                "variant": "treatment",
                "generated_at": "2026-08-28T00:00:00Z",
            },
            {"user_id": "alice", "item_id": "ipa", "variant": None, "generated_at": None},
        ]
    )
    annotated = annotate_impression_source(impressions, recs)
    stamped = annotated.dropna(subset=["variant"]).set_index("variant")
    assert stamped.loc["control", "source"] == "control_model"
    assert stamped.loc["treatment", "source"] == "treatment_model"
    blank = annotated[annotated["variant"].isna()]
    assert list(blank["source"]) == ["later_control"]


def test_evaluate_tracking_attributes_shared_item_by_variant() -> None:
    recs = pd.DataFrame(
        [
            {
                "user_id": "alice",
                "item_id": "ipa",
                "source": "control_model",
                "variant": "control",
                "generated_at": "2026-08-28T00:00:00Z",
            },
            {
                "user_id": "alice",
                "item_id": "ipa",
                "source": "treatment_model",
                "variant": "treatment",
                "generated_at": "2026-08-28T00:00:00Z",
            },
        ]
    )
    report = evaluate_tracking(
        track_rows=[
            {
                "kind": "impression",
                "user_id": "alice",
                "item_id": "ipa",
                "variant": "control",
                "rank": 1,
                "occurred_at": "2026-08-28T01:00:00Z",
                "event_id": "imp-control",
                "generated_at": "2026-08-28T00:00:00Z",
            },
            {
                "kind": "impression",
                "user_id": "alice",
                "item_id": "ipa",
                "variant": "treatment",
                "rank": 1,
                "occurred_at": "2026-08-28T01:00:00Z",
                "event_id": "imp-treatment",
                "generated_at": "2026-08-28T00:00:00Z",
            },
        ],
        conversions=pd.DataFrame(),
        recommendations=recs,
    )
    assert report.by_source["control_model"].n_impressions == 1
    assert report.by_source["treatment_model"].n_impressions == 1


def test_annotate_source_without_generated_at_keeps_variant() -> None:
    from cicerone.evaluation.tracking import annotate_impression_source

    recs = pd.DataFrame(
        [{"user_id": "alice", "item_id": "ipa", "source": "personalized", "variant": "control"}]
    )
    impressions = pd.DataFrame([{"user_id": "alice", "item_id": "ipa"}])
    annotated = annotate_impression_source(impressions, recs)
    assert annotated.iloc[0]["source"] == "personalized"
    assert annotated.iloc[0]["variant"] == "control"


def test_filter_events_since_without_occurred_at_is_empty() -> None:
    frame = pd.DataFrame([{"user_id": "u1", "event_type": "purchase", "quantity": 1}])
    filtered = _filter_events_since(frame, "2026-08-28T00:00:00Z")
    assert filtered.empty


def test_load_metric_events_invalid_since_is_empty(tmp_path) -> None:
    settings = make_settings(
        input=local_output(tmp_path),
    )
    frame = load_metric_events(settings, since="not-a-date")
    assert frame.empty
    assert list(frame.columns) == list(EVENT_METRIC_COLUMNS)


def test_load_metric_events_dataset_pushes_since_filter(tmp_path, monkeypatch) -> None:
    settings = make_settings(
        input=local_output(tmp_path),
    )
    seen: dict[str, object] = {}

    def _read(_options, _filename, **kwargs):
        seen.update(kwargs)
        return pd.DataFrame(
            [
                {
                    "user_id": "u1",
                    "item_id": "i1",
                    "event_type": "purchase",
                    "quantity": 1,
                    "occurred_at": "2026-08-29T06:00:00Z",
                }
            ]
        )

    monkeypatch.setattr("cicerone.evaluation.context.read_parquet", _read)
    frame = load_metric_events(settings, event_types=("purchase",), since="2026-08-29T05:00:00+00:00")
    filters = list(seen.get("filters") or [])
    assert ("event_type", "in", ["purchase"]) in filters
    since_filters = [item for item in filters if item[0] == "occurred_at" and item[1] == ">="]
    assert since_filters
    assert not isinstance(since_filters[0][2], str)
    assert len(frame) == 1


def test_load_metric_events_dataset_retries_string_since_filter(tmp_path, monkeypatch) -> None:
    settings = make_settings(
        input=local_output(tmp_path),
    )
    calls: list[object] = []

    def _read(_options, _filename, **kwargs):
        bound = next(
            (item[2] for item in (kwargs.get("filters") or []) if item[0] == "occurred_at"),
            None,
        )
        calls.append(bound)
        if not isinstance(bound, str):
            raise ArrowNotImplementedError("greater_equal has no kernel for (string, timestamp)")
        return pd.DataFrame(
            [
                {
                    "user_id": "u1",
                    "item_id": "i1",
                    "event_type": "purchase",
                    "quantity": 1,
                    "occurred_at": "2026-08-29T06:00:00Z",
                }
            ]
        )

    monkeypatch.setattr("cicerone.evaluation.context.read_parquet", _read)
    frame = load_metric_events(settings, event_types=("purchase",), since="2026-08-29T05:00:00+00:00")
    assert len(calls) == 2
    assert not isinstance(calls[0], str)
    assert calls[1] == "2026-08-28"
    assert len(frame) == 1


def test_load_metric_events_dataset_filter_failure_is_empty(tmp_path, monkeypatch) -> None:
    settings = make_settings(
        input=local_output(tmp_path),
    )
    calls = {"n": 0}

    def _read(_options, _filename, **_kwargs):
        calls["n"] += 1
        raise ArrowNotImplementedError("unsupported occurred_at")

    monkeypatch.setattr("cicerone.evaluation.context.read_parquet", _read)
    frame = load_metric_events(settings, event_types=("purchase",), since="2026-08-29T05:00:00+00:00")
    assert calls["n"] == 4
    assert frame.empty


def test_load_metric_events_dataset_s3_missing_is_empty(tmp_path, monkeypatch) -> None:
    settings = make_settings(
        input=local_output(tmp_path),
    )

    monkeypatch.setattr("cicerone.evaluation.context.read_parquet", raising(OSError("NoSuchKey")))
    monkeypatch.setattr("cicerone.evaluation.context.is_storage_not_found", lambda _exc: True)
    frame = load_metric_events(settings, since="2026-08-29T05:00:00+00:00")
    assert frame.empty


def test_load_metric_events_dataset_unbounded_retries(tmp_path, monkeypatch) -> None:
    settings = make_settings(
        input=local_output(tmp_path),
    )
    calls: list[object] = []

    def _read(_options, _filename, **kwargs):
        calls.append(kwargs.get("filters"))
        if kwargs.get("filters"):
            raise ArrowTypeError("event_type filter")
        return pd.DataFrame(
            [
                {
                    "user_id": "u1",
                    "item_id": "i1",
                    "event_type": "purchase",
                    "quantity": 1,
                    "occurred_at": "2026-08-29T06:00:00Z",
                }
            ]
        )

    monkeypatch.setattr("cicerone.evaluation.context.read_parquet", _read)
    frame = load_metric_events(settings, event_types=("purchase",))
    assert calls[0] == [("event_type", "in", ["purchase"])]
    assert calls[-1] is None
    assert len(frame) == 1


def test_load_metric_events_db_pushes_since_predicate(monkeypatch) -> None:
    settings = make_settings(input=IOSettings(kind="db", options={"database_url": "sqlite+pysqlite://"}))
    captured: dict[str, object] = {}

    def _read_sql(stmt, _engine, params=None):
        captured["sql"] = str(stmt)
        captured["params"] = params
        return pd.DataFrame(columns=["user_id", "item_id", "event_type", "occurred_at"])

    _patch_metric_sql(monkeypatch, _read_sql)
    frame = load_metric_events(settings, event_types=("purchase",), since="2026-08-29T05:00:00+00:00")
    assert "occurred_at >= :since" in str(captured["sql"])
    assert re.search(r"\bquantity\b", str(captured["sql"]))
    assert captured["params"]["since"] == "2026-08-28"
    assert captured["params"]["types"] == ["purchase"]
    assert frame.empty


def test_load_metric_events_query_pushes_since_predicate(monkeypatch) -> None:
    settings = make_settings(
        input=IOSettings(
            kind="db",
            options={
                "database_url": "sqlite+pysqlite://",
                "events_query": "SELECT user_id, item_id, event_type, quantity, occurred_at FROM events",
            },
        )
    )
    captured: dict[str, object] = {}

    def _read_sql(stmt, _engine, params=None):
        captured["sql"] = str(stmt)
        captured["params"] = params
        return pd.DataFrame(columns=list(EVENT_METRIC_COLUMNS))

    _patch_metric_sql(monkeypatch, _read_sql)
    frame = load_metric_events(settings, event_types=("purchase",), since="2026-08-29T05:00:00+00:00")
    assert "_cicerone_metric_events" in str(captured["sql"])
    assert "occurred_at >= :since" in str(captured["sql"])
    assert captured["params"]["since"] == "2026-08-28"
    assert captured["params"]["types"] == ["purchase"]
    assert frame.empty


def test_load_metric_events_query_keeps_limit(monkeypatch) -> None:
    settings = make_settings(
        input=IOSettings(
            kind="db",
            options={
                "database_url": "sqlite+pysqlite://",
                "events_query": (
                    "SELECT user_id, item_id, event_type, quantity, occurred_at "
                    "FROM events ORDER BY occurred_at DESC LIMIT 100"
                ),
            },
        )
    )
    captured: dict[str, object] = {}

    def _read_sql(stmt, _engine, params=None):
        captured["sql"] = str(stmt)
        captured["params"] = params
        return pd.DataFrame(columns=list(EVENT_METRIC_COLUMNS))

    _patch_metric_sql(monkeypatch, _read_sql)
    load_metric_events(settings, event_types=("purchase",), since="2026-08-29T05:00:00+00:00")
    assert "_cicerone_metric_events" not in str(captured["sql"])
    assert "LIMIT 100" in str(captured["sql"])


def test_load_metric_events_query_quoted_offset_still_wraps(monkeypatch) -> None:
    settings = make_settings(
        input=IOSettings(
            kind="db",
            options={
                "database_url": "sqlite+pysqlite://",
                "events_query": (
                    'SELECT user_id, item_id, event_type, quantity, occurred_at AS "offset" FROM events'
                ),
            },
        )
    )
    captured: dict[str, object] = {}

    def _read_sql(stmt, _engine, params=None):
        captured["sql"] = str(stmt)
        return pd.DataFrame(columns=list(EVENT_METRIC_COLUMNS))

    _patch_metric_sql(monkeypatch, _read_sql)
    load_metric_events(settings, since="2026-08-29T05:00:00+00:00")
    assert "_cicerone_metric_events" in str(captured["sql"])


def test_load_metric_events_query_comment_limit_still_wraps(monkeypatch) -> None:
    settings = make_settings(
        input=IOSettings(
            kind="db",
            options={
                "database_url": "sqlite+pysqlite://",
                "events_query": (
                    "SELECT user_id, item_id, event_type, quantity, occurred_at FROM events -- LIMIT 100"
                ),
            },
        )
    )
    captured: dict[str, object] = {}

    def _read_sql(stmt, _engine, params=None):
        captured["sql"] = str(stmt)
        captured["params"] = params
        return pd.DataFrame(columns=list(EVENT_METRIC_COLUMNS))

    _patch_metric_sql(monkeypatch, _read_sql)
    load_metric_events(settings, event_types=("purchase",), since="2026-08-29T05:00:00+00:00")
    assert "_cicerone_metric_events" in str(captured["sql"])
    assert "occurred_at >= :since" in str(captured["sql"])
    assert captured["params"]["since"] == "2026-08-28"


def test_load_metric_events_query_block_comment_offset_still_wraps(monkeypatch) -> None:
    settings = make_settings(
        input=IOSettings(
            kind="db",
            options={
                "database_url": "sqlite+pysqlite://",
                "events_query": (
                    "SELECT user_id, item_id, event_type, quantity, occurred_at FROM events /* OFFSET 1 */"
                ),
            },
        )
    )
    captured: dict[str, object] = {}

    def _read_sql(stmt, _engine, params=None):
        captured["sql"] = str(stmt)
        return pd.DataFrame(columns=list(EVENT_METRIC_COLUMNS))

    _patch_metric_sql(monkeypatch, _read_sql)
    load_metric_events(settings, since="2026-08-29T05:00:00+00:00")
    assert "_cicerone_metric_events" in str(captured["sql"])


def test_load_metric_events_query_subquery_limit_still_wraps(monkeypatch) -> None:
    settings = make_settings(
        input=IOSettings(
            kind="db",
            options={
                "database_url": "sqlite+pysqlite://",
                "events_query": (
                    "SELECT user_id, item_id, event_type, quantity, occurred_at "
                    "FROM (SELECT * FROM events LIMIT 1) AS ev"
                ),
            },
        )
    )
    captured: dict[str, object] = {}

    def _read_sql(stmt, _engine, params=None):
        captured["sql"] = str(stmt)
        return pd.DataFrame(columns=list(EVENT_METRIC_COLUMNS))

    _patch_metric_sql(monkeypatch, _read_sql)
    load_metric_events(settings, since="2026-08-29T05:00:00+00:00")
    assert "_cicerone_metric_events" in str(captured["sql"])


def test_load_metric_events_db_bound_failure_is_empty(monkeypatch) -> None:
    settings = make_settings(input=IOSettings(kind="db", options={"database_url": "sqlite+pysqlite://"}))

    _patch_metric_sql(monkeypatch, raising(OSError("sql down")))

    monkeypatch.setattr(
        "cicerone.evaluation.context.build_input_source", raising(AssertionError("unbounded fallback"))
    )
    frame = load_metric_events(settings, event_types=("purchase",), since="2026-08-29T05:00:00+00:00")
    assert frame.empty


def test_load_metric_events_db_engine_failure_is_empty(monkeypatch) -> None:
    settings = make_settings(input=IOSettings(kind="db", options={"database_url": "sqlite+pysqlite://"}))

    monkeypatch.setattr("cicerone.evaluation.context.engine_for", raising(OSError("engine down")))

    monkeypatch.setattr(
        "cicerone.evaluation.context.build_input_source", raising(AssertionError("unbounded fallback"))
    )
    frame = load_metric_events(settings, event_types=("purchase",), since="2026-08-29T05:00:00+00:00")
    assert frame.empty


def test_load_metric_events_dataset_propagates_unexpected_errors(tmp_path, monkeypatch) -> None:
    settings = make_settings(
        input=local_output(tmp_path),
    )

    monkeypatch.setattr(
        "cicerone.evaluation.context.read_parquet",
        raising(Boom("bug")),
    )
    with pytest.raises(Boom, match="bug"):
        load_metric_events(settings, since="2026-08-29T05:00:00+00:00")


def test_load_metric_events_dataset_arrow_invalid_is_empty(tmp_path, monkeypatch) -> None:
    from pyarrow.lib import ArrowInvalid

    settings = make_settings(
        input=local_output(tmp_path),
    )

    monkeypatch.setattr(
        "cicerone.evaluation.context.read_parquet", raising(ArrowInvalid("filter type mismatch"))
    )
    frame = load_metric_events(settings, since="2026-08-29T05:00:00+00:00")
    assert frame.empty


def test_load_metric_events_dataset_arrow_type_error_is_empty(tmp_path, monkeypatch) -> None:
    from pyarrow.lib import ArrowTypeError

    settings = make_settings(
        input=local_output(tmp_path),
    )

    monkeypatch.setattr(
        "cicerone.evaluation.context.read_parquet", raising(ArrowTypeError("filter type mismatch"))
    )
    assert load_metric_events(settings, since="2026-08-29T05:00:00+00:00").empty


def test_load_metric_events_dataset_propagates_type_error(tmp_path, monkeypatch) -> None:
    settings = make_settings(
        input=local_output(tmp_path),
    )

    monkeypatch.setattr("cicerone.evaluation.context.read_parquet", raising(TypeError("bug")))
    with pytest.raises(TypeError, match="bug"):
        load_metric_events(settings, since="2026-08-29T05:00:00+00:00")


def test_evaluate_served_propagates_rectools_type_error(monkeypatch) -> None:
    monkeypatch.setattr(
        "cicerone.evaluation.served.calc_metrics",
        raising(TypeError("bug")),
    )
    with pytest.raises(TypeError, match="bug"):
        evaluate_served(
            pd.DataFrame([{"user_id": "alice", "item_id": "ipa", "rank": 1, "source": "personalized"}]),
            pd.DataFrame(
                [
                    {
                        "user_id": "alice",
                        "item_id": "ipa",
                        "event_type": "purchase",
                        "occurred_at": "2026-08-28T12:00:00Z",
                    }
                ]
            ),
            generated_at=None,
            ks=(1,),
            event_types=("purchase",),
        )


def test_load_metric_events_dataset_arrow_io_is_empty(tmp_path, monkeypatch) -> None:
    from pyarrow.lib import ArrowIOError

    settings = make_settings(
        input=local_output(tmp_path),
    )

    monkeypatch.setattr(
        "cicerone.evaluation.context.read_parquet", raising(ArrowIOError("parquet read failed"))
    )
    frame = load_metric_events(settings, since="2026-08-29T05:00:00+00:00")
    assert frame.empty


def test_load_metric_events_dataset_arrow_memory_propagates(tmp_path, monkeypatch) -> None:
    from pyarrow.lib import ArrowMemoryError

    settings = make_settings(
        input=local_output(tmp_path),
    )

    monkeypatch.setattr("cicerone.evaluation.context.read_parquet", raising(ArrowMemoryError("oom")))
    with pytest.raises(ArrowMemoryError, match="oom"):
        load_metric_events(settings, since="2026-08-29T05:00:00+00:00")


def test_load_metric_events_db_propagates_unexpected_errors(monkeypatch) -> None:
    settings = make_settings(input=IOSettings(kind="db", options={"database_url": "sqlite+pysqlite://"}))

    monkeypatch.setattr(
        "cicerone.evaluation.context.engine_for",
        raising(Boom("bug")),
    )
    with pytest.raises(Boom, match="bug"):
        load_metric_events(settings, since="2026-08-29T05:00:00+00:00")


def test_load_metric_events_dataset_keeps_quantity(tmp_path, monkeypatch) -> None:
    settings = make_settings(
        input=local_output(tmp_path),
    )
    seen: dict[str, object] = {}

    def _read(_options, _filename, **kwargs):
        seen["columns"] = kwargs.get("columns")
        return pd.DataFrame(
            [
                {
                    "user_id": "u1",
                    "item_id": "i1",
                    "event_type": "purchase",
                    "quantity": 3,
                    "occurred_at": "2026-08-29T06:00:00Z",
                }
            ]
        )

    monkeypatch.setattr("cicerone.evaluation.context.read_parquet", _read)
    frame = load_metric_events(settings, event_types=("purchase",), since="2026-08-29T05:00:00+00:00")
    assert seen.get("columns") == list(EVENT_METRIC_COLUMNS)
    assert frame.iloc[0]["quantity"] == 3


def test_load_metric_events_db_retries_without_quantity(monkeypatch) -> None:
    from sqlalchemy.exc import ProgrammingError

    settings = make_settings(input=IOSettings(kind="db", options={"database_url": "sqlite+pysqlite://"}))
    calls: list[str] = []

    def _read_sql(stmt, _engine, params=None):
        sql = str(stmt)
        calls.append(sql)
        if re.search(r"\bquantity\b", sql):
            raise ProgrammingError("SELECT", {}, Exception('column "quantity" does not exist'))
        return pd.DataFrame(
            [
                {
                    "user_id": "u1",
                    "item_id": "i1",
                    "event_type": "purchase",
                    "occurred_at": "2026-08-29T06:00:00Z",
                }
            ]
        )

    _patch_metric_sql(monkeypatch, _read_sql)
    frame = load_metric_events(settings, event_types=("purchase",), since="2026-08-29T05:00:00+00:00")
    assert len(calls) == 2
    assert re.search(r"\bquantity\b", calls[0])
    assert not re.search(r"\bquantity\b", calls[1])
    assert frame.iloc[0]["quantity"] == 1


def test_load_metric_events_query_limit_defaults_quantity(monkeypatch) -> None:
    settings = make_settings(
        input=IOSettings(
            kind="db",
            options={
                "database_url": "sqlite+pysqlite://",
                "events_query": ("SELECT user_id, item_id, event_type, occurred_at FROM events LIMIT 100"),
            },
        )
    )

    def _read_sql(stmt, _engine, params=None):
        return pd.DataFrame(
            [
                {
                    "user_id": "u1",
                    "item_id": "i1",
                    "event_type": "purchase",
                    "occurred_at": "2026-08-29T06:00:00Z",
                }
            ]
        )

    _patch_metric_sql(monkeypatch, _read_sql)
    frame = load_metric_events(settings, since="2026-08-29T05:00:00+00:00")
    assert frame.iloc[0]["quantity"] == 1


def test_evaluate_served_adds_ild_and_serendipity() -> None:
    recs = pd.DataFrame(
        [
            {"user_id": "alice", "item_id": "ipa", "rank": 1, "source": "personalized"},
            {"user_id": "alice", "item_id": "stout", "rank": 2, "source": "personalized"},
        ]
    )
    events = pd.DataFrame(
        [
            {
                "user_id": "alice",
                "item_id": "lager",
                "event_type": "purchase",
                "occurred_at": "2026-08-27T12:00:00Z",
            },
            {
                "user_id": "alice",
                "item_id": "ipa",
                "event_type": "purchase",
                "occurred_at": "2026-08-28T12:00:00Z",
            },
        ]
    )
    catalog = pd.DataFrame(
        [
            {"item_id": "ipa", "category": "ale"},
            {"item_id": "stout", "category": "stout"},
            {"item_id": "lager", "category": "lager"},
        ]
    )
    report = evaluate_served(
        recs,
        events,
        generated_at="2026-08-28T03:00:00+00:00",
        ks=(2,),
        event_types=("purchase",),
        catalog=catalog,
        item_features=(("category", "categorical"),),
    )
    assert report is not None
    assert report.metrics["IntraListDiversity@2"] > 0
    assert "Serendipity@2" in report.metrics


def test_evaluate_served_skips_ild_without_item_features() -> None:
    recs = pd.DataFrame(
        [
            {"user_id": "alice", "item_id": "ipa", "rank": 1, "source": "personalized"},
            {"user_id": "alice", "item_id": "stout", "rank": 2, "source": "personalized"},
        ]
    )
    events = pd.DataFrame(
        [
            {
                "user_id": "alice",
                "item_id": "ipa",
                "event_type": "purchase",
                "occurred_at": "2026-08-28T12:00:00Z",
            }
        ]
    )
    report = evaluate_served(
        recs,
        events,
        generated_at="2026-08-28T03:00:00+00:00",
        ks=(2,),
        event_types=("purchase",),
        catalog=pd.DataFrame([{"item_id": "ipa"}, {"item_id": "stout"}]),
        item_features=(("category", "categorical"),),
    )
    assert report is not None
    assert "IntraListDiversity@2" not in report.metrics
    assert "Serendipity@2" not in report.metrics


def test_item_features_skip_blank_columns() -> None:
    from cicerone.evaluation.served import _discrete_feature, _item_features

    assert _discrete_feature(None) is None
    assert _item_features(pd.DataFrame({"item_id": ["ipa"], "category": [None]})) is None
    assert (
        _item_features(
            pd.DataFrame({"item_id": ["ipa"], "category": [None]}),
            (("category", "categorical"),),
        )
        is None
    )
    assert _item_features(["ipa", "stout"], (("category", "categorical"),)) is None
    assert (
        _item_features(
            pd.DataFrame({"item_id": ["ipa"], "published": [True], "in_stock": [True]}),
            (("category", "categorical"),),
        )
        is None
    )


def test_evaluate_served_swallows_ild_and_serendipity_errors(monkeypatch) -> None:
    from cicerone.evaluation import served as served_mod

    recs = pd.DataFrame(
        [
            {"user_id": "alice", "item_id": "ipa", "rank": 1, "source": "personalized"},
            {"user_id": "alice", "item_id": "stout", "rank": 2, "source": "personalized"},
        ]
    )
    events = pd.DataFrame(
        [
            {
                "user_id": "alice",
                "item_id": "lager",
                "event_type": "purchase",
                "occurred_at": "2026-08-27T12:00:00Z",
            },
            {
                "user_id": "alice",
                "item_id": "ipa",
                "event_type": "purchase",
                "occurred_at": "2026-08-28T12:00:00Z",
            },
        ]
    )
    catalog = pd.DataFrame(
        [
            {"item_id": "ipa", "category": "ale"},
            {"item_id": "stout", "category": "stout"},
            {"item_id": "lager", "category": "lager"},
        ]
    )
    real = served_mod.calc_metrics

    def _calc(metrics, *args, **kwargs):
        names = metrics if isinstance(metrics, dict) else {}
        if any(str(name).startswith("Serendipity") for name in names):
            raise ValueError("serendipity")
        if any(str(name).startswith("IntraListDiversity") for name in names):
            raise KeyError("ild")
        return real(metrics, *args, **kwargs)

    monkeypatch.setattr(served_mod, "calc_metrics", _calc)
    report = evaluate_served(
        recs,
        events,
        generated_at="2026-08-28T03:00:00+00:00",
        ks=(2,),
        event_types=("purchase",),
        catalog=catalog,
        item_features=(("category", "categorical"),),
    )
    assert report is not None
    assert "HitRate@2" in report.metrics
    assert "IntraListDiversity@2" not in report.metrics
    assert "Serendipity@2" not in report.metrics


def test_evaluate_served_ild_ignores_availability_columns() -> None:
    recs = pd.DataFrame(
        [
            {"user_id": "alice", "item_id": "ipa", "rank": 1, "source": "personalized"},
            {"user_id": "alice", "item_id": "stout", "rank": 2, "source": "personalized"},
        ]
    )
    events = pd.DataFrame(
        [
            {
                "user_id": "alice",
                "item_id": "ipa",
                "event_type": "purchase",
                "occurred_at": "2026-08-28T12:00:00Z",
            }
        ]
    )
    catalog = pd.DataFrame(
        [
            {"item_id": "ipa", "published": True, "in_stock": True},
            {"item_id": "stout", "published": True, "in_stock": False},
        ]
    )
    report = evaluate_served(
        recs,
        events,
        generated_at="2026-08-28T03:00:00+00:00",
        ks=(2,),
        event_types=("purchase",),
        catalog=catalog,
        item_features=(("category", "categorical"),),
    )
    assert report is not None
    assert "IntraListDiversity@2" not in report.metrics


def test_evaluate_served_ild_without_later_events() -> None:
    recs = pd.DataFrame(
        [
            {"user_id": "alice", "item_id": "ipa", "rank": 1, "source": "personalized"},
            {"user_id": "alice", "item_id": "stout", "rank": 2, "source": "personalized"},
        ]
    )
    catalog = pd.DataFrame(
        [
            {"item_id": "ipa", "category": "ale"},
            {"item_id": "stout", "category": "stout"},
        ]
    )
    report = evaluate_served(
        recs,
        pd.DataFrame(),
        generated_at="2026-08-28T03:00:00+00:00",
        ks=(2,),
        event_types=("purchase",),
        catalog=catalog,
        item_features=(("category", "categorical"),),
    )
    assert report is not None
    assert report.n_users_with_events == 0
    assert report.metrics["IntraListDiversity@2"] > 0
    assert "Serendipity@2" not in report.metrics


def test_evaluate_served_ild_skips_users_missing_catalog_features() -> None:
    recs = pd.DataFrame(
        [
            {"user_id": "alice", "item_id": "ipa", "rank": 1, "source": "personalized"},
            {"user_id": "alice", "item_id": "stout", "rank": 2, "source": "personalized"},
            {"user_id": "bob", "item_id": "ipa", "rank": 1, "source": "personalized"},
            {"user_id": "bob", "item_id": "ghost", "rank": 2, "source": "personalized"},
        ]
    )
    catalog = pd.DataFrame(
        [
            {"item_id": "ipa", "category": "ale"},
            {"item_id": "stout", "category": "stout"},
        ]
    )
    report = evaluate_served(
        recs,
        pd.DataFrame(),
        generated_at="2026-08-28T03:00:00+00:00",
        ks=(2,),
        event_types=("purchase",),
        catalog=catalog,
        item_features=(("category", "categorical"),),
    )
    assert report is not None
    assert report.metrics["IntraListDiversity@2"] > 0


def test_item_features_encode_list_columns() -> None:
    from cicerone.evaluation.served import _item_features, _list_tokens

    assert _list_tokens(None) == []
    assert _list_tokens(["ipa", None, "stout"]) == ["ipa", "stout"]
    encoded = _item_features(
        pd.DataFrame(
            [
                {"item_id": "ipa", "styles": ["hoppy", "bitter"]},
                {"item_id": "stout", "styles": "roasty,dark"},
            ]
        ),
        (("styles", "list"),),
    )
    assert encoded is not None
    assert encoded.loc["ipa"].sum() == 2
    assert encoded.loc["stout"].sum() == 2


def test_evaluate_served_swallows_ild_calculator_errors(monkeypatch) -> None:
    from cicerone.evaluation import served as served_mod

    recs = pd.DataFrame(
        [
            {"user_id": "alice", "item_id": "ipa", "rank": 1, "source": "personalized"},
            {"user_id": "alice", "item_id": "stout", "rank": 2, "source": "personalized"},
        ]
    )
    catalog = pd.DataFrame(
        [
            {"item_id": "ipa", "category": "ale"},
            {"item_id": "stout", "category": "stout"},
        ]
    )
    monkeypatch.setattr(
        served_mod,
        "PairwiseHammingDistanceCalculator",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("calculator")),
    )
    report = evaluate_served(
        recs,
        pd.DataFrame(),
        generated_at="2026-08-28T03:00:00+00:00",
        ks=(2,),
        event_types=("purchase",),
        catalog=catalog,
        item_features=(("category", "categorical"),),
    )
    assert report is not None
    assert "IntraListDiversity@2" not in report.metrics


def test_item_feature_specs_from_features_toml(tmp_path) -> None:
    from cicerone.job_eval import _item_feature_specs

    path = tmp_path / "features.toml"
    path.write_text(
        '[event_weights]\npurchase = 1.0\n\n[[item_features]]\ncolumn = "category"\ntype = "categorical"\n',
        encoding="utf-8",
    )
    output = local_output(tmp_path)
    settings = make_settings(output=output, feature_config_path=str(path))
    assert _item_feature_specs(settings) == (("category", "categorical"),)
    settings = make_settings(output=output, feature_config_path=str(tmp_path / "missing.toml"))
    assert _item_feature_specs(settings) == ()


def _surface_track(user: str, item: str, surface: str | None, *, clicked: bool) -> list[dict]:
    stamp = {"user_id": user, "item_id": item, "variant": "control"}
    if surface is not None:
        stamp["surface"] = surface
    key = f"{user}-{item}-{surface}"
    rows = [
        {
            **stamp,
            "kind": "impression",
            "rank": 1,
            "occurred_at": "2026-08-28T12:00:00Z",
            "event_id": f"i-{key}",
        }
    ]
    if clicked:
        rows.append({**stamp, "kind": "click", "occurred_at": "2026-08-28T12:05:00Z", "event_id": f"c-{key}"})
    return rows


def test_evaluate_tracking_splits_surfaces_and_keeps_the_headline() -> None:
    conversions = pd.DataFrame(
        [
            {
                "user_id": "a",
                "item_id": "ipa",
                "event_type": "purchase",
                "occurred_at": "2026-08-28T13:00:00Z",
            },
        ]
    )
    listed = [
        *_surface_track("a", "ipa", None, clicked=False),
        *_surface_track("a", "stout", "recommendations", clicked=True),
    ]
    elsewhere = [
        # Same user and item as an unclicked recommendation: the click stays with popular.
        *_surface_track("a", "ipa", "popular", clicked=True),
        *_surface_track("b", "ipa", "popular", clicked=False),
        # Clicked as a recommendation, not here.
        *_surface_track("a", "stout", "popular", clicked=False),
        *_surface_track("b", "stout", "similar", clicked=False),
    ]
    alone = evaluate_tracking(track_rows=listed, conversions=conversions)
    mixed = evaluate_tracking(track_rows=[*elsewhere, *listed], conversions=conversions)
    before, after = alone.as_dict(), mixed.as_dict()
    assert list(before.pop("by_surface")) == ["recommendations"]
    by_surface = after.pop("by_surface")
    assert after == before
    assert after["overall"]["ctr"] == pytest.approx(0.5)
    assert {
        name: (row["n_impressions"], row["n_clicks"], row["ctr"]) for name, row in by_surface.items()
    } == {"recommendations": (2, 1, 0.5), "popular": (3, 1, pytest.approx(1 / 3)), "similar": (1, 0, 0.0)}
    assert by_surface["popular"]["n_conversions_click"] == 1


def test_evaluate_tracking_reports_surfaces_without_recommendation_impressions() -> None:
    report = evaluate_tracking(
        track_rows=_surface_track("a", "ipa", "latest", clicked=True), conversions=pd.DataFrame()
    )
    assert report.overall.n_impressions == 0
    assert {name: row.n_impressions for name, row in report.by_surface.items()} == {
        "latest": 1,
        "recommendations": 0,
    }


def test_score_previous_run_replay_ignores_other_surfaces(tmp_path) -> None:
    from cicerone.config.settings import ExperimentSettings, VariantSettings
    from cicerone.job_eval import score_previous_run
    from cicerone.track.normalize import normalize_track
    from cicerone.track.store import TrackStore

    output = local_output(tmp_path)
    stamp = f"{RECENT_DAY}T03:00:00+00:00"
    listed = {"user_id": "alice", "item_id": "ipa", "rank": 1, "variant": "control"}
    recs = pd.DataFrame([{**listed, "score": 1.0, "source": "personalized"}])
    recs.to_parquet(tmp_path / "recommendations.parquet", index=False)
    store = TrackStore(output)
    settings = make_settings(
        track={"enabled": True},
        eval={"enabled": True},
        output=output,
        experiment=ExperimentSettings(
            enabled=True,
            id="exp-1",
            variants=(
                VariantSettings(name="control", traffic=0.5),
                VariantSettings(name="treatment", traffic=0.5),
            ),
        ),
    )
    purchase = {"event_type": "purchase", "occurred_at": f"{RECENT_DAY}T12:00:00Z"}
    events = pd.DataFrame(
        [{"user_id": "alice", "item_id": item, **purchase} for item in ("ipa", "stout")]
        + [{"user_id": "bob", "item_id": "stout", **purchase}]
    )

    def _impression(**fields: object) -> dict:
        row = {**listed, "kind": "impression", "experiment_id": "exp-1", "generated_at": stamp}
        return normalize_track({**row, "occurred_at": f"{RECENT_DAY}T04:00:00Z", **fields}).as_row()

    store.append_accepted_rows([_impression()])
    _, before = score_previous_run(settings, events, {"generated_at": stamp})
    store.append_accepted_rows(
        [
            _impression(item_id="stout", rank=2, surface="popular"),
            _impression(user_id="bob", item_id="stout", surface="popular", variant="treatment"),
        ]
    )
    track, after = score_previous_run(settings, events, {"generated_at": stamp})
    assert track is not None and track["by_surface"]["popular"]["n_impressions"] == 2
    assert before is not None
    assert after == before
