from __future__ import annotations

import json
import re

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from support.dates import RECENT_DAY
from support.fakes import FakeManifest, raising
from support.settings import local_output, make_settings, sqlite_output
from support.system_spec import dashboard_users

from cicerone.dashboard import ROBOTS_TAG, create_app
from cicerone.dashboard_quality import EvalReport, _parse_report
from cicerone.evaluation.metrics import SliceMetrics
from cicerone.evaluation.served import ServedEvalReport
from cicerone.evaluation.tracking import TrackEvalReport
from cicerone.http_security import CSRF_COOKIE
from cicerone.track.store import TrackStore


def _manifest(history: list[dict]) -> FakeManifest:
    return FakeManifest(history[0] if history else None, history)


def _slice(n_impressions: int, n_clicks: int) -> dict[str, float]:
    return SliceMetrics(
        n_impressions, n_clicks, 0, 0, n_clicks / n_impressions if n_impressions else 0.0, 0.0, 0.0, 1
    ).as_dict()


def _track(ctr: float, cvr_click: float) -> dict[str, object]:
    """A stored track section with these rates."""
    return TrackEvalReport(SliceMetrics(200, 20, 1, 0, ctr, cvr_click, 0.0, 20)).as_dict()


def _served(
    metrics: dict[str, float], *, generated_at: str | None = None, by_source=None
) -> dict[str, object]:
    """A stored replay section with these metrics."""
    return ServedEvalReport(3, 1, metrics, by_source or {}, generated_at).as_dict()


def _settings(tmp_path, **overrides):
    return make_settings(
        **{
            "dashboard_enabled": True,
            "output": local_output(tmp_path),
            "input": local_output(tmp_path),
            **overrides,
        }
    )


_QUALITY_CURRENT = re.compile(
    r'<a\b[^>]*href="/dashboard/quality"[^>]*aria-current="page"[^>]*>\s*Quality',
    re.DOTALL,
)


def _assert_quality_chrome(response) -> None:
    assert response.status_code == 200
    assert "<title>Quality · Cicerone dashboard</title>" in response.text
    assert _QUALITY_CURRENT.search(response.text)
    assert 'href="/dashboard"' in response.text
    assert 'href="/dashboard/experiments"' in response.text
    assert 'href="/dashboard/config"' in response.text
    assert 'aria-label="Main"' in response.text
    assert 'name="robots"' in response.text
    assert f'content="{ROBOTS_TAG}"' in response.text
    assert CSRF_COOKIE in response.cookies


def test_quality_page_empty_when_track_off(tmp_path):
    app = create_app(_settings(tmp_path), FakeManifest(None), dashboard_users("alice", "s3cret"))
    response = TestClient(app).get("/dashboard/quality", auth=("alice", "s3cret"))
    _assert_quality_chrome(response)
    assert "[track]" in response.text
    assert "/track" in response.text
    assert 'aria-labelledby="quality-track-heading"' in response.text


def test_quality_page_requires_auth(tmp_path):
    app = create_app(_settings(tmp_path), FakeManifest(None), dashboard_users("alice", "s3cret"))
    assert TestClient(app).get("/dashboard/quality").status_code == 401


def test_quality_page_shows_stored_metrics(tmp_path):
    settings = _settings(tmp_path, track={"enabled": True})
    TrackStore(settings.output).write_eval(
        {
            "generated_at": "2026-09-04T12:00:00+00:00",
            "track_eval": {
                "overall": {
                    "n_impressions": 10,
                    "n_clicks": 2,
                    "n_conversions_click": 1,
                    "n_conversions_view": 1,
                    "ctr": 0.2,
                    "cvr_click": 0.1,
                    "cvr_view": 0.1,
                    "n_users": 4,
                },
                "by_rank": {
                    "1": {
                        "n_impressions": 5,
                        "n_clicks": 2,
                        "n_conversions_click": 1,
                        "n_conversions_view": 1,
                        "ctr": 0.4,
                        "cvr_click": 0.2,
                        "cvr_view": 0.2,
                        "n_users": 4,
                    }
                },
                "by_source": {},
                "by_variant": {},
            },
        }
    )
    app = create_app(settings, FakeManifest(None), dashboard_users("alice", "s3cret"))
    response = TestClient(app).get("/dashboard/quality", auth=("alice", "s3cret"))
    _assert_quality_chrome(response)
    assert "Impressions" in response.text
    assert ">10<" in response.text
    assert "By rank" in response.text
    assert "20.00%" in response.text
    assert "CTR and conversion by rank" in response.text
    assert ">Clicks<" in response.text
    assert "2026-09-04T12:00:00+00:00" in response.text
    assert "As of" in response.text


def test_quality_page_live_metrics_from_track_rows(tmp_path):
    from cicerone.track.normalize import normalize_track

    settings = _settings(tmp_path, track={"enabled": True})
    TrackStore(settings.output).append_accepted_rows(
        [
            normalize_track(
                {
                    "kind": "impression",
                    "user_id": "u1",
                    "item_id": "i1",
                    "rank": 1,
                    "occurred_at": f"{RECENT_DAY}T12:00:00Z",
                    "event_id": "imp-1",
                }
            ).as_row()
        ]
    )
    app = create_app(settings, FakeManifest(None), dashboard_users("alice", "s3cret"))
    response = TestClient(app).get("/dashboard/quality", auth=("alice", "s3cret"))
    assert response.status_code == 200
    assert "Impressions" in response.text
    assert ">1<" in response.text
    assert "Live from the track store." in response.text


def test_quality_live_label_when_stored_eval_lacks_track_eval(tmp_path):
    from cicerone.dashboard_quality import quality_context
    from cicerone.track.normalize import normalize_track

    settings = _settings(tmp_path, track={"enabled": True})
    store = TrackStore(settings.output)
    store.write_eval(
        {
            "generated_at": "2026-09-04T12:00:00+00:00",
            "served_eval": _served({"HitRate@10": 0.1}, generated_at="2026-09-01T00:00:00+00:00"),
        }
    )
    store.append_accepted_rows(
        [
            normalize_track(
                {
                    "kind": "impression",
                    "user_id": "u1",
                    "item_id": "i1",
                    "rank": 1,
                    "occurred_at": f"{RECENT_DAY}T12:00:00Z",
                    "event_id": "imp-live-fallback",
                }
            ).as_row()
        ]
    )
    context = quality_context(settings)
    assert context["track_live"] is True
    assert context["track_as_of"] is None
    assert context["track_eval"].overall.n_impressions == 1
    app = create_app(settings, FakeManifest(None), dashboard_users("alice", "s3cret"))
    response = TestClient(app).get("/dashboard/quality", auth=("alice", "s3cret"))
    _assert_quality_chrome(response)
    assert "Live from the track store." in response.text
    assert "As of" not in response.text
    assert "2026-09-04T12:00:00+00:00" not in response.text
    assert "Lists from" in response.text


def test_quality_context_propagates_unexpected_eval_errors(tmp_path, monkeypatch):
    from cicerone.dashboard_quality import quality_context
    from cicerone.track.normalize import normalize_track

    settings = _settings(tmp_path, track={"enabled": True})
    TrackStore(settings.output).append_accepted_rows(
        [
            normalize_track(
                {
                    "kind": "impression",
                    "user_id": "u1",
                    "item_id": "i1",
                    "rank": 1,
                    "occurred_at": f"{RECENT_DAY}T12:00:00Z",
                }
            ).as_row()
        ]
    )

    class Boom(Exception):
        pass

    monkeypatch.setattr(
        "cicerone.dashboard_quality.evaluate_tracking",
        lambda *args, **kwargs: (_ for _ in ()).throw(Boom("bug")),
    )
    with pytest.raises(Boom, match="bug"):
        quality_context(settings)


def test_quality_live_eval_error_falls_back_to_empty(tmp_path, monkeypatch):
    from cicerone.dashboard_quality import quality_context
    from cicerone.track.normalize import normalize_track

    settings = _settings(tmp_path, track={"enabled": True})
    TrackStore(settings.output).append_accepted_rows(
        [
            normalize_track(
                {
                    "kind": "impression",
                    "user_id": "u1",
                    "item_id": "i1",
                    "rank": 1,
                    "occurred_at": f"{RECENT_DAY}T12:00:00Z",
                }
            ).as_row()
        ]
    )
    failing_eval = raising(ValueError("eval failed"))
    monkeypatch.setattr("cicerone.dashboard_quality.evaluate_tracking", failing_eval)
    context = quality_context(settings)
    assert failing_eval.calls == 1
    assert context["empty_track"] is True
    assert context["track_eval"] is None


def test_quality_live_eval_read_rows_error(tmp_path, monkeypatch):
    from cicerone.dashboard_quality import quality_context

    settings = _settings(tmp_path, track={"enabled": True})
    monkeypatch.setattr(
        "cicerone.track.store.TrackStore.read_rows",
        lambda self, **_kwargs: (_ for _ in ()).throw(OSError("rows")),
    )
    context = quality_context(settings)
    assert context["empty_track"] is True
    assert context["track_eval"] is None


def test_quality_live_eval_pushes_conversion_event_types(tmp_path, monkeypatch):
    from cicerone.dashboard_quality import quality_context
    from cicerone.evaluation.tracking import DEFAULT_CONVERSION_TYPE
    from cicerone.track.normalize import normalize_track

    settings = _settings(tmp_path, track={"enabled": True})
    TrackStore(settings.output).append_accepted_rows(
        [
            normalize_track(
                {
                    "kind": "impression",
                    "user_id": "u1",
                    "item_id": "i1",
                    "rank": 1,
                    "occurred_at": f"{RECENT_DAY}T12:00:00Z",
                    "event_id": "imp-types",
                }
            ).as_row()
        ]
    )
    seen: dict[str, object] = {}

    def _load_events(_settings, *, event_types=None, since=None):
        del since
        seen["event_types"] = event_types
        return pd.DataFrame(columns=["user_id", "item_id", "event_type", "quantity", "occurred_at"])

    monkeypatch.setattr("cicerone.dashboard_quality.load_metric_events", _load_events)
    quality_context(settings)
    assert seen["event_types"] == (DEFAULT_CONVERSION_TYPE,)


def test_quality_live_eval_conversion_load_error_still_scores(tmp_path, monkeypatch):
    from cicerone.dashboard_quality import quality_context
    from cicerone.track.normalize import normalize_track

    settings = _settings(tmp_path, track={"enabled": True})
    TrackStore(settings.output).append_accepted_rows(
        [
            normalize_track(
                {
                    "kind": "impression",
                    "user_id": "u1",
                    "item_id": "i1",
                    "rank": 1,
                    "occurred_at": f"{RECENT_DAY}T12:00:00Z",
                    "event_id": "imp-live",
                }
            ).as_row()
        ]
    )
    monkeypatch.setattr(
        "cicerone.dashboard_quality.load_metric_events",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("events")),
    )
    context = quality_context(settings)
    assert context["empty_track"] is False
    assert context["track_eval"].overall.n_impressions == 1


def test_quality_page_shows_stored_served_eval(tmp_path):
    settings = _settings(tmp_path, track={"enabled": True}, eval={"enabled": True})
    TrackStore(settings.output).write_eval(
        {
            "track_eval": {
                "overall": {
                    "n_impressions": 8,
                    "n_clicks": 2,
                    "n_conversions_click": 1,
                    "n_conversions_view": 1,
                    "ctr": 0.25,
                    "cvr_click": 0.125,
                    "cvr_view": 0.125,
                    "n_users": 3,
                },
                "by_rank": {},
                "by_source": {
                    "personalized": {
                        "n_impressions": 8,
                        "n_clicks": 2,
                        "n_conversions_click": 1,
                        "n_conversions_view": 1,
                        "ctr": 0.25,
                        "cvr_click": 0.125,
                        "cvr_view": 0.125,
                        "n_users": 3,
                    }
                },
                "by_variant": {
                    "control": {
                        "n_impressions": 8,
                        "n_clicks": 2,
                        "n_conversions_click": 1,
                        "n_conversions_view": 1,
                        "ctr": 0.25,
                        "cvr_click": 0.125,
                        "cvr_view": 0.125,
                        "n_users": 3,
                    }
                },
            },
            "served_eval": {
                "n_users": 3,
                "n_users_with_events": 1,
                "generated_at": "2026-08-28T03:00:00+00:00",
                "metrics": {"HitRate@10": 0.5, "NDCG@10": 0.4},
                "by_source": {"personalized": {"HitRate@10": 0.5}},
            },
        }
    )
    app = create_app(settings, FakeManifest(None), dashboard_users("alice", "s3cret"))
    response = TestClient(app).get("/dashboard/quality", auth=("alice", "s3cret"))
    _assert_quality_chrome(response)
    assert "By source" in response.text
    assert "By variant" in response.text
    assert "Production replay" in response.text
    assert "HitRate@10" in response.text
    assert "CTR and conversion by source" in response.text
    assert "CTR and conversion by variant" in response.text
    assert "Production replay ranking metrics" in response.text
    assert "Production replay hit rate by source" in response.text
    assert 'aria-labelledby="quality-replay-heading"' in response.text
    assert ">HitRate@10<" in response.text
    assert "name=0.5000" not in response.text


def test_quality_as_of_falls_back_to_served_eval(tmp_path):
    from cicerone.dashboard_quality import quality_context

    settings = _settings(tmp_path, track={"enabled": True})
    TrackStore(settings.output).write_eval(
        {
            "track_eval": {
                "overall": {
                    "n_impressions": 2,
                    "n_clicks": 1,
                    "n_conversions_click": 0,
                    "n_conversions_view": 0,
                    "ctr": 0.5,
                    "cvr_click": 0.0,
                    "cvr_view": 0.0,
                    "n_users": 1,
                }
            },
            "served_eval": _served({"HitRate@10": 0.1}, generated_at="2026-09-01T00:00:00+00:00"),
        }
    )
    context = quality_context(settings)
    assert context["track_as_of"] == "2026-09-01T00:00:00+00:00"
    assert context["replay_metric_names"] == []
    assert context["ranking_metrics"] == {"HitRate@10": 0.1}
    assert context["catalog_metrics"] == {}
    assert context["diversity_metrics"] == {}


def test_source_metric_names_read_by_source_keys_only():
    from cicerone.dashboard_quality import _source_metric_names

    assert _source_metric_names(None) == []
    report = _parse_report({"served_eval": _served({"NDCG@10": 0.2}, by_source={"a": {"Recall@10": 0.1}})})
    assert _source_metric_names(report.served_eval) == ["Recall@10"]


def test_quality_eval_enabled_empty_replay_copy(tmp_path):
    settings = _settings(tmp_path, eval={"enabled": True})
    app = create_app(settings, FakeManifest(None), dashboard_users("alice", "s3cret"))
    response = TestClient(app).get("/dashboard/quality", auth=("alice", "s3cret"))
    assert "Production replay is on" in response.text


def test_quality_context_propagates_unexpected_read_errors(tmp_path, monkeypatch):
    from cicerone.dashboard_quality import quality_context

    settings = _settings(tmp_path, track={"enabled": True})

    class Boom(Exception):
        pass

    def _boom(self):
        raise Boom("bug")

    monkeypatch.setattr("cicerone.track.store.TrackStore.read_eval", _boom)
    with pytest.raises(Boom, match="bug"):
        quality_context(settings)


def test_quality_context_handles_read_errors(tmp_path, monkeypatch):
    from cicerone.dashboard_quality import quality_context

    settings = _settings(tmp_path, track={"enabled": True})

    def _boom(self):
        raise OSError("nope")

    monkeypatch.setattr("cicerone.track.store.TrackStore.read_eval", _boom)
    context = quality_context(settings)
    assert context["error"]
    assert context["empty_track"] is True


def test_quality_context_clears_error_when_live_track_succeeds(tmp_path, monkeypatch):
    from cicerone.dashboard_quality import quality_context
    from cicerone.track.normalize import normalize_track

    settings = _settings(tmp_path, track={"enabled": True})
    TrackStore(settings.output).append_accepted_rows(
        [
            normalize_track(
                {
                    "kind": "impression",
                    "user_id": "u1",
                    "item_id": "i1",
                    "rank": 1,
                    "occurred_at": f"{RECENT_DAY}T12:00:00Z",
                    "event_id": "imp-live",
                }
            ).as_row()
        ]
    )

    def _boom(self):
        raise OSError("nope")

    monkeypatch.setattr("cicerone.track.store.TrackStore.read_eval", _boom)
    context = quality_context(settings)
    assert context["error"] is None
    assert context["track_live"] is True
    assert context["empty_track"] is False


def test_quality_live_eval_with_conversions(tmp_path):
    import pandas as pd

    from cicerone.dashboard_quality import quality_context
    from cicerone.track.normalize import normalize_track

    settings = _settings(tmp_path, track={"enabled": True})
    pd.DataFrame(
        [
            {
                "user_id": "u1",
                "item_id": "i1",
                "event_type": "purchase",
                "quantity": 1,
                "occurred_at": f"{RECENT_DAY}T13:00:00Z",
            }
        ]
    ).to_parquet(tmp_path / "events.parquet", index=False)
    TrackStore(settings.output).append_accepted_rows(
        [
            normalize_track(
                {
                    "kind": "impression",
                    "user_id": "u1",
                    "item_id": "i1",
                    "rank": 1,
                    "occurred_at": f"{RECENT_DAY}T12:00:00Z",
                    "event_id": "imp-conv",
                }
            ).as_row()
        ]
    )
    context = quality_context(settings)
    assert context["track_eval"].overall.n_impressions == 1
    assert context["track_eval"].overall.n_conversions_view == 1


def test_quality_live_eval_joins_history_when_current_recs_missing(tmp_path):
    import pandas as pd

    from cicerone.dashboard_quality import quality_context
    from cicerone.track.normalize import normalize_track

    settings = _settings(tmp_path, track={"enabled": True})
    stamp = f"{RECENT_DAY}T03:00:00+00:00"
    store = TrackStore(settings.output)
    store.append_accepted_rows(
        [
            normalize_track(
                {
                    "kind": "impression",
                    "user_id": "u1",
                    "item_id": "i1",
                    "rank": 1,
                    "occurred_at": f"{RECENT_DAY}T12:00:00Z",
                    "generated_at": stamp,
                    "event_id": "imp-hist",
                }
            ).as_row()
        ]
    )
    store.append_history(
        pd.DataFrame([{"user_id": "u1", "item_id": "i1", "rank": 1, "source": "personalized"}]),
        generated_at=stamp,
    )
    context = quality_context(settings)
    assert context["empty_track"] is False
    assert context["track_eval"].by_source["personalized"].n_impressions == 1


def test_quality_live_eval_concats_history_with_current_recs(tmp_path):
    import pandas as pd

    from cicerone.dashboard_quality import quality_context
    from cicerone.track.normalize import normalize_track

    settings = _settings(tmp_path, track={"enabled": True})
    stamp = f"{RECENT_DAY}T03:00:00+00:00"
    store = TrackStore(settings.output)
    store.append_accepted_rows(
        [
            normalize_track(
                {
                    "kind": "impression",
                    "user_id": "u1",
                    "item_id": "hist-item",
                    "rank": 1,
                    "occurred_at": f"{RECENT_DAY}T12:00:00Z",
                    "generated_at": stamp,
                    "event_id": "imp-hist-concat",
                }
            ).as_row()
        ]
    )
    store.append_history(
        pd.DataFrame([{"user_id": "u1", "item_id": "hist-item", "rank": 1, "source": "personalized"}]),
        generated_at=stamp,
    )
    pd.DataFrame([{"user_id": "u2", "item_id": "live-item", "rank": 1, "source": "popular"}]).to_parquet(
        tmp_path / "recommendations.parquet", index=False
    )
    context = quality_context(settings)
    assert context["empty_track"] is False
    assert context["track_eval"].by_source["personalized"].n_impressions == 1


def test_quality_live_eval_loads_recommendations_for_tracked_users(tmp_path, monkeypatch):
    from cicerone.dashboard_quality import quality_context
    from cicerone.track.normalize import normalize_track

    seen: dict[str, list[str]] = {}

    def _load(_output, user_ids):
        seen["ids"] = list(user_ids)
        return pd.DataFrame(
            [
                {
                    "user_id": "u1",
                    "item_id": "i1",
                    "rank": 1,
                    "score": 1.0,
                    "source": "popular",
                    "note": "unused",
                }
            ]
        )

    monkeypatch.setattr("cicerone.dashboard_quality.load_recommendations_for_users", _load)
    settings = _settings(tmp_path, track={"enabled": True})
    TrackStore(settings.output).append_accepted_rows(
        [
            normalize_track(
                {
                    "kind": "impression",
                    "user_id": "u1",
                    "item_id": "i1",
                    "rank": 1,
                    "occurred_at": f"{RECENT_DAY}T12:00:00Z",
                    "generated_at": f"{RECENT_DAY}T03:00:00+00:00",
                    "event_id": "imp-window",
                }
            ).as_row(),
            normalize_track(
                {
                    "kind": "impression",
                    "user_id": "u1",
                    "item_id": "i1",
                    "rank": 1,
                    "occurred_at": f"{RECENT_DAY}T12:05:00Z",
                    "generated_at": f"{RECENT_DAY}T03:00:00+00:00",
                    "event_id": "imp-window-2",
                }
            ).as_row(),
        ]
    )
    context = quality_context(settings)
    assert seen["ids"] == ["u1"]
    assert context["track_eval"].by_source["popular"].n_impressions == 2


def test_quality_live_eval_history_error_keeps_current_recs(tmp_path, monkeypatch):
    import pandas as pd

    from cicerone.dashboard_quality import quality_context
    from cicerone.track.normalize import normalize_track

    settings = _settings(tmp_path, track={"enabled": True})
    TrackStore(settings.output).append_accepted_rows(
        [
            normalize_track(
                {
                    "kind": "impression",
                    "user_id": "u1",
                    "item_id": "i1",
                    "rank": 1,
                    "occurred_at": f"{RECENT_DAY}T12:00:00Z",
                    "generated_at": f"{RECENT_DAY}T03:00:00+00:00",
                    "event_id": "imp-keep-recs",
                }
            ).as_row()
        ]
    )
    pd.DataFrame(
        [{"user_id": "u1", "item_id": "i1", "rank": 1, "score": 1.0, "source": "popular"}]
    ).to_parquet(tmp_path / "recommendations.parquet", index=False)
    monkeypatch.setattr(
        "cicerone.track.store.TrackStore.read_history",
        lambda self, **_kwargs: (_ for _ in ()).throw(OSError("history")),
    )
    context = quality_context(settings)
    assert context["empty_track"] is False
    assert context["track_eval"].by_source["popular"].n_impressions == 1


def test_quality_context_no_impressions_malformed_overall(tmp_path):
    from cicerone.dashboard_quality import quality_context

    settings = _settings(tmp_path, track={"enabled": True})
    TrackStore(settings.output).write_eval({"track_eval": {"overall": "nope"}})
    context = quality_context(settings)
    assert context["empty_track"] is True


def test_quality_page_splits_catalog_metrics(tmp_path):
    settings = _settings(tmp_path, track={"enabled": True}, eval={"enabled": True})
    TrackStore(settings.output).write_eval(
        {
            "served_eval": {
                "n_users": 3,
                "n_users_with_events": 1,
                "generated_at": "2026-08-28T03:00:00+00:00",
                "metrics": {
                    "HitRate@10": 0.5,
                    "NDCG@10": 0.4,
                    "CatalogCoverage@10": 0.2,
                    "MeanInvUserFreq@10": 3.1,
                    "AvgRecPopularity@10": 12.0,
                },
                "by_source": {"personalized": {"HitRate@10": 0.5}},
            }
        }
    )
    app = create_app(settings, FakeManifest(None), dashboard_users("alice", "s3cret"))
    response = TestClient(app).get("/dashboard/quality", auth=("alice", "s3cret"))
    assert response.status_code == 200
    assert "Catalog" in response.text
    assert "Production replay catalog metrics" in response.text
    assert "Coverage is the share of the catalog in lists." in response.text
    assert "CatalogCoverage@10" in response.text
    html = response.text
    source_caption = html.split("Production replay hit rate by source", 1)[1]
    assert "HitRate@10" in source_caption
    assert "NDCG@10" not in source_caption.split("</tr>", 1)[0]


def test_quality_page_shows_previous_run_delta(tmp_path):
    from cicerone.dashboard_quality import quality_context

    settings = _settings(tmp_path, track={"enabled": True}, eval={"enabled": True})
    current = _track(0.2, 0.05)
    previous = _track(0.1, 0.02)
    TrackStore(settings.output).write_eval(
        {
            "generated_at": "2026-09-07T12:00:00+00:00",
            "track_eval": current,
            "served_eval": _served({"NDCG@10": 0.4, "CatalogCoverage@10": 0.25}),
        }
    )
    history = [
        {
            "status": "success",
            "triggered_by": "cron",
            "generated_at": "2026-09-08T12:00:00+00:00",
            "track_eval": current,
            "served_eval": _served({"NDCG@10": 0.4, "CatalogCoverage@10": 0.25}),
        },
        {
            "status": "success",
            "triggered_by": "cron",
            "generated_at": "2026-09-07T12:00:00+00:00",
            "track_eval": previous,
            "served_eval": _served({"NDCG@10": 0.3, "CatalogCoverage@10": 0.2}),
        },
        {
            "status": "success",
            "triggered_by": "incremental",
            "generated_at": "2026-09-07T18:00:00+00:00",
            "track_eval": previous,
        },
    ]
    context = quality_context(settings, _manifest(history))
    assert context["quality_deltas"]["ctr"] == "+10.00 pp"
    assert context["quality_deltas"]["cvr_click"] == "+3.00 pp"
    assert context["quality_deltas"]["ndcg"] == "+0.1000"
    assert context["quality_deltas"]["coverage"] == "+0.0500"
    assert len(context["quality_history"]) == 2
    app = create_app(settings, _manifest(history), dashboard_users("alice", "s3cret"))
    response = TestClient(app).get("/dashboard/quality", auth=("alice", "s3cret"))
    assert "+10.00 pp" in response.text
    assert "Recent quality" in response.text
    for score in ("0.4000", "0.3000"):
        assert re.search(rf"{score} <span[^>]*>NDCG@10</span>", response.text)
    assert "2026-09-07T12:00:00+00:00" in response.text
    assert "Only the latest run is available" not in response.text


def test_quality_deltas_live_track_skips_latest_replay_row():
    from cicerone.dashboard_quality import _quality_deltas

    stored_served = _served({"NDCG@10": 0.4, "CatalogCoverage@10": 0.25})
    latest = _parse_report({"track_eval": _track(0.1, 0.02), "served_eval": stored_served})
    previous = _parse_report(
        {
            "track_eval": _track(0.05, 0.01),
            "served_eval": _served({"NDCG@10": 0.3, "CatalogCoverage@10": 0.2}),
        }
    )
    live = _parse_report({"track_eval": _track(0.2, 0.05), "served_eval": stored_served})
    deltas = _quality_deltas(live, [latest, previous], track_live=True)
    assert deltas["ctr"] == "+10.00 pp"
    assert deltas["cvr_click"] == "+3.00 pp"
    assert deltas["ndcg"] == "+0.1000"
    assert deltas["coverage"] == "+0.0500"
    single = _quality_deltas(live, [latest], track_live=True)
    assert single["ctr"] == "+10.00 pp"
    assert single["ndcg"] == "—"
    assert single["coverage"] == "—"


def test_quality_deltas_skip_newer_manifest_when_report_lags():
    from cicerone.dashboard_quality import _quality_deltas

    def run(day: int, ctr: float, cvr_click: float, served: dict[str, object]) -> EvalReport:
        return _parse_report(
            {
                "generated_at": f"2026-09-0{day}T12:00:00+00:00",
                "track_eval": _track(ctr, cvr_click),
                "served_eval": served,
            }
        )

    current_served = _served(
        {"NDCG@10": 0.4, "CatalogCoverage@10": 0.25}, generated_at="2026-09-07T12:00:00+00:00"
    )
    newer = _served({"NDCG@10": 0.5, "CatalogCoverage@10": 0.3}, generated_at="2026-09-08T12:00:00+00:00")
    previous = _served({"NDCG@10": 0.3, "CatalogCoverage@10": 0.2}, generated_at="2026-09-06T12:00:00+00:00")
    deltas = _quality_deltas(
        run(7, 0.2, 0.05, current_served),
        [run(9, 0.3, 0.06, newer), run(8, 0.2, 0.05, current_served), run(7, 0.1, 0.02, previous)],
        track_live=False,
    )
    assert deltas["ndcg"] == "+0.1000"
    assert deltas["coverage"] == "+0.0500"
    assert deltas["ctr"] == "+10.00 pp"
    assert deltas["cvr_click"] == "+3.00 pp"


def test_quality_context_stale_report_skips_newer_manifest(tmp_path):
    from cicerone.dashboard_quality import quality_context

    settings = _settings(tmp_path, track={"enabled": True}, eval={"enabled": True})
    current_served = _served(
        {"NDCG@10": 0.4, "CatalogCoverage@10": 0.25}, generated_at="2026-09-07T12:00:00+00:00"
    )
    TrackStore(settings.output).write_eval(
        {
            "generated_at": "2026-09-07T12:00:00+00:00",
            "track_eval": _track(0.2, 0.05),
            "served_eval": current_served,
        }
    )
    history = [
        {
            "status": "success",
            "triggered_by": "cron",
            "generated_at": "2026-09-09T12:00:00+00:00",
            "track_eval": _track(0.3, 0.06),
            "served_eval": _served(
                {"NDCG@10": 0.5, "CatalogCoverage@10": 0.3}, generated_at="2026-09-08T12:00:00+00:00"
            ),
        },
        {
            "status": "success",
            "triggered_by": "cron",
            "generated_at": "2026-09-08T12:00:00+00:00",
            "track_eval": _track(0.2, 0.05),
            "served_eval": current_served,
        },
        {
            "status": "success",
            "triggered_by": "cron",
            "generated_at": "2026-09-07T12:00:00+00:00",
            "track_eval": _track(0.1, 0.02),
            "served_eval": _served(
                {"NDCG@10": 0.3, "CatalogCoverage@10": 0.2}, generated_at="2026-09-06T12:00:00+00:00"
            ),
        },
    ]
    context = quality_context(settings, _manifest(history))
    assert context["quality_deltas"]["ndcg"] == "+0.1000"
    assert context["quality_deltas"]["coverage"] == "+0.0500"
    assert context["quality_deltas"]["ctr"] == "+10.00 pp"


def test_quality_live_track_replay_delta_skips_current_manifest(tmp_path):
    from cicerone.dashboard_quality import quality_context
    from cicerone.track.normalize import normalize_track

    settings = _settings(tmp_path, track={"enabled": True}, eval={"enabled": True})
    stored_served = _served({"NDCG@10": 0.4, "CatalogCoverage@10": 0.25})
    store = TrackStore(settings.output)
    store.write_eval({"served_eval": stored_served})
    store.append_accepted_rows(
        [
            normalize_track(
                {
                    "kind": "impression",
                    "user_id": "u1",
                    "item_id": "i1",
                    "rank": 1,
                    "occurred_at": f"{RECENT_DAY}T12:00:00Z",
                    "event_id": "imp-live-delta",
                }
            ).as_row()
        ]
    )
    history = [
        {
            "status": "success",
            "triggered_by": "cron",
            "generated_at": "2026-09-08T12:00:00+00:00",
            "track_eval": _track(0.2, 0.05),
            "served_eval": stored_served,
        },
        {
            "status": "success",
            "triggered_by": "cron",
            "generated_at": "2026-09-07T12:00:00+00:00",
            "track_eval": _track(0.1, 0.02),
            "served_eval": _served({"NDCG@10": 0.3, "CatalogCoverage@10": 0.2}),
        },
    ]
    context = quality_context(settings, _manifest(history))
    assert context["track_live"] is True
    assert context["quality_deltas"]["ndcg"] == "+0.1000"
    assert context["quality_deltas"]["coverage"] == "+0.0500"
    assert context["quality_deltas"]["ndcg"] != "+0.0000"


def test_quality_catalog_delta_requires_matching_cutoff():
    from cicerone.dashboard_quality import _quality_deltas

    runs = [
        _parse_report({"served_eval": _served(metrics)})
        for metrics in (
            {"NDCG@10": 0.4, "CatalogCoverage@10": 0.3, "MeanInvUserFreq@10": 2.0},
            {"NDCG@5": 0.2, "CatalogCoverage@5": 0.1, "MeanInvUserFreq@5": 1.0},
        )
    ]
    deltas = _quality_deltas(runs[0], runs, track_live=False)
    assert deltas["ndcg"] == "—"
    assert deltas["coverage"] == "—"
    assert deltas["miuf"] == "—"
    assert deltas["coverage_name"] == "CatalogCoverage@10"
    assert deltas["ndcg_name"] == "NDCG@10"


def test_quality_page_catalog_delta_only_on_selected_cutoff(tmp_path):
    settings = _settings(tmp_path, track={"enabled": True}, eval={"enabled": True})
    TrackStore(settings.output).write_eval(
        {
            "track_eval": {
                "overall": {
                    "n_impressions": 10,
                    "n_clicks": 2,
                    "n_conversions_click": 0,
                    "n_conversions_view": 0,
                    "ctr": 0.2,
                    "cvr_click": 0.0,
                    "cvr_view": 0.0,
                    "n_users": 2,
                }
            },
            "served_eval": _served(
                {
                    "NDCG@5": 0.2,
                    "NDCG@10": 0.4,
                    "CatalogCoverage@5": 0.15,
                    "CatalogCoverage@10": 0.25,
                    "MeanInvUserFreq@5": 1.5,
                    "MeanInvUserFreq@10": 2.0,
                    "AvgRecPopularity@5": 8.0,
                    "AvgRecPopularity@10": 10.0,
                }
            ),
        }
    )
    history = [
        {
            "status": "success",
            "triggered_by": "cron",
            "generated_at": "2026-09-08T12:00:00+00:00",
            "served_eval": _served(
                {
                    "NDCG@10": 0.4,
                    "CatalogCoverage@10": 0.25,
                    "MeanInvUserFreq@10": 2.0,
                    "AvgRecPopularity@10": 10.0,
                }
            ),
        },
        {
            "status": "success",
            "triggered_by": "cron",
            "generated_at": "2026-09-07T12:00:00+00:00",
            "served_eval": _served(
                {
                    "NDCG@10": 0.3,
                    "CatalogCoverage@10": 0.2,
                    "MeanInvUserFreq@10": 1.5,
                    "AvgRecPopularity@10": 9.0,
                }
            ),
        },
    ]
    app = create_app(settings, _manifest(history), dashboard_users("alice", "s3cret"))
    response = TestClient(app).get("/dashboard/quality", auth=("alice", "s3cret"))
    catalog = response.text.split("Production replay catalog metrics", 1)[1]
    coverage_five = catalog.split("CatalogCoverage@5", 1)[1].split("</tr>", 1)[0]
    coverage_ten = catalog.split("CatalogCoverage@10", 1)[1].split("</tr>", 1)[0]
    assert "+0.0500" not in coverage_five
    assert "—" in coverage_five
    assert "+0.0500" in coverage_ten
    ranking = response.text.split("Production replay ranking metrics", 1)[1]
    ndcg_five = ranking.split("NDCG@5", 1)[1].split("</tr>", 1)[0]
    ndcg_ten = ranking.split("NDCG@10", 1)[1].split("</tr>", 1)[0]
    assert "+0.1000" not in ndcg_five
    assert "+0.1000" in ndcg_ten


def test_quality_history_single_run_footnote(tmp_path):
    settings = _settings(tmp_path, track={"enabled": True})
    TrackStore(settings.output).write_eval(
        {
            "track_eval": {
                "overall": {
                    "n_impressions": 10,
                    "n_clicks": 1,
                    "n_conversions_click": 0,
                    "n_conversions_view": 0,
                    "ctr": 0.1,
                    "cvr_click": 0.0,
                    "cvr_view": 0.0,
                    "n_users": 2,
                }
            }
        }
    )
    history = [
        {
            "status": "success",
            "triggered_by": "cron",
            "generated_at": "2026-09-08T12:00:00+00:00",
            "track_eval": _track(0.1, 0.0),
        }
    ]
    app = create_app(settings, _manifest(history), dashboard_users("alice", "s3cret"))
    response = TestClient(app).get("/dashboard/quality", auth=("alice", "s3cret"))
    assert "Recent quality" in response.text
    assert "Only the latest run is available" in response.text


def test_quality_history_single_footnote_skips_db_output(tmp_path):
    from cicerone.dashboard_quality import quality_context

    db_output = sqlite_output(tmp_path / "quality.db")
    settings = _settings(tmp_path, track={"enabled": True}, output=db_output, input=db_output)
    history = [
        {
            "status": "success",
            "triggered_by": "cron",
            "generated_at": "2026-09-08T12:00:00+00:00",
            "track_eval": _track(0.1, 0.0),
        }
    ]
    context = quality_context(settings, _manifest(history))
    assert len(context["quality_history"]) == 1
    assert context["quality_history_single"] is False
    app = create_app(settings, _manifest(history), dashboard_users("alice", "s3cret"))
    response = TestClient(app).get("/dashboard/quality", auth=("alice", "s3cret"))
    assert "Recent quality" in response.text
    assert "Only the latest run is available" not in response.text


def test_quality_history_single_ignores_filtered_manifests(tmp_path):
    from cicerone.dashboard_quality import quality_context

    settings = _settings(tmp_path, track={"enabled": True})
    TrackStore(settings.output).write_eval(
        {
            "track_eval": {
                "overall": {
                    "n_impressions": 10,
                    "n_clicks": 1,
                    "n_conversions_click": 0,
                    "n_conversions_view": 0,
                    "ctr": 0.1,
                    "cvr_click": 0.0,
                    "cvr_view": 0.0,
                    "n_users": 2,
                }
            }
        }
    )
    evaluable = {
        "status": "success",
        "triggered_by": "cron",
        "generated_at": "2026-09-08T12:00:00+00:00",
        "track_eval": _track(0.1, 0.0),
    }
    incremental = {
        "status": "success",
        "triggered_by": "incremental",
        "generated_at": "2026-09-08T13:00:00+00:00",
        "track_eval": _track(0.2, 0.0),
    }
    failed = {
        "status": "failed",
        "triggered_by": "cron",
        "generated_at": "2026-09-07T12:00:00+00:00",
        "track_eval": _track(0.3, 0.0),
    }
    empty_eval = {
        "status": "success",
        "triggered_by": "cron",
        "generated_at": "2026-09-06T12:00:00+00:00",
    }
    context = quality_context(settings, _manifest([evaluable, incremental, failed, empty_eval]))
    assert context["quality_history_single"] is True
    assert len(context["quality_history"]) == 1
    app = create_app(
        settings, _manifest([evaluable, incremental, failed, empty_eval]), dashboard_users("alice", "s3cret")
    )
    response = TestClient(app).get("/dashboard/quality", auth=("alice", "s3cret"))
    assert "Recent quality" in response.text
    assert "Only the latest run is available" in response.text


def test_quality_history_single_false_when_only_filtered_manifests(tmp_path):
    from cicerone.dashboard_quality import quality_context

    settings = _settings(tmp_path, track={"enabled": True})
    TrackStore(settings.output).write_eval(
        {
            "track_eval": {
                "overall": {
                    "n_impressions": 10,
                    "n_clicks": 1,
                    "n_conversions_click": 0,
                    "n_conversions_view": 0,
                    "ctr": 0.1,
                    "cvr_click": 0.0,
                    "cvr_view": 0.0,
                    "n_users": 2,
                }
            }
        }
    )
    incremental = {
        "status": "success",
        "triggered_by": "incremental",
        "generated_at": "2026-09-08T12:00:00+00:00",
        "track_eval": _track(0.2, 0.0),
    }
    failed = {
        "status": "failed",
        "triggered_by": "cron",
        "generated_at": "2026-09-07T12:00:00+00:00",
        "track_eval": _track(0.3, 0.0),
    }
    for history in ([incremental], [failed]):
        context = quality_context(settings, _manifest(history))
        assert context["quality_history_single"] is False
        assert context["quality_history"] == []
        app = create_app(settings, _manifest(history), dashboard_users("alice", "s3cret"))
        response = TestClient(app).get("/dashboard/quality", auth=("alice", "s3cret"))
        assert "Recent quality" not in response.text
        assert "Only the latest run is available" not in response.text


def test_rank_curve_inverted_note(tmp_path):
    settings = _settings(tmp_path, track={"enabled": True, "min_impressions": 100})
    TrackStore(settings.output).write_eval(
        {
            "track_eval": {
                "overall": {
                    "n_impressions": 200,
                    "n_clicks": 30,
                    "n_conversions_click": 0,
                    "n_conversions_view": 0,
                    "ctr": 0.15,
                    "cvr_click": 0.0,
                    "cvr_view": 0.0,
                    "n_users": 10,
                },
                "by_rank": {
                    "1": {
                        "n_impressions": 100,
                        "n_clicks": 10,
                        "n_conversions_click": 0,
                        "n_conversions_view": 0,
                        "ctr": 0.1,
                        "cvr_click": 0.0,
                        "cvr_view": 0.0,
                        "n_users": 10,
                    },
                    "2": {
                        "n_impressions": 100,
                        "n_clicks": 20,
                        "n_conversions_click": 0,
                        "n_conversions_view": 0,
                        "ctr": 0.2,
                        "cvr_click": 0.0,
                        "cvr_view": 0.0,
                        "n_users": 10,
                    },
                },
            }
        }
    )
    app = create_app(settings, FakeManifest(None), dashboard_users("alice", "s3cret"))
    response = TestClient(app).get("/dashboard/quality", auth=("alice", "s3cret"))
    assert "Rank CTR is not weakly decreasing" in response.text


def test_rank_curve_ignores_sparse_ranks():
    from cicerone.dashboard_quality import _rank_curve_inverted

    by_rank = {"1": _slice(100, 20), "2": _slice(5, 4)}
    track_eval = _parse_report({"track_eval": {"overall": _slice(105, 24), "by_rank": by_rank}}).track_eval
    assert _rank_curve_inverted(track_eval, 100) is False
    assert _rank_curve_inverted(track_eval, 1) is True


def test_quality_page_lists_ranks_in_number_order(tmp_path):
    settings = _settings(tmp_path, track={"enabled": True}, eval={"enabled": True})
    by_rank = {"1": _slice(100, 20), "10": _slice(100, 5), "2": _slice(100, 10)}
    TrackStore(settings.output).write_eval({"track_eval": {"overall": _slice(300, 35), "by_rank": by_rank}})
    page = TestClient(create_app(settings, _manifest([]), dashboard_users("alice", "s3cret"))).get(
        "/dashboard/quality", auth=("alice", "s3cret")
    )
    assert re.findall(r'<th scope="row"[^>]*>(\d+)</th>', page.text) == ["1", "2", "10"]


def test_quality_history_parses_json_strings_and_skips_failures(tmp_path):
    from cicerone.dashboard_quality import quality_context

    served = _served({"NDCG@5": 0.1, "NDCG@10": 0.2, "CatalogCoverage@10": 0.3})
    history = [
        {"status": "failed", "triggered_by": "cron", "track_eval": json.dumps(_track(0.9, 0.0))},
        {
            "status": "success",
            "triggered_by": "cron",
            "generated_at": "2026-09-08T12:00:00+00:00",
            "track_eval": json.dumps(_track(0.2, 0.1)),
            "served_eval": json.dumps(served),
        },
        {"status": "success", "triggered_by": "cron", "track_eval": "", "served_eval": None},
        {"status": "success", "triggered_by": "cron", "track_eval": "{not json"},
    ]
    assert quality_context(_settings(tmp_path), _manifest(history))["quality_history"] == [
        {
            "generated_at": "2026-09-08T12:00:00+00:00",
            "ctr": 0.2,
            "cvr_click": 0.1,
            "ndcg": 0.2,
            "ndcg_name": "NDCG@10",
            "coverage": 0.3,
            "coverage_name": "CatalogCoverage@10",
        }
    ]


def test_a_served_section_with_a_nan_metric_is_still_shown(tmp_path):
    from cicerone.dashboard_quality import quality_context

    section = json.dumps(_served({"NDCG@10": 0.2, "Serendipity@10": float("nan")}))
    history = quality_context(_settings(tmp_path), _manifest([{"status": "success", "served_eval": section}]))
    assert [row["ndcg"] for row in history["quality_history"]] == [0.2]


def test_datetime_stamps_from_a_hand_made_manifest_table_are_compared_with_the_report(tmp_path):
    from cicerone.dashboard_quality import quality_context

    settings = _settings(tmp_path)
    report = {"generated_at": "2026-09-08T11:59:00+00:00", "track_eval": _track(0.2, 0.1)}
    TrackStore(settings.output).write_eval(report)
    runs = [
        {"status": "success", "generated_at": pd.Timestamp(stamp), "track_eval": json.dumps(_track(ctr, 0.1))}
        for stamp, ctr in (("2026-09-08T12:00:00", 0.2), ("2026-09-07T12:00:00", 0.15))
    ]
    context = quality_context(settings, _manifest(runs))
    assert [row["generated_at"] for row in context["quality_history"]] == [
        "2026-09-08T12:00:00+00:00",
        "2026-09-07T12:00:00+00:00",
    ]
    assert context["quality_deltas"]["ctr"] == "+5.00 pp"


def test_rank_curve_orders_ranks_as_numbers():
    from cicerone.dashboard_quality import _rank_curve_inverted

    by_rank = {"10": _slice(100, 5), "1": _slice(100, 20), "2": _slice(100, 10)}
    track_eval = _parse_report({"track_eval": {"overall": _slice(300, 35), "by_rank": by_rank}}).track_eval
    assert _rank_curve_inverted(track_eval, 100) is False


def test_quality_deltas_without_any_timestamp_use_the_run_before_last(tmp_path):
    from cicerone.dashboard_quality import quality_context

    settings = _settings(tmp_path, eval={"enabled": True})
    TrackStore(settings.output).write_eval({"served_eval": _served({"NDCG@10": 0.4}, generated_at="")})
    history = [
        {"status": "success", "generated_at": stamp, "served_eval": _served({"NDCG@10": ndcg})}
        for stamp, ndcg in (("2026-09-08T12:00:00+00:00", 0.35), ("2026-09-07T12:00:00+00:00", 0.3))
    ]
    assert quality_context(settings, _manifest(history))["quality_deltas"]["ndcg"] == "+0.1000"


def test_the_current_run_is_recognized_when_its_timestamps_are_spelled_differently(tmp_path):
    from cicerone.dashboard_quality import quality_context

    settings = _settings(tmp_path, eval={"enabled": True})
    served = _served({"NDCG@10": 0.4}, generated_at="2026-09-07T12:00:00Z")
    TrackStore(settings.output).write_eval({"generated_at": "2026-09-08T12:00:00Z", "served_eval": served})
    history = [
        {
            "status": "success",
            "generated_at": stamp,
            "served_eval": _served({"NDCG@10": ndcg}, generated_at=replayed),
        }
        for stamp, ndcg, replayed in (
            ("2026-09-08T12:00:00+00:00", 0.4, "2026-09-07T12:00:00+00:00"),
            ("2026-09-07T12:00:00+00:00", 0.3, "2026-09-06T12:00:00+00:00"),
        )
    ]
    assert quality_context(settings, _manifest(history))["quality_deltas"]["ndcg"] == "+0.1000"


def test_a_metric_without_a_numeric_cutoff_is_skipped():
    from cicerone.dashboard_quality import _metric_at_largest_k

    report = _parse_report({"served_eval": _served({"NDCG@5": 0.2, "NDCG@10": 0.4, "NDCG@all": 0.9})})
    assert _metric_at_largest_k(report.served_eval, "NDCG") == ("NDCG@10", 0.4)


@pytest.mark.parametrize(("smaller", "largest"), [("0009", "10"), ("10", "1" * 5000)])
def test_cutoffs_are_compared_as_numbers(smaller, largest):
    from cicerone.dashboard_quality import _metric_at_largest_k

    report = _parse_report({"served_eval": _served({f"NDCG@{smaller}": 0.2, f"NDCG@{largest}": 0.4})})
    assert _metric_at_largest_k(report.served_eval, "NDCG") == (f"NDCG@{largest}", 0.4)


def test_an_empty_stored_section_is_logged(tmp_path, caplog):
    from cicerone.dashboard_quality import quality_context

    settings = _settings(tmp_path, eval={"enabled": True})
    TrackStore(settings.output).write_eval({"served_eval": {}})
    assert quality_context(settings)["served_eval"] is None
    assert "Ignoring an unreadable eval section" in caplog.text


def test_split_replay_metrics_separates_diversity():
    from cicerone.dashboard_quality import _split_replay_metrics

    metrics = {"NDCG@10": 0.4, "CatalogCoverage@10": 0.2, "IntraListDiversity@10": 0.5, "Serendipity@10": 0.1}
    report = _parse_report({"served_eval": _served(metrics)})
    ranking, catalog, diversity = _split_replay_metrics(report.served_eval)
    assert ranking == {"NDCG@10": 0.4}
    assert catalog == {"CatalogCoverage@10": 0.2}
    assert diversity == {"IntraListDiversity@10": 0.5, "Serendipity@10": 0.1}


def test_quality_deltas_include_diversity():
    from cicerone.dashboard_quality import _quality_deltas

    current, *runs = [
        _parse_report({"served_eval": _served({"IntraListDiversity@10": ild, "Serendipity@10": serendipity})})
        for ild, serendipity in ((0.4, 0.2), (0.35, 0.1), (0.3, 0.2))
    ]
    deltas = _quality_deltas(current, runs, track_live=False)
    assert deltas["ild"] == "+0.1000"
    assert deltas["serendipity"] == "0.0000"
    assert deltas["ild_name"] == "IntraListDiversity@10"
    assert deltas["serendipity_name"] == "Serendipity@10"


def test_quality_page_shows_diversity_metrics(tmp_path):
    settings = _settings(tmp_path, track={"enabled": True}, eval={"enabled": True})
    TrackStore(settings.output).write_eval(
        {
            "track_eval": {
                "overall": {
                    "n_impressions": 10,
                    "n_clicks": 2,
                    "n_conversions_click": 0,
                    "n_conversions_view": 0,
                    "ctr": 0.2,
                    "cvr_click": 0.0,
                    "cvr_view": 0.0,
                    "n_users": 2,
                }
            },
            "served_eval": _served(
                {
                    "IntraListDiversity@5": 0.2,
                    "IntraListDiversity@10": 0.4,
                    "Serendipity@10": 0.25,
                }
            ),
        }
    )
    history = [
        {
            "status": "success",
            "triggered_by": "cron",
            "generated_at": "2026-09-08T12:00:00+00:00",
            "served_eval": _served({"IntraListDiversity@10": 0.4, "Serendipity@10": 0.25}),
        },
        {
            "status": "success",
            "triggered_by": "cron",
            "generated_at": "2026-09-07T12:00:00+00:00",
            "served_eval": _served({"IntraListDiversity@10": 0.3, "Serendipity@10": 0.15}),
        },
    ]
    app = create_app(settings, _manifest(history), dashboard_users("alice", "s3cret"))
    response = TestClient(app).get("/dashboard/quality", auth=("alice", "s3cret"))
    _assert_quality_chrome(response)
    diversity = response.text.split("Production replay diversity metrics", 1)[1]
    ild_five = diversity.split("IntraListDiversity@5", 1)[1].split("</tr>", 1)[0]
    ild_ten = diversity.split("IntraListDiversity@10", 1)[1].split("</tr>", 1)[0]
    assert "+0.1000" not in ild_five
    assert "+0.1000" in ild_ten
    assert "Serendipity@10" in diversity
    assert "+0.1000" in diversity.split("Serendipity@10", 1)[1].split("</tr>", 1)[0]


@pytest.mark.parametrize("overall", [_slice(4, 1), _slice(0, 0)])
def test_quality_page_shows_ctr_per_surface(tmp_path, overall):
    settings = _settings(tmp_path, track={"enabled": True})
    by_surface = {"popular": _slice(8, 3), "recommendations": overall}
    TrackStore(settings.output).write_eval({"track_eval": {"overall": overall, "by_surface": by_surface}})
    app = create_app(settings, FakeManifest(None), dashboard_users("alice", "s3cret"))
    response = TestClient(app).get("/dashboard/quality", auth=("alice", "s3cret"))
    assert response.status_code == 200
    assert "No impressions yet." not in response.text
    assert "CTR and conversion by surface" in response.text
    row = re.search(r">popular</th>(.*?)</tr>", response.text, re.DOTALL)
    assert row is not None
    assert [cell.strip() for cell in re.findall(r"<td[^>]*>(.*?)</td>", row.group(1))][:2] == ["8", "3"]
    assert "37.5" in row.group(1)
    assert "cover recommendations only" in response.text


def test_quality_page_hides_the_surface_table_for_one_surface(tmp_path):
    settings = _settings(tmp_path, track={"enabled": True})
    only = _slice(4, 1)
    TrackStore(settings.output).write_eval(
        {"track_eval": {"overall": only, "by_surface": {"recommendations": only}}}
    )
    app = create_app(settings, FakeManifest(None), dashboard_users("alice", "s3cret"))
    response = TestClient(app).get("/dashboard/quality", auth=("alice", "s3cret"))
    assert "Impressions" in response.text
    assert "CTR and conversion by surface" not in response.text


def test_quality_live_eval_keeps_sources_apart_from_other_surfaces(tmp_path, monkeypatch):
    from cicerone.dashboard_quality import quality_context
    from cicerone.track.normalize import normalize_track

    settings = _settings(tmp_path, track={"enabled": True})
    store = TrackStore(settings.output)
    stamps = {"personalized": f"{RECENT_DAY}T03:00:00+00:00", "popular": f"{RECENT_DAY}T04:00:00+00:00"}
    for source, stamp in stamps.items():
        recs = pd.DataFrame([{"user_id": "u1", "item_id": "i1", "rank": 1, "score": 1.0, "source": source}])
        store.append_history(recs, generated_at=stamp)
    impression = {
        "kind": "impression",
        "user_id": "u1",
        "item_id": "i1",
        "rank": 1,
        "occurred_at": f"{RECENT_DAY}T12:00:00Z",
    }
    looked_up: list[set[str]] = []

    def _load(_output, user_ids):
        looked_up.append(set(user_ids))
        return pd.DataFrame()

    monkeypatch.setattr("cicerone.dashboard_quality.load_recommendations_for_users", _load)

    def _append(event_id: str, **fields: str) -> None:
        store.append_accepted_rows([normalize_track({**impression, "event_id": event_id, **fields}).as_row()])

    _append("stamped", generated_at=stamps["personalized"])
    _append("unstamped", occurred_at=f"{RECENT_DAY}T12:30:00Z")
    before = quality_context(settings)["track_eval"]
    _append("elsewhere", generated_at=stamps["popular"], surface="popular", user_id="guest")
    _append("same-item", generated_at=stamps["popular"], surface="popular")
    after = quality_context(settings)["track_eval"]
    assert before.by_source["personalized"].n_impressions == 2
    assert after.by_surface.pop("popular").n_impressions == 2
    assert after == before
    assert looked_up == [{"u1"}, {"u1"}]
