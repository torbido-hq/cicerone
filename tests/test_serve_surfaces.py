from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from prometheus_client import generate_latest
from support.fakes import FakeManifest, FakeReader
from support.prometheus_metrics import metric_value
from support.serve import items_df, recs_df, serve_feature_config, serve_settings
from support.settings import local_output

from cicerone.config.constants import DEFAULT_SERVE_MAX_K
from cicerone.io.surfaces_reader import EmptySurfacesReader, SurfacesReader
from cicerone.serve import create_app
from cicerone.track.store import TrackStore


class _Surfaces(SurfacesReader):
    def __init__(self) -> None:
        self.popular = pd.DataFrame(
            [
                {"item_id": "i1", "rank": 1, "score": 10.0, "source": "popular_fallback"},
                {"item_id": "i2", "rank": 2, "score": 4.0, "source": "popular_fallback"},
            ]
        )
        self.latest = pd.DataFrame([{"item_id": "i2", "rank": 1, "score": 2.0, "source": "latest"}])
        self.neighbors = pd.DataFrame(
            [
                {"item_id": "i1", "neighbor_id": "i2", "rank": 1, "score": 0.8},
                {"item_id": "i1", "neighbor_id": "i3", "rank": 2, "score": 0.2},
            ]
        )

    def get_popular(self, k: int) -> pd.DataFrame:
        return self.popular.head(k).reset_index(drop=True)

    def get_latest(self, k: int) -> pd.DataFrame:
        return self.latest.head(k).reset_index(drop=True)

    def get_similar(self, item_id: str, k: int) -> pd.DataFrame:
        rows = self.neighbors[self.neighbors["item_id"] == item_id]
        return rows.head(k).reset_index(drop=True)

    def refresh(self) -> None:
        return


def _app(settings=None, **kwargs):
    return create_app(
        settings or serve_settings(),
        FakeReader(recs_df(), items_df()),
        feature_config=serve_feature_config(),
        surfaces=_Surfaces(),
        **kwargs,
    )


def test_popular_latest_similar_and_session():
    client = TestClient(_app())
    headers = {"Authorization": "Bearer secret"}
    popular = client.get("/popular", headers=headers).json()
    assert [row["item_id"] for row in popular["items"]] == ["i1", "i2"]
    latest = client.get("/latest", headers=headers).json()
    assert [row["item_id"] for row in latest["items"]] == ["i2"]
    similar = client.get("/similar/i1", headers=headers).json()
    assert similar["item_id"] == "i1"
    assert [row["item_id"] for row in similar["items"]] == ["i2"]
    session = client.post("/session/recommendations", json={"items": ["i1"]}, headers=headers).json()
    assert session["fallback"] is False
    assert [row["item_id"] for row in session["items"]] == ["i2"]
    metrics = generate_latest().decode()
    assert metric_value(metrics, "cicerone_recommendations_served_total", {"source": "popular"}) >= 1
    assert metric_value(metrics, "cicerone_recommendations_served_total", {"source": "latest"}) >= 1
    assert metric_value(metrics, "cicerone_recommendations_served_total", {"source": "item_based"}) >= 1


def test_session_falls_back_when_neighbors_are_filtered_out():
    class _OnlyUnavailable(_Surfaces):
        def get_similar(self, item_id: str, k: int) -> pd.DataFrame:
            del item_id, k
            return pd.DataFrame([{"item_id": "i1", "neighbor_id": "i3", "rank": 1, "score": 0.9}])

    app = create_app(
        serve_settings(),
        FakeReader(recs_df(), items_df()),
        feature_config=serve_feature_config(),
        surfaces=_OnlyUnavailable(),
    )
    body = (
        TestClient(app)
        .post(
            "/session/recommendations",
            json={"items": ["i1"]},
            headers={"Authorization": "Bearer secret"},
        )
        .json()
    )
    assert body["fallback"] is True
    assert [row["item_id"] for row in body["items"]] == ["i2"]


def test_session_falls_back_to_popular():
    client = TestClient(_app())
    body = client.post(
        "/session/recommendations",
        json={"items": ["unknown"]},
        headers={"Authorization": "Bearer secret"},
    ).json()
    assert body["fallback"] is True
    assert [row["item_id"] for row in body["items"]] == ["i1", "i2"]


def test_empty_surfaces_return_404():
    app = create_app(serve_settings(), FakeReader(recs_df()), surfaces=EmptySurfacesReader())
    client = TestClient(app)
    headers = {"Authorization": "Bearer secret"}
    assert client.get("/popular", headers=headers).status_code == 404
    assert client.get("/similar/i1", headers=headers).status_code == 404


def test_session_requires_an_item():
    client = TestClient(_app())
    response = client.post(
        "/session/recommendations",
        json={"items": []},
        headers={"Authorization": "Bearer secret"},
    )
    assert response.status_code == 400


def test_session_ignores_events_and_requires_items():
    client = TestClient(_app())
    response = client.post(
        "/session/recommendations",
        json={"events": [{"item_id": "i1"}]},
        headers={"Authorization": "Bearer secret"},
    )
    assert response.status_code == 400


def test_session_overfetches_neighbors_before_filters():
    class _UnavailableFirst(_Surfaces):
        def __init__(self) -> None:
            super().__init__()
            self.neighbors = pd.DataFrame(
                [
                    {"item_id": "i1", "neighbor_id": "i3", "rank": 1, "score": 0.9},
                    {"item_id": "i1", "neighbor_id": "i2", "rank": 2, "score": 0.8},
                ]
            )
            self.requested: list[int] = []

        def get_similar(self, item_id: str, k: int) -> pd.DataFrame:
            self.requested.append(k)
            return super().get_similar(item_id, k)

    surfaces = _UnavailableFirst()
    app = create_app(
        serve_settings(),
        FakeReader(recs_df(), items_df()),
        feature_config=serve_feature_config(),
        surfaces=surfaces,
    )
    body = (
        TestClient(app)
        .post(
            "/session/recommendations",
            json={"items": ["i1"]},
            headers={"Authorization": "Bearer secret"},
        )
        .json()
    )
    assert [row["item_id"] for row in body["items"]] == ["i2"]
    assert surfaces.requested
    assert surfaces.requested[0] >= 5


def test_session_uses_batched_neighbor_lookup():
    class _Batched(_Surfaces):
        def __init__(self) -> None:
            super().__init__()
            self.batches: list[list[str]] = []

        def get_similar_many(self, item_ids: list[str], k: int) -> dict[str, pd.DataFrame]:
            self.batches.append(list(item_ids))
            return {item_id: self.get_similar(item_id, k) for item_id in item_ids}

    surfaces = _Batched()
    app = create_app(
        serve_settings(),
        FakeReader(recs_df(), items_df()),
        feature_config=serve_feature_config(),
        surfaces=surfaces,
    )
    body = (
        TestClient(app)
        .post(
            "/session/recommendations",
            json={"items": ["i1"]},
            headers={"Authorization": "Bearer secret"},
        )
        .json()
    )
    assert [row["item_id"] for row in body["items"]] == ["i2"]
    assert surfaces.batches == [["i1"]]


def test_session_rejects_too_many_items():
    client = TestClient(_app())
    response = client.post(
        "/session/recommendations",
        json={"items": [f"i{n}" for n in range(DEFAULT_SERVE_MAX_K + 1)]},
        headers={"Authorization": "Bearer secret"},
    )
    assert response.status_code == 422


_SURFACE_REQUESTS = [
    ("popular", "GET", "/popular"),
    ("latest", "GET", "/latest"),
    ("similar", "GET", "/similar/i1"),
    ("session", "POST", "/session/recommendations"),
]


_STAMP = "2026-08-28T03:00:00+00:00"


def _serve_and_read_track(tmp_path, method, path, *, user_id, log_impressions=True, track=True):
    output = local_output(tmp_path)
    settings = serve_settings(output=output, track={"enabled": track}, serve_log_impressions=log_impressions)
    user = {} if user_id is None else {"user_id": user_id}
    request = {"params": user} if method == "GET" else {"json": {"items": ["i1"], **user}}
    with TestClient(_app(settings, manifest_reader=FakeManifest({"generated_at": _STAMP}))) as client:
        response = client.request(method, path, headers={"Authorization": "Bearer secret"}, **request)
    assert response.status_code == 200
    return response.json(), TrackStore(output).read_rows()


@pytest.mark.parametrize(("surface", "method", "path"), _SURFACE_REQUESTS)
def test_surface_logs_one_impression_per_returned_item(tmp_path, surface, method, path):
    body, rows = _serve_and_read_track(tmp_path, method, path, user_id=" u9 ")
    assert body["surface"] == surface
    assert body["items"]
    assert body["generated_at"] == _STAMP
    assert [(row["item_id"], row["rank"]) for row in rows] == [
        (item["item_id"], item["rank"]) for item in body["items"]
    ]
    assert {(row["kind"], row["user_id"], row["surface"], row["generated_at"]) for row in rows} == {
        ("impression", "u9", surface, _STAMP)
    }
    assert {(row["variant"], row["experiment_id"]) for row in rows} == {(None, None)}


@pytest.mark.parametrize(("surface", "method", "path"), _SURFACE_REQUESTS)
@pytest.mark.parametrize("user_id", [None, "", " "])
def test_surface_logs_nothing_without_a_user(tmp_path, surface, method, path, user_id):
    body, rows = _serve_and_read_track(tmp_path, method, path, user_id=user_id)
    assert body["surface"] == surface
    assert rows == []


@pytest.mark.parametrize(("surface", "method", "path"), _SURFACE_REQUESTS)
def test_surface_logs_nothing_when_log_impressions_is_off(tmp_path, surface, method, path):
    body, rows = _serve_and_read_track(tmp_path, method, path, user_id="u9", log_impressions=False)
    assert body["surface"] == surface
    assert rows == []
