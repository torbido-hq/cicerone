"""Robot Framework keyword library backing the Cicerone system/E2E suites.

Wraps ``tests/support`` helpers (catalog fixtures, TOML config, serve/dashboard
app mounts) so .robot suites can seed a catalog, run the real batch job, then
exercise serve/dashboard exactly like production.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from contextlib import redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient
from robot.api import SkipExecution
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Connection, Engine
from support.artifact import recommend_from_loaded
from support.dates import RECENT_DAY
from support.postgres_defaults import resolve_test_database_url
from support.system_db import OUTPUT_DB_TABLES, postgres_ready, reset_schema, seed_catalog
from support.system_spec import (
    DASHBOARD_AUTH,
    DATASET_OUTPUT_FILES,
    SERVE_HEADERS,
    SKIP_NO_TEST_DB,
    append_dataset_events,
    available_ids_from_files,
    available_recommendation_ids,
    dashboard_client,
    mount_serve_app,
    parse_track_eval,
    run_system_job,
    sample_system_catalog,
    seed_dataset_catalog,
    serve_client,
    stop_serve_events,
    write_system_config,
)

from cicerone.artifact import (
    ARTIFACT_FILENAME,
    ARTIFACT_SCHEMA_VERSION,
    loads_artifact,
)
from cicerone.blending import COLD_START_USER_ID
from cicerone.cli import main
from cicerone.config import load_settings
from cicerone.events.updater_merge import INCREMENTAL_SOURCE
from cicerone.events.worker import EventWorker
from cicerone.feature_config import load_feature_config
from cicerone.io.db_store import DEFAULT_EVENTS_TABLE, DEFAULT_ITEMS_TABLE, DEFAULT_USERS_TABLE
from cicerone.io.factory import (
    build_input_source,
    build_manifest_reader,
    build_output_sink,
    build_recommendation_reader,
)
from cicerone.track.store import TrackStore
from cicerone.track.store_common import EVAL_FILENAME, HISTORY_DIR, TRACK_FILENAME


def _has_row(frame: pd.DataFrame, **values: str) -> bool:
    """One row carries every value (compared as strings)."""
    match = pd.Series(True, index=frame.index)
    for column, value in values.items():
        match &= frame[column].astype(str) == value
    return bool(match.any())


def _conversion_event(user_id: str, item_id: str) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "user_id": user_id,
                "item_id": item_id,
                "event_type": "purchase",
                "quantity": 1,
                "occurred_at": pd.Timestamp(f"{RECENT_DAY}T14:00:00Z"),
            }
        ]
    )


class CiceroneSystemLibrary:
    """One instance per suite — mirrors the module-scoped pytest fixtures it replaces."""

    ROBOT_LIBRARY_SCOPE = "TEST SUITE"

    def __init__(self) -> None:
        # Resolved lazily (see _resolve_database_url) so dataset-only suites
        # never pay for Postgres URL validation they don't use.
        self.database_url: str | None = None
        self._database_url_resolved = False
        self.engine: Engine | None = None
        self._suite_lock: Connection | None = None
        self.config_path: Path | None = None
        self.input_path: Path | None = None
        self.output_path: Path | None = None
        self.events: pd.DataFrame | None = None
        self.users: pd.DataFrame | None = None
        self.items: pd.DataFrame | None = None
        self.settings: Any = None
        self.events_app: Any = None
        self.events_serve: TestClient | None = None
        self.cold_items: list[dict[str, Any]] | None = None

    # -- environment ---------------------------------------------------
    def _resolve_database_url(self) -> str | None:
        if not self._database_url_resolved:
            self.database_url = resolve_test_database_url()
            self._database_url_resolved = True
        return self.database_url

    def _seed_fresh_postgres(self) -> None:
        database_url = self._resolve_database_url()
        if not database_url:
            raise SkipExecution(SKIP_NO_TEST_DB)
        self.engine = create_engine(database_url, pool_pre_ping=True)
        # Another Robot run may share this database: wait for its suite, then hold it until teardown.
        self._suite_lock = self.engine.connect().execution_options(isolation_level="AUTOCOMMIT")
        self._suite_lock.execute(text("SELECT pg_advisory_lock(hashtext('cicerone-robot-suite'))"))
        reset_schema(self.engine)
        self.events, self.users, self.items = sample_system_catalog()
        seed_catalog(self.engine, self.events, self.users, self.items)

    def reset_postgres_schema(self) -> None:
        """Suite teardown: drop the tables and let another run use the database."""
        if self._suite_lock is None:
            return
        try:
            reset_schema(self.engine)
        finally:
            self._suite_lock.close()
            # A pooled connection would keep the lock.
            self.engine.dispose()

    # -- setup -----------------------------------------------------------
    def set_up_postgres_system(self, events_webhook: bool = False) -> None:
        """Fresh schema + Postgres catalog in and out; skips without a test DB."""
        self._seed_fresh_postgres()
        root = Path(tempfile.mkdtemp(prefix="cicerone-robot-db-"))
        self.config_path = write_system_config(
            root / "cicerone.toml", database_url=self.database_url, events_webhook=events_webhook
        )
        self.run_system_job_again("system-spec")

    def seed_and_train_dataset_system(
        self, triggered_by: str = "system-spec", events_webhook: bool = False
    ) -> None:
        root = Path(tempfile.mkdtemp(prefix="cicerone-robot-dataset-"))
        self.input_path = root / "in"
        self.output_path = root / "out"
        self.output_path.mkdir(parents=True)
        self.events, self.users, self.items = sample_system_catalog()
        seed_dataset_catalog(self.input_path, self.events, self.users, self.items)
        self.config_path = write_system_config(
            root / "cicerone.toml",
            kind="dataset",
            input_path=self.input_path,
            output_path=self.output_path,
            events_webhook=events_webhook,
        )
        self.run_system_job_again(triggered_by)

    def set_up_mixed_system(self) -> None:
        """Fresh schema + Postgres catalog in, local parquet out; skips without a test DB."""
        self._seed_fresh_postgres()
        root = Path(tempfile.mkdtemp(prefix="cicerone-robot-mixed-"))
        self.output_path = root / "out"
        self.output_path.mkdir(parents=True)
        self.config_path = write_system_config(
            root / "cicerone.toml",
            input_kind="db",
            output_kind="dataset",
            database_url=self.database_url,
            output_path=self.output_path,
        )
        self.run_system_job_again("system-spec")

    def run_system_job_again(self, triggered_by: str) -> None:
        run_system_job(self.config_path, triggered_by=triggered_by)
        self.settings = load_settings(str(self.config_path))

    def append_postgres_conversion_event(self, user_id: str, item_id: str) -> None:
        postgres_ready(_conversion_event(user_id, item_id)).to_sql(
            DEFAULT_EVENTS_TABLE, self.engine, if_exists="append", index=False
        )

    def append_dataset_conversion_event(self, user_id: str, item_id: str) -> None:
        append_dataset_events(self.input_path, _conversion_event(user_id, item_id))

    # -- readers / clients -------------------------------------------------
    def _rec_reader(self):
        return build_recommendation_reader(self.settings.output)

    def _manifest_reader(self):
        return build_manifest_reader(self.settings.output)

    def _serve(self) -> TestClient:
        return serve_client(self.settings)

    def _dashboard(self) -> TestClient:
        return dashboard_client(self.settings, self.config_path)

    def _available_item_ids(self) -> set[str]:
        available = self.items["published"].astype(bool) & self.items["in_stock"].astype(bool)
        return set(self.items.loc[available, "item_id"].astype(str))

    def _expected_ids(self, user_id: str, k: int | None = None) -> list[str]:
        feature_config = load_feature_config(self.settings.feature_config_path)
        raw = self._rec_reader().get_recommendations(user_id, k=k or self.settings.serve.default_k * 10)
        return available_recommendation_ids(
            raw,
            self.items,
            availability_filters=feature_config.item_availability_filters,
            category_column=self.settings.serve.category_column,
            k=k or self.settings.serve.default_k,
        )

    # -- job / reader assertions -------------------------------------------
    def recommendation_reader_should_cover_catalog_items(self) -> None:
        scores = self._rec_reader().get_item_scores_snapshot()[0]
        assert not scores.empty
        assert set(scores.columns) >= {"item_id", "popular_score", "latest_score", "n_users"}
        assert set(self.items["item_id"]) <= set(scores["item_id"])

    def recommendations_should_be_served_for_all_known_users(self) -> None:
        expected_users = set(self.events["user_id"]) | set(self.users["user_id"])
        reader = self._rec_reader()
        for user_id in sorted(expected_users):
            served = reader.get_recommendations(user_id, k=10)
            assert not served.empty, f"expected recommendations for {user_id}"
            assert set(served.columns) >= {"user_id", "item_id", "rank", "score", "source"}
            assert served["rank"].min() >= 1

    def user_u1_recommendations_should_respect_requested_count(self) -> None:
        served = self._rec_reader().get_recommendations("u1", k=2)
        assert len(served) == 2
        assert set(served["user_id"]) == {"u1"}
        assert list(served["rank"]) == sorted(served["rank"].tolist())

    def manifest_should_record_successful_run(self, triggered_by: str, expected_n_events: int = -1) -> None:
        latest = self._manifest_reader().read_latest()
        assert latest is not None
        assert latest["status"] == "success"
        assert latest["triggered_by"] == triggered_by
        if expected_n_events >= 0:
            assert int(latest["n_events"]) == expected_n_events
        assert bool(latest["artifact_written"]) is True
        assert int(latest["artifact_schema_version"]) == ARTIFACT_SCHEMA_VERSION

    def manifest_history_should_hold(self, expected_runs: int) -> None:
        assert len(self._manifest_reader().read_recent(limit=5)) == int(expected_runs)

    def artifact_should_be_loadable_and_produce_recommendations(self) -> None:
        payload = build_output_sink(self.settings.output).read_model_artifact()
        assert payload is not None
        loaded = loads_artifact(payload)
        assert loaded.schema_version == ARTIFACT_SCHEMA_VERSION
        assert "collaborative" in loaded.models or "popular" in loaded.models
        from_artifact = recommend_from_loaded(loaded, ["u1", "u2"], top_k=3)
        assert not from_artifact.empty
        artifact_users = set(from_artifact["user_id"].astype(str))
        assert {"u1", "u2"} <= artifact_users
        assert artifact_users <= {"u1", "u2", COLD_START_USER_ID}

    # -- serve assertions ----------------------------------------------------
    def _serve_should_return(
        self, user_id: str, expected_ids: list[str], generated_at: str, query: str
    ) -> None:
        response = self._serve().get(f"/recommendations/{user_id}{query}", headers=SERVE_HEADERS)
        assert response.status_code == 200
        body = response.json()
        assert body["user_id"] == user_id
        assert body["fallback"] is False
        assert body["items"]
        assert [row["item_id"] for row in body["items"]] == expected_ids
        assert body["generated_at"] == generated_at
        assert response.headers.get("X-Generated-At") == generated_at

    def serve_should_return_recommendations_for_user(self, user_id: str, query: str = "") -> None:
        latest = self._manifest_reader().read_latest()
        assert latest is not None
        self._serve_should_return(user_id, self._expected_ids(user_id), str(latest["generated_at"]), query)

    def serve_should_fallback_for_unknown_user(self) -> list[str]:
        response = self._serve().get("/recommendations/u-unknown", headers=SERVE_HEADERS)
        assert response.status_code == 200
        body = response.json()
        assert body["fallback"] is True
        assert body["items"]
        return [row["item_id"] for row in body["items"]]

    def items_should_be_available_and_in_recommendations_file(self, item_ids: list[str]) -> None:
        rec_ids = set(pd.read_parquet(self.output_path / "recommendations.parquet")["item_id"].astype(str))
        assert set(item_ids) <= self._available_item_ids() & rec_ids

    def serve_should_support_category_filter(self, user_id: str, category: str, *allowed_ids: str) -> None:
        def served(query: str) -> set[str]:
            path = (
                f"/recommendations/{user_id}?exclude_consumed=false&exclude_unavailable=false&limit=10{query}"
            )
            response = self._serve().get(path, headers=SERVE_HEADERS)
            assert response.status_code == 200
            return {row["item_id"] for row in response.json()["items"]}

        served_ids = served(f"&category={category}")
        assert served_ids
        assert served_ids <= set(allowed_ids)
        # The job already drops unavailable items, so a recommendation list may hold one category;
        # a category matching none of it must empty the response, or the filter did nothing.
        assert served("") and not served("&category=not-in-catalog")

    def serve_should_support_exclude_unavailable(self, user_id: str, *excluded_ids: str) -> None:
        response = self._serve().get(
            f"/recommendations/{user_id}?exclude_consumed=false&exclude_unavailable=true&limit=10",
            headers=SERVE_HEADERS,
        )
        assert response.status_code == 200
        served_ids = {row["item_id"] for row in response.json()["items"]}
        assert served_ids
        assert served_ids.isdisjoint(excluded_ids)
        assert served_ids <= self._available_item_ids()

    def serve_should_hide_consumed_items(self, user_id: str, *item_ids: str, still_served: str = "") -> None:
        serve = self.events_serve or self._serve()

        def served(query: str) -> set[str]:
            response = serve.get(f"/recommendations/{user_id}{query}", headers=SERVE_HEADERS)
            assert response.status_code == 200
            return {row["item_id"] for row in response.json()["items"]}

        assert set(item_ids) <= served("?exclude_consumed=false")
        assert served("") == ({still_served} if still_served else set())

    def serve_request(self, method: str, path: str, status: int = 200, **body: Any) -> dict[str, Any]:
        response = self._serve().request(method, path, headers=SERVE_HEADERS, json=body or None)
        assert response.status_code == status, response.text
        return response.json()

    # -- command line ----------------------------------------------------
    def run_cicerone(self, *args: str) -> str:
        """Run ``cicerone`` in-process with this suite's config and return what it printed."""
        printed = StringIO()
        with patch.dict(os.environ), redirect_stdout(printed):
            assert main(["--config", str(self.config_path), *args]) == 0
        return printed.getvalue()

    def _output_rows_for(self, user_id: str) -> list[int]:
        track = TrackStore(self.settings.output)
        return [
            len(self._rec_reader().get_recommendations(user_id, k=10)),
            sum(row["user_id"] == user_id for row in track.read_rows()),
            int((track.read_history()["user_id"] == user_id).sum()),
        ]

    def output_should_hold_rows_for(self, user_id: str) -> None:
        assert all(self._output_rows_for(user_id))

    def output_should_hold_no_rows_for(self, user_id: str) -> None:
        assert not any(self._output_rows_for(user_id))

    # -- dashboard assertions --------------------------------------------
    def dashboard_should_show_latest_run_summary(self, triggered_by: str) -> None:
        response = self._dashboard().get("/dashboard", auth=DASHBOARD_AUTH)
        assert response.status_code == 200
        assert "success" in response.text
        assert triggered_by in response.text
        assert str(len(self.events)) in response.text

    def dashboard_should_show_recommendations_for_user(self, user_id: str) -> None:
        expected_ids = self._expected_ids(user_id)
        response = self._dashboard().get("/dashboard", params={"user_id": user_id}, auth=DASHBOARD_AUTH)
        assert response.status_code == 200
        assert "Recommendations for" in response.text
        assert user_id in response.text
        for item_id in expected_ids:
            assert item_id in response.text

    # -- track / quality -----------------------------------------------------
    def track_impressions_and_click_for_user(self, user_id: str) -> dict[str, Any]:
        serve = self._serve()
        served = serve.get(f"/recommendations/{user_id}?exclude_consumed=false", headers=SERVE_HEADERS)
        assert served.status_code == 200
        body = served.json()
        items = body["items"]
        assert items
        generated_at = body["generated_at"]
        first_item = str(items[0]["item_id"])
        occurred = f"{RECENT_DAY}T13:00:00Z"
        impressions = [
            {
                "kind": "impression",
                "user_id": user_id,
                "item_id": str(row["item_id"]),
                "rank": int(row["rank"]),
                "occurred_at": occurred,
                "event_id": f"sys-imp-{user_id}-{row['rank']}",
                "generated_at": generated_at,
            }
            for row in items
        ]
        click = {
            "kind": "click",
            "user_id": user_id,
            "item_id": first_item,
            "rank": int(items[0]["rank"]),
            "occurred_at": f"{RECENT_DAY}T13:05:00Z",
            "event_id": f"sys-clk-{user_id}",
            "generated_at": generated_at,
        }
        tracked = serve.post("/track", headers=SERVE_HEADERS, json={"events": [*impressions, click]})
        assert tracked.status_code == 202
        assert tracked.json()["accepted"] == len(impressions) + 1
        event_ids = [event["event_id"] for event in impressions] + [click["event_id"]]
        return {
            "first_item": first_item,
            "impression_count": len(impressions),
            "event_ids": event_ids,
        }

    def dashboard_quality_page_should_show_tracked_metrics(self, impression_count: int) -> None:
        response = self._dashboard().get("/dashboard/quality", auth=DASHBOARD_AUTH)
        assert response.status_code == 200
        assert "Could not load quality metrics." not in response.text
        assert "No impressions yet." not in response.text
        assert re.search(rf"Impressions</dt><dd[^>]*>{impression_count}</dd>", response.text)
        assert re.search(r"Clicks</dt><dd[^>]*>1</dd>", response.text)

    # -- dataset-backend file contract --------------------------------------
    def dataset_output_files_should_match_contract(self) -> None:
        for name in ("events.parquet", "users.parquet", "items.parquet"):
            assert (self.input_path / name).is_file()
            assert not (self.output_path / name).exists()
        for name in DATASET_OUTPUT_FILES:
            assert (self.output_path / name).is_file()
            assert not (self.input_path / name).exists()

    def dataset_manifest_on_disk_should_match_reader(self) -> None:
        on_disk = json.loads((self.output_path / "manifest.json").read_text())
        latest = self._manifest_reader().read_latest()
        assert latest == on_disk
        recent = self._manifest_reader().read_recent(limit=5)
        assert recent == [on_disk]

    def dataset_track_files_should_exist_only_under_output(self) -> None:
        assert (self.output_path / TRACK_FILENAME).is_file()
        assert not (self.input_path / TRACK_FILENAME).exists()

    def dataset_eval_and_history_files_should_exist(self, impression_count: int) -> None:
        eval_path = self.output_path / EVAL_FILENAME
        assert eval_path.is_file()
        eval_file = json.loads(eval_path.read_text())
        assert int(eval_file["track_eval"]["overall"]["n_impressions"]) == impression_count
        history_parts = list((self.output_path / HISTORY_DIR).glob("*.parquet"))
        assert history_parts

    def track_history_should_include(self, user_id: str, item_id: str) -> None:
        history = TrackStore(self.settings.output).read_history()
        assert _has_row(history, user_id=user_id, item_id=item_id)

    def dataset_input_events_should_be_catalog_plus(self, *purchase: str) -> None:
        """``purchase`` is the (user_id, item_id) conversion appended after seeding, if any."""
        added = [_conversion_event(*purchase)] if purchase else []
        expected = pd.concat([self.events, *added], ignore_index=True)
        on_disk = pd.read_parquet(self.input_path / "events.parquet")
        pd.testing.assert_frame_equal(on_disk, pd.read_parquet(BytesIO(expected.to_parquet(index=False))))
        assert not (self.output_path / "events.parquet").exists()

    # -- webhook events write-through ----------------------------------------
    def start_serve_with_events_runtime(self) -> None:
        # No worker thread: start only connects the source, so POST /events cannot race
        # the first poll and the flush happens on an explicit tick.
        with patch.object(EventWorker, "start", lambda worker: worker._source.connect()):
            self.events_app = mount_serve_app(self.settings)
        self.events_serve = TestClient(self.events_app)

    def stop_serve_events_runtime(self) -> None:
        if self.events_app is not None:
            stop_serve_events(self.events_app)
            self.events_app = None
            self.events_serve = None

    def _events_serve_get(self, user_id: str) -> dict[str, Any]:
        assert self.events_serve is not None, "Start Serve With Events Runtime first"
        response = self.events_serve.get(
            f"/recommendations/{user_id}?exclude_consumed=false", headers=SERVE_HEADERS
        )
        assert response.status_code == 200
        return response.json()

    def serve_should_fall_back_without_incremental_rows(self, user_id: str) -> None:
        body = self._events_serve_get(user_id)
        assert body["fallback"] is True
        assert INCREMENTAL_SOURCE not in {row["source"] for row in body["items"]}
        if self.cold_items is None:
            self.cold_items = body["items"]
        else:
            assert body["items"] == self.cold_items

    def post_webhook_purchase(self, user_id: str, item_id: str, event_id: str) -> None:
        assert self.events_serve is not None, "Start Serve With Events Runtime first"
        response = self.events_serve.post(
            "/events",
            headers=SERVE_HEADERS,
            json={
                "user_id": user_id,
                "item_id": item_id,
                "event_type": "purchase",
                "quantity": 1,
                "occurred_at": f"{RECENT_DAY}T12:00:00Z",
                "event_id": event_id,
            },
        )
        assert response.status_code == 202
        assert response.json()["accepted"] == 1
        assert response.json()["event_ids"] == [event_id]

    def flush_events_worker_once(self) -> None:
        worker = self.events_app.state.events_worker if self.events_app is not None else None
        assert worker is not None
        assert worker.tick() == 1

    def serve_should_return_incremental_item(self, user_id: str, item_id: str, *excluded_ids: str) -> None:
        body = self._events_serve_get(user_id)
        assert body["fallback"] is False
        incremental = [row for row in body["items"] if row["item_id"] == item_id]
        assert incremental
        assert incremental[0]["source"] == INCREMENTAL_SOURCE
        assert {row["item_id"] for row in body["items"]}.isdisjoint(excluded_ids)

    def input_should_hold_event(self, user_id: str, item_id: str) -> None:
        assert _has_row(
            build_input_source(self.settings.input).read_events(), user_id=user_id, item_id=item_id
        )

    def manifest_should_record_incremental_flush(self, applied: int) -> None:
        latest = self._manifest_reader().read_latest()
        assert latest is not None
        assert latest["triggered_by"] == "incremental"
        assert latest["status"] == "success"
        assert int(latest["n_events"]) == int(applied)
        assert int(latest["incremental_events_applied"]) == int(applied)

    def postgres_recommendations_should_contain_incremental_row(self, user_id: str, item_id: str) -> None:
        live = self._rec_reader().get_recommendations(user_id, k=10)
        assert _has_row(live, item_id=item_id, source=INCREMENTAL_SOURCE)
        stored = pd.read_sql("SELECT user_id, item_id, source FROM recommendations", self.engine)
        assert _has_row(stored, user_id=user_id, item_id=item_id, source=INCREMENTAL_SOURCE)

    def dashboard_should_show_no_incremental_flushes(self) -> None:
        response = self._dashboard().get("/dashboard", auth=DASHBOARD_AUTH)
        assert response.status_code == 200
        assert "Incremental events" in response.text
        assert "Source: webhook" in response.text
        assert "No incremental flushes recorded in recent manifests yet." in response.text

    def dashboard_should_show_incremental_flush(self, applied: int) -> None:
        response = self._dashboard().get("/dashboard", auth=DASHBOARD_AUTH)
        assert response.status_code == 200
        assert "Source: webhook" in response.text
        assert "No incremental flushes recorded in recent manifests yet." not in response.text
        assert re.search(rf"Events applied</dt>\s*<dd>{int(applied)}</dd>", response.text)
        assert "success" in response.text

    def dataset_recommendations_should_contain_incremental_row(self, user_id: str, item_id: str) -> None:
        on_disk = pd.read_parquet(self.output_path / "recommendations.parquet")
        assert _has_row(on_disk, user_id=user_id, item_id=item_id, source=INCREMENTAL_SOURCE)

    # -- mixed I/O (db in, dataset out) ---------------------------------------
    def settings_should_read_and_write(self, input_kind: str, output_kind: str) -> None:
        assert (self.settings.input.kind, self.settings.output.kind) == (input_kind, output_kind)
        for io, path in ((self.settings.input, self.input_path), (self.settings.output, self.output_path)):
            if io.kind == "db":
                assert io.options["database_url"] == self.database_url
            else:
                assert Path(io.options["path"]) == path

    def postgres_should_hold_only_input_tables(self) -> None:
        tables = set(inspect(self.engine).get_table_names())
        assert {DEFAULT_EVENTS_TABLE, DEFAULT_USERS_TABLE, DEFAULT_ITEMS_TABLE} <= tables
        assert tables.isdisjoint(OUTPUT_DB_TABLES)

    def catalog_event_count(self, extra: int = 0) -> int:
        return len(self.events) + int(extra)

    def postgres_event_count_should_be(self, expected: int) -> None:
        sql = text(f'SELECT COUNT(*) AS n FROM "{DEFAULT_EVENTS_TABLE}"')
        assert int(pd.read_sql(sql, self.engine).iloc[0]["n"]) == int(expected)

    def mixed_output_files_should_match_contract(self) -> None:
        for name in DATASET_OUTPUT_FILES:
            assert (self.output_path / name).is_file()
        assert not (self.output_path / "events.parquet").exists()

    def recommendations_file_should_cover_known_users_and_match_reader(self) -> None:
        recs = pd.read_parquet(self.output_path / "recommendations.parquet")
        expected_users = set(self.events["user_id"]) | set(self.users["user_id"])
        assert set(recs["user_id"].astype(str)) - {COLD_START_USER_ID} == expected_users
        u1_file = recs.loc[recs["user_id"].astype(str) == "u1"].sort_values("rank")
        served = self._rec_reader().get_recommendations("u1", k=2)
        assert list(served["item_id"].astype(str)) == list(u1_file["item_id"].astype(str).head(2))
        assert list(served["rank"]) == [1, 2]

    def items_snapshot_should_carry_availability_flags(self) -> None:
        snapshot = pd.read_parquet(self.output_path / "items_snapshot.parquet")
        assert set(snapshot["item_id"].astype(str)) == set(self.items["item_id"])
        assert bool(snapshot.loc[snapshot["item_id"].astype(str) == "i3", "in_stock"].iloc[0]) is False
        assert bool(snapshot.loc[snapshot["item_id"].astype(str) == "i4", "published"].iloc[0]) is False

    def artifact_on_disk_should_match_sink(self) -> None:
        payload = build_output_sink(self.settings.output).read_model_artifact()
        assert payload is not None
        assert (self.output_path / ARTIFACT_FILENAME).read_bytes() == payload
        assert not recommend_from_loaded(loads_artifact(payload), ["u1"], top_k=3).empty

    def serve_should_match_output_files_for_user(self, user_id: str, query: str = "") -> None:
        expected = available_ids_from_files(self.output_path, user_id, settings=self.settings)
        generated_at = json.loads((self.output_path / "manifest.json").read_text())["generated_at"]
        self._serve_should_return(user_id, expected, generated_at, query)

    def dataset_track_file_should_hold_exactly(self, event_ids: list[str]) -> None:
        track_path = self.output_path / TRACK_FILENAME
        assert track_path.is_file()
        rows = [json.loads(line) for line in track_path.read_text().splitlines() if line.strip()]
        # Sorted lists, not sets: a duplicated row must fail the check.
        assert sorted(row["event_id"] for row in rows) == sorted(event_ids)

    def track_store_should_hold_exactly(self, event_ids: list[str]) -> None:
        rows = TrackStore(self.settings.output).read_rows()
        assert sorted(row["event_id"] for row in rows) == sorted(event_ids)

    def manifest_track_eval_should_record_ctr(self, impression_count: int) -> None:
        latest = self._manifest_reader().read_latest()
        assert latest is not None
        overall = parse_track_eval(latest.get("track_eval"))["overall"]
        assert int(overall["n_impressions"]) == int(impression_count)
        assert int(overall["n_clicks"]) == 1
        assert abs(float(overall["ctr"]) - 1 / int(impression_count)) < 1e-9

    def dashboard_quality_page_should_show_ctr(self, impression_count: int) -> None:
        response = self._dashboard().get("/dashboard/quality", auth=DASHBOARD_AUTH)
        assert response.status_code == 200
        expected = f"{(1 / int(impression_count)) * 100:.2f}%"
        assert re.search(rf"CTR</dt>\s*<dd[^>]*>{re.escape(expected)}", response.text)
