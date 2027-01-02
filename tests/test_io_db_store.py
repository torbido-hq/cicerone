from __future__ import annotations

import logging
import threading
from contextlib import nullcontext
from datetime import UTC, datetime
from types import SimpleNamespace

import pandas as pd
import pytest
from sqlalchemy import Table, create_engine, event, inspect, text
from sqlalchemy.dialects import mysql, postgresql, sqlite
from sqlalchemy.dialects.mysql import mariadb
from sqlalchemy.exc import NotSupportedError, OperationalError
from sqlalchemy.schema import CreateTable
from support.fakes import FakeInspector, RecordingConnection
from support.postgres_defaults import resolve_test_database_url

from cicerone.config import ConfigError
from cicerone.io.db_store import DatabaseInputSource, DatabaseOutputSink
from cicerone.io.replace_users import RecommendationSchemaError
from cicerone.locks import LockLostError, WriteFence

TEST_DATABASE_URL = resolve_test_database_url()

pytestmark = pytest.mark.skipif(
    not TEST_DATABASE_URL,
    reason="TEST_DATABASE_URL / POSTGRES_TEST_HOST not set — DB-backed tests run against "
    "a real Postgres in CI (see docker-compose.ci.yml). Set POSTGRES_TEST_HOST=localhost "
    "locally (see CONTRIBUTING.md).",
)


@pytest.fixture(autouse=True)
def _clean_tables():
    engine = create_engine(TEST_DATABASE_URL)
    with engine.begin() as conn:
        for table in (
            "events",
            "users",
            "items",
            "recommendations",
            "recommendation_items",
            "item_scores",
            "recommendation_runs",
            "model_artifacts",
            "recommendation_popular",
            "recommendation_latest",
            "item_neighbors",
            "custom_events",
            "custom_users",
            "custom_recommendations",
            "custom_manifest_runs",
            "custom_model_artifacts",
            "Mixed_Case_Recs",
        ):
            conn.execute(text(f'DROP TABLE IF EXISTS "{table}"'))
    yield
    engine.dispose()


def test_database_input_reads_table():
    engine = create_engine(TEST_DATABASE_URL)
    pd.DataFrame([{"user_id": "u1", "item_id": "i1", "event_type": "purchase"}]).to_sql(
        "events", engine, index=False
    )

    source = DatabaseInputSource({"database_url": TEST_DATABASE_URL})
    events = source.read_events()

    assert list(events["user_id"]) == ["u1"]


def test_database_input_reads_custom_query():
    engine = create_engine(TEST_DATABASE_URL)
    pd.DataFrame([{"user_id": "u1", "item_id": "i1"}]).to_sql("custom_events", engine, index=False)

    source = DatabaseInputSource(
        {"database_url": TEST_DATABASE_URL, "events_query": 'SELECT * FROM "custom_events"'}
    )
    events = source.read_events()

    assert list(events["user_id"]) == ["u1"]


def test_database_input_rejects_unsafe_events_query():
    source = DatabaseInputSource({"database_url": TEST_DATABASE_URL, "events_query": "DELETE FROM events"})
    with pytest.raises(ValueError, match="events_query"):
        source.read_events()


def test_database_input_does_not_log_custom_sql(caplog):
    engine = create_engine(TEST_DATABASE_URL)
    pd.DataFrame([{"user_id": "u1", "item_id": "i1"}]).to_sql("custom_events", engine, index=False)
    source = DatabaseInputSource(
        {"database_url": TEST_DATABASE_URL, "events_query": 'SELECT * FROM "custom_events"'}
    )
    with caplog.at_level(logging.INFO, logger="cicerone.io.db_store"):
        source.read_events()
    assert "SELECT" not in caplog.text
    assert "configured query" in caplog.text


def test_database_input_optional_tables_missing_return_none():
    source = DatabaseInputSource({"database_url": TEST_DATABASE_URL})

    assert source.read_users() is None
    assert source.read_items() is None


def test_database_input_optional_custom_query_missing_table_returns_none():
    source = DatabaseInputSource(
        {"database_url": TEST_DATABASE_URL, "users_query": 'SELECT * FROM "does_not_exist_yet"'}
    )

    assert source.read_users() is None


def test_database_output_writes_and_replaces_recommendations():
    sink = DatabaseOutputSink({"database_url": TEST_DATABASE_URL})

    first = pd.DataFrame(
        [{"user_id": "u1", "item_id": "i1", "rank": 1, "score": 0.9, "source": "personalized"}]
    )
    sink.write_recommendations(first)

    second = pd.DataFrame(
        [{"user_id": "u2", "item_id": "i2", "rank": 1, "score": 0.8, "source": "personalized"}]
    )
    sink.write_recommendations(second)

    engine = create_engine(TEST_DATABASE_URL)
    stored = pd.read_sql('SELECT * FROM "recommendations"', engine)

    # Clear-before-write means only the latest snapshot remains.
    assert list(stored["user_id"]) == ["u2"]


def test_database_output_replace_recommendations_for_users():
    sink = DatabaseOutputSink({"database_url": TEST_DATABASE_URL})
    sink.write_recommendations(
        pd.DataFrame(
            [
                {"user_id": "u1", "item_id": "old", "rank": 1, "score": 0.9, "source": "personalized"},
                {"user_id": "u2", "item_id": "keep", "rank": 1, "score": 0.8, "source": "personalized"},
            ]
        )
    )
    assert (
        sink.replace_recommendations_for_users(
            pd.DataFrame(
                [{"user_id": "u1", "item_id": "new", "rank": 1, "score": 1.0, "source": "incremental"}]
            ),
            user_ids=["u1"],
        )
        == 2
    )
    engine = create_engine(TEST_DATABASE_URL)
    stored = pd.read_sql('SELECT * FROM "recommendations" ORDER BY user_id, item_id', engine)
    assert list(stored[stored["user_id"] == "u2"]["item_id"]) == ["keep"]
    assert list(stored[stored["user_id"] == "u1"]["item_id"]) == ["new"]
    assert sink.replace_recommendations_for_users(pd.DataFrame(), user_ids=["u1"]) == 1
    stored = pd.read_sql('SELECT * FROM "recommendations"', engine)
    assert list(stored["user_id"]) == ["u2"]


def test_database_output_replace_recommendations_for_users_on_a_mixed_case_table():
    # to_sql creates "Mixed_Case_Recs" quoted; an unquoted DELETE hit mixed_case_recs and left old rows.
    sink = DatabaseOutputSink({"database_url": TEST_DATABASE_URL, "recommendations_table": "Mixed_Case_Recs"})
    sink.write_recommendations(
        pd.DataFrame(
            [
                {"user_id": "u1", "item_id": "old", "rank": 1, "score": 0.9, "source": "personalized"},
                {"user_id": "u2", "item_id": "keep", "rank": 1, "score": 0.8, "source": "personalized"},
            ]
        )
    )

    replaced = sink.replace_recommendations_for_users(
        pd.DataFrame([{"user_id": "u1", "item_id": "new", "rank": 1, "score": 1.0, "source": "incremental"}]),
        user_ids=["u1"],
    )

    assert replaced == 2
    stored = pd.read_sql(
        'SELECT user_id, item_id FROM "Mixed_Case_Recs" ORDER BY user_id', create_engine(TEST_DATABASE_URL)
    )
    assert stored.values.tolist() == [["u1", "new"], ["u2", "keep"]]


def test_database_output_replace_recommendations_rejects_extra_users():
    sink = DatabaseOutputSink({"database_url": TEST_DATABASE_URL})
    with pytest.raises(ValueError, match="outside user_ids"):
        sink.replace_recommendations_for_users(
            pd.DataFrame(
                [{"user_id": "u9", "item_id": "i1", "rank": 1, "score": 1.0, "source": "incremental"}]
            ),
            user_ids=["u1"],
        )


def test_database_output_replace_recommendations_for_users_schema_mismatch(caplog):
    engine = create_engine(TEST_DATABASE_URL)
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS recommendations"))
        conn.execute(
            text(
                """
                CREATE TABLE recommendations (
                    item_id TEXT,
                    rank INTEGER,
                    score DOUBLE PRECISION,
                    source TEXT
                )
                """
            )
        )
        conn.execute(
            text("INSERT INTO recommendations (item_id, rank, score, source) VALUES ('old', 1, 0.1, 'x')")
        )

    sink = DatabaseOutputSink({"database_url": TEST_DATABASE_URL})
    with caplog.at_level(logging.WARNING), pytest.raises(RecommendationSchemaError, match="schema mismatch"):
        sink.replace_recommendations_for_users(
            pd.DataFrame(
                [{"user_id": "u1", "item_id": "i1", "rank": 1, "score": 0.9, "source": "personalized"}]
            ),
            user_ids=["u1"],
        )
    assert any(
        "delete skipped" in record.getMessage().lower() and "schema" in record.getMessage().lower()
        for record in caplog.records
    )
    stored = pd.read_sql('SELECT item_id FROM "recommendations"', engine)
    assert list(stored["item_id"]) == ["old"]


def test_database_output_writes_and_replaces_items_snapshot():
    sink = DatabaseOutputSink({"database_url": TEST_DATABASE_URL})
    sink.write_items_snapshot(pd.DataFrame([{"item_id": "i1", "category": "beer"}]))
    sink.write_items_snapshot(pd.DataFrame([{"item_id": "i2", "category": "wine"}]))

    engine = create_engine(TEST_DATABASE_URL)
    stored = pd.read_sql('SELECT * FROM "recommendation_items"', engine)
    assert list(stored["item_id"]) == ["i2"]


def test_items_snapshot_recreates_the_table_when_the_catalog_gains_columns(track_db_output):
    sink = DatabaseOutputSink(track_db_output.options)
    table = track_db_output.options["recommendation_items_table"]
    sink.write_items_snapshot(pd.DataFrame([{"item_id": "i1", "category": "beer"}]))
    gained = {"Tasting note (EN)": ["new", None], "price": [2.5, 1.0], "published": [True, False]}
    sink.write_items_snapshot(pd.DataFrame({"item_id": ["i2", "i3"], "category": ["wine", "beer"], **gained}))
    engine = create_engine(track_db_output.options["database_url"])
    stored = pd.read_sql(f"SELECT * FROM {table} ORDER BY item_id", engine)
    engine.dispose()
    assert list(stored["item_id"]) == ["i2", "i3"]
    for column, values in gained.items():
        assert stored[column].tolist() == values


def test_items_snapshot_follows_the_database_on_column_name_case(track_db_output, caplog):
    sink = DatabaseOutputSink(track_db_output.options)
    sink.write_items_snapshot(pd.DataFrame([{"item_id": "i1", "Price": 3}]))
    with caplog.at_level("WARNING"):
        sink.write_items_snapshot(pd.DataFrame([{"item_id": "i2", "price": 4}]))
    table = track_db_output.options["recommendation_items_table"]
    with sink._engine.connect() as conn:
        assert [tuple(row) for row in conn.execute(text(f"SELECT * FROM {table}"))] == [("i2", 4)]
    recreated = sink._engine.dialect.name == "postgresql"
    assert ("Recreating table" in caplog.text) is recreated


@pytest.mark.parametrize("fence_lost", [False, True])
def test_mysql_items_snapshot_keeps_the_old_table_until_the_new_one_is_filled(mysql_track_output, fence_lost):
    held = {"ok": True}
    sink = DatabaseOutputSink(mysql_track_output.options, fence=WriteFence(check=lambda: held["ok"]))
    table = mysql_track_output.options["recommendation_items_table"]
    sink.write_items_snapshot(pd.DataFrame([{"item_id": "old"}]))
    seen: list[str] = []

    def stored() -> list[str]:
        with sink._engine.connect() as conn:
            return list(conn.execute(text(f"SELECT item_id FROM {table}")).scalars())

    def read_while_writing(_conn, _cursor, statement, *_rest) -> None:
        if statement.startswith("INSERT INTO"):
            seen.extend(stored())
            held["ok"] = not fence_lost

    event.listen(sink._engine, "after_cursor_execute", read_while_writing)
    try:
        with pytest.raises(LockLostError) if fence_lost else nullcontext():
            sink.write_items_snapshot(pd.DataFrame([{"item_id": "new", "price": 1}]))
    finally:
        event.remove(sink._engine, "after_cursor_execute", read_while_writing)
    assert seen == ["old"]
    assert stored() == (["old"] if fence_lost else ["new"])
    held["ok"] = True
    sink.write_items_snapshot(pd.DataFrame([{"item_id": "next", "price": 1}]))
    assert stored() == ["next"]
    with sink._engine.connect() as conn:
        assert not inspect(conn).has_table(f"{table}__old")
        assert not inspect(conn).has_table(f"{table}__new")


def test_database_output_writes_and_replaces_item_scores():
    sink = DatabaseOutputSink({"database_url": TEST_DATABASE_URL})
    sink.write_item_scores(
        pd.DataFrame([{"item_id": "i1", "popular_score": 1.0, "latest_score": 0.0, "n_users": 1}])
    )
    sink.write_item_scores(
        pd.DataFrame([{"item_id": "i2", "popular_score": 2.0, "latest_score": 1.0, "n_users": 3}])
    )

    engine = create_engine(TEST_DATABASE_URL)
    stored = pd.read_sql('SELECT * FROM "item_scores"', engine)
    assert list(stored["item_id"]) == ["i2"]
    assert float(stored.iloc[0]["popular_score"]) == 2.0


def test_database_output_writes_manifest_appends():
    sink = DatabaseOutputSink({"database_url": TEST_DATABASE_URL})

    sink.write_manifest({"n_events": 1})
    sink.write_manifest({"n_events": 2})

    engine = create_engine(TEST_DATABASE_URL)
    stored = pd.read_sql('SELECT * FROM "recommendation_runs"', engine)

    assert list(stored["n_events"]) == [1, 2]


def test_database_output_manifest_adds_columns_a_later_manifest_brings():
    sink = DatabaseOutputSink({"database_url": TEST_DATABASE_URL})

    sink.write_manifest({"triggered_by": "job", "n_events": 10})
    sink.write_manifest(
        {
            "triggered_by": "incremental",
            "n_events": 1,
            "incremental_events_applied": 1,
            "last_incremental_at": "2026-10-21T00:00:00+00:00",
            "partial_outputs": True,
            "online_fit_partial_epochs": 0.5,
        }
    )

    engine = create_engine(TEST_DATABASE_URL)
    stored = pd.read_sql('SELECT * FROM "recommendation_runs"', engine)
    assert list(stored["triggered_by"]) == ["job", "incremental"]
    assert stored["incremental_events_applied"].iloc[1] == 1
    assert stored["last_incremental_at"].iloc[1] == "2026-10-21T00:00:00+00:00"
    assert stored["online_fit_partial_epochs"].iloc[1] == 0.5


def test_database_output_writes_and_replaces_model_artifact():
    sink = DatabaseOutputSink({"database_url": TEST_DATABASE_URL})

    sink.write_model_artifact(b"first")
    sink.write_model_artifact(b"second")

    engine = create_engine(TEST_DATABASE_URL)
    stored = pd.read_sql('SELECT payload FROM "model_artifacts"', engine)

    assert len(stored) == 1
    payload = stored.iloc[0]["payload"]
    assert bytes(payload) == b"second"
    assert sink.read_model_artifact() == b"second"
    assert sink.model_artifact_fingerprint() is not None


def test_database_output_replace_model_artifact_if_is_compare_and_swap():
    sink = DatabaseOutputSink({"database_url": TEST_DATABASE_URL})
    sink.write_model_artifact(b"first")
    token = sink.model_artifact_fingerprint()
    assert token is not None
    assert sink.replace_model_artifact_if(b"second", token) is True
    assert sink.read_model_artifact() == b"second"
    assert sink.replace_model_artifact_if(b"third", token) is False
    assert sink.read_model_artifact() == b"second"


def test_database_output_replace_model_artifact_if_single_winner_under_contention():
    sink = DatabaseOutputSink({"database_url": TEST_DATABASE_URL})
    sink.write_model_artifact(b"first")
    token = sink.model_artifact_fingerprint()
    assert token is not None
    barrier = threading.Barrier(2)
    outcomes: list[bool] = []
    lock = threading.Lock()

    def _cas(payload: bytes) -> None:
        barrier.wait()
        won = sink.replace_model_artifact_if(payload, token)
        with lock:
            outcomes.append(won)

    threads = [
        threading.Thread(target=_cas, args=(b"online-a",)),
        threading.Thread(target=_cas, args=(b"online-b",)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert outcomes.count(True) == 1
    assert outcomes.count(False) == 1
    assert sink.read_model_artifact() in {b"online-a", b"online-b"}


def test_database_output_read_model_artifact_missing_returns_none():
    sink = DatabaseOutputSink(
        {"database_url": TEST_DATABASE_URL, "model_artifact_table": "absent_model_artifacts"}
    )
    assert sink.read_model_artifact() is None
    assert sink.model_artifact_fingerprint() is None


def test_database_output_model_artifact_custom_table_name():
    sink = DatabaseOutputSink(
        {"database_url": TEST_DATABASE_URL, "model_artifact_table": "custom_model_artifacts"}
    )
    sink.write_model_artifact(b"custom")

    engine = create_engine(TEST_DATABASE_URL)
    stored = pd.read_sql('SELECT payload FROM "custom_model_artifacts"', engine)
    assert bytes(stored.iloc[0]["payload"]) == b"custom"


def test_missing_database_url_raises():
    with pytest.raises(ConfigError, match="database_url"):
        DatabaseInputSource({})
    with pytest.raises(ConfigError, match="database_url"):
        DatabaseOutputSink({})


def test_database_output_custom_table_names_are_used():
    options = {
        "database_url": TEST_DATABASE_URL,
        "recommendations_table": "custom_recommendations",
        "manifest_table": "custom_manifest_runs",
    }
    sink = DatabaseOutputSink(options)

    recos = pd.DataFrame(
        [{"user_id": "u1", "item_id": "i1", "rank": 1, "score": 0.9, "source": "personalized"}]
    )
    sink.write_recommendations(recos)
    sink.write_manifest({"n_events": 1})

    engine = create_engine(TEST_DATABASE_URL)
    stored_recos = pd.read_sql('SELECT * FROM "custom_recommendations"', engine)
    stored_manifest = pd.read_sql('SELECT * FROM "custom_manifest_runs"', engine)

    assert list(stored_recos["user_id"]) == ["u1"]
    assert list(stored_manifest["n_events"]) == [1]


def test_database_input_custom_table_names_are_used():
    engine = create_engine(TEST_DATABASE_URL)
    pd.DataFrame([{"user_id": "u1", "favorite_style": "stout"}]).to_sql("custom_users", engine, index=False)

    source = DatabaseInputSource({"database_url": TEST_DATABASE_URL, "users_table": "custom_users"})

    users = source.read_users()

    assert list(users["user_id"]) == ["u1"]


def test_database_get_events_for_user_filters_and_limits():
    engine = create_engine(TEST_DATABASE_URL)
    pd.DataFrame(
        [
            {"user_id": "u1", "item_id": "old", "event_type": "view", "occurred_at": "2026-08-01T00:00:00Z"},
            {
                "user_id": "u1",
                "item_id": "new",
                "event_type": "purchase",
                "occurred_at": "2026-08-21T00:00:00Z",
            },
            {
                "user_id": "u2",
                "item_id": "other",
                "event_type": "view",
                "occurred_at": "2026-08-21T00:00:00Z",
            },
        ]
    ).to_sql("events", engine, index=False)

    source = DatabaseInputSource({"database_url": TEST_DATABASE_URL})
    rows = source.get_events_for_user("u1", limit=1)

    assert list(rows["item_id"]) == ["new"]
    assert source.get_user("u1") is None


def test_database_get_events_for_user_custom_query():
    engine = create_engine(TEST_DATABASE_URL)
    pd.DataFrame(
        [
            {"user_id": "u1", "item_id": "i1", "event_type": "view", "occurred_at": "2026-08-21T00:00:00Z"},
            {"user_id": "u2", "item_id": "i2", "event_type": "view", "occurred_at": "2026-08-21T00:00:00Z"},
        ]
    ).to_sql("custom_events", engine, index=False)

    source = DatabaseInputSource(
        {"database_url": TEST_DATABASE_URL, "events_query": 'SELECT * FROM "custom_events"'}
    )
    rows = source.get_events_for_user("u1", limit=10)

    assert list(rows["item_id"]) == ["i1"]


def test_database_get_user_from_table():
    engine = create_engine(TEST_DATABASE_URL)
    pd.DataFrame([{"user_id": "u1", "region_slug": "lazio"}]).to_sql("users", engine, index=False)

    source = DatabaseInputSource({"database_url": TEST_DATABASE_URL})

    assert source.get_user("u1")["region_slug"] == "lazio"
    assert source.get_user("ghost") is None


def test_applied_events_table_compiles_for_mysql(tmp_path) -> None:
    sink = DatabaseOutputSink({"database_url": f"sqlite+pysqlite:///{tmp_path / 'out.db'}"})
    ddl = str(CreateTable(sink._applied_events_table()).compile(dialect=mysql.dialect()))
    assert "event_key VARCHAR(64)" in ddl


def test_applied_events_index_name_fits_mysql_for_a_long_table_name(tmp_path) -> None:
    sink = DatabaseOutputSink(
        {"database_url": f"sqlite+pysqlite:///{tmp_path / 'out.db'}", "applied_events_table": "t" * 64}
    )
    [index] = sink._applied_events_table().indexes
    assert [column.name for column in index.columns] == ["applied_at"]
    assert len(str(index.name)) <= 64


def test_manifest_columns_are_added_with_dialect_quoting(monkeypatch) -> None:
    from cicerone.io import db_store

    engine = RecordingConnection(mysql.dialect())
    monkeypatch.setattr(db_store, "inspect", lambda _engine: FakeInspector(columns=("generated_at",)))
    db_store._add_missing_manifest_columns(engine, "cicerone_manifests", {"generated_at": "x", "n_events": 1})
    assert engine.sql == ["ALTER TABLE cicerone_manifests ADD COLUMN n_events BIGINT"]


@pytest.mark.parametrize(
    ("dialect", "statement"),
    [
        (mysql.dialect(), "DELETE FROM recommendations"),
        (mariadb.MariaDBDialect(), "DELETE FROM recommendations"),
        (postgresql.dialect(), "TRUNCATE TABLE recommendations"),
    ],
)
def test_full_write_empties_the_table_with_delete_only_on_mysql(dialect, statement, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from cicerone.io import db_store

    conn = RecordingConnection(dialect)
    monkeypatch.setattr(db_store, "inspect", lambda _conn: FakeInspector())
    db_store._clear_table_for_replace(conn, "recommendations")
    assert conn.sql == [statement]


def test_full_write_clear_falls_back_to_delete_and_raises_its_error(monkeypatch) -> None:
    from cicerone.io import db_store

    conn = RecordingConnection(postgresql.dialect())
    errors = {
        "TRUNCATE TABLE recommendations": NotSupportedError(
            "TRUNCATE", {}, Exception("cannot truncate a table referenced in a foreign key constraint")
        ),
        "DELETE FROM recommendations": OperationalError("DELETE", {}, Exception("lock wait timeout")),
    }

    def _fail(statement):  # type: ignore[no-untyped-def]
        conn.sql.append(str(statement))
        raise errors[str(statement)]

    monkeypatch.setattr(db_store, "inspect", lambda _conn: FakeInspector())
    monkeypatch.setattr(conn, "execute", _fail)
    with pytest.raises(OperationalError, match="lock wait timeout"):
        db_store._clear_table_for_replace(conn, "recommendations")
    assert conn.sql == ["TRUNCATE TABLE recommendations", "DELETE FROM recommendations"]


def test_full_write_clear_skips_a_missing_table(monkeypatch) -> None:
    from cicerone.io import db_store

    conn = RecordingConnection(postgresql.dialect())
    monkeypatch.setattr(db_store, "inspect", lambda _conn: FakeInspector(has_table=False))
    db_store._clear_table_for_replace(conn, "recommendations")
    assert conn.sql == []


@pytest.mark.parametrize("dialect", [sqlite.dialect(), postgresql.dialect()])
def test_applied_event_scope_ignores_the_table_name_case(tmp_path, dialect) -> None:  # type: ignore[no-untyped-def]
    sink = DatabaseOutputSink({"database_url": f"sqlite+pysqlite:///{tmp_path / 'out.db'}"})
    conn = RecordingConnection(dialect)
    assert sink._applied_scope(conn, "Recs") == sink._applied_scope(conn, "recs")
    assert conn.sql == []


@pytest.mark.parametrize("dialect", [mysql.dialect(), mariadb.MariaDBDialect()])
@pytest.mark.parametrize(("lower_case_table_names", "keeps_case"), [(0, True), (1, False), (2, False)])
def test_applied_event_scope_follows_mysql_lower_case_table_names(  # type: ignore[no-untyped-def]
    tmp_path, monkeypatch, dialect, lower_case_table_names, keeps_case
) -> None:
    sink = DatabaseOutputSink({"database_url": f"sqlite+pysqlite:///{tmp_path / 'out.db'}"})
    conn = RecordingConnection(dialect)

    def _server_setting(statement):  # type: ignore[no-untyped-def]
        conn.sql.append(str(statement))
        return SimpleNamespace(scalar_one=lambda: lower_case_table_names)

    monkeypatch.setattr(conn, "execute", _server_setting)
    assert (sink._applied_scope(conn, "Recs") != sink._applied_scope(conn, "recs")) is keeps_case
    assert conn.sql == ["SELECT @@lower_case_table_names"]


def test_applied_event_lookup_inspects_the_schema_once(tmp_path, monkeypatch) -> None:
    from cicerone.io import db_store

    sink = DatabaseOutputSink({"database_url": f"sqlite+pysqlite:///{tmp_path / 'out.db'}"})
    rows = pd.DataFrame([{"user_id": "u1", "item_id": "i1", "rank": 1, "score": 1.0, "source": "popular"}])
    sink.replace_recommendations_for_users(rows, user_ids=["u1"], applied_keys=["k1"])
    real_inspect = db_store.inspect
    calls: list[object] = []

    def _counting_inspect(target):  # type: ignore[no-untyped-def]
        calls.append(target)
        return real_inspect(target)

    monkeypatch.setattr(db_store, "inspect", _counting_inspect)
    assert sink.applied_event_keys(["k1"]) == {"k1"}
    assert sink.applied_event_keys(["k1", "k2"]) == {"k1"}
    assert len(calls) <= 1


@pytest.mark.parametrize(
    "options",
    [
        {"applied_events_table": "recommendations"},
        {"recommendations_table": "custom_recs", "applied_events_table": "Custom_Recs"},
    ],
)
def test_applied_events_table_must_not_reuse_another_output_table(tmp_path, options) -> None:
    with pytest.raises(ValueError, match="already used by another output table"):
        DatabaseOutputSink({"database_url": f"sqlite+pysqlite:///{tmp_path / 'out.db'}", **options})


def test_a_manifest_column_added_concurrently_does_not_fail_the_write(tmp_path, monkeypatch) -> None:
    from cicerone.io import db_store

    url = f"sqlite+pysqlite:///{tmp_path / 'out.db'}"
    sink = DatabaseOutputSink({"database_url": url})
    sink.write_manifest({"generated_at": "2026-01-01T00:00:00+00:00"})
    with create_engine(url).begin() as conn:
        conn.execute(text("ALTER TABLE recommendation_runs ADD COLUMN n_events BIGINT"))
    real_inspect = db_store.inspect
    calls = {"n": 0}

    class _StaleInspector:
        def __init__(self, inner) -> None:  # type: ignore[no-untyped-def]
            self._inner = inner

        def has_table(self, table):  # type: ignore[no-untyped-def]
            return self._inner.has_table(table)

        def get_columns(self, table):  # type: ignore[no-untyped-def]
            return [column for column in self._inner.get_columns(table) if column["name"] != "n_events"]

    def _inspect(target):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        inner = real_inspect(target)
        return _StaleInspector(inner) if calls["n"] == 1 else inner

    monkeypatch.setattr(db_store, "inspect", _inspect)
    db_store._add_missing_manifest_columns(
        sink._engine, "recommendation_runs", {"generated_at": "x", "n_events": 1}
    )
    assert calls["n"] == 2


def test_a_concurrently_created_applied_events_table_does_not_fail_the_write(tmp_path, monkeypatch) -> None:
    sink = DatabaseOutputSink({"database_url": f"sqlite+pysqlite:///{tmp_path / 'out.db'}"})
    real_create = Table.create

    applied_name = sink._applied_events_table().name

    def _create_then_lose_the_race(table, bind=None, checkfirst=False):  # type: ignore[no-untyped-def]
        real_create(table, bind, checkfirst=checkfirst)
        if table.name == applied_name:
            raise OperationalError("CREATE TABLE", {}, Exception("table already exists"))

    monkeypatch.setattr(Table, "create", _create_then_lose_the_race)
    rows = pd.DataFrame([{"user_id": "u1", "item_id": "i1", "rank": 1, "score": 1.0, "source": "popular"}])
    assert sink.replace_recommendations_for_users(rows, user_ids=["u1"], applied_keys=["k1"]) == 1
    assert sink.applied_event_keys(["k1"]) == {"k1"}


def test_a_failed_full_write_keeps_the_rows_and_the_replay_keys(tmp_path, monkeypatch) -> None:
    sink = DatabaseOutputSink({"database_url": f"sqlite+pysqlite:///{tmp_path / 'out.db'}"})
    rows = pd.DataFrame([{"user_id": "u1", "item_id": "i1", "rank": 1, "score": 1.0, "source": "popular"}])
    sink.replace_recommendations_for_users(rows, user_ids=["u1"], applied_keys=["k1"])

    def _insert_fails(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise OSError("insert failed")

    monkeypatch.setattr(pd.DataFrame, "to_sql", _insert_fails)
    with pytest.raises(OSError, match="insert failed"):
        sink.write_recommendations(rows)
    monkeypatch.undo()
    assert sink.applied_event_keys(["k1"]) == {"k1"}
    with sink._engine.connect() as conn:
        assert conn.execute(text("SELECT user_id, item_id FROM recommendations")).all() == [("u1", "i1")]


@pytest.mark.parametrize(
    ("dialect", "kind"),
    [
        (mysql.dialect(), "LONGBLOB"),
        (mariadb.MariaDBDialect(), "LONGBLOB"),
        (postgresql.dialect(), "BYTEA"),
        (sqlite.dialect(), "BLOB"),
    ],
)
def test_model_artifact_payload_type_by_dialect(dialect, kind) -> None:
    table = DatabaseOutputSink({"database_url": TEST_DATABASE_URL})._model_artifacts_table()
    assert f"payload {kind} NOT NULL" in str(CreateTable(table).compile(dialect=dialect))


def test_model_artifact_over_64_kb_roundtrips_on_every_backend(track_db_output) -> None:
    sink = DatabaseOutputSink(track_db_output.options)
    payload = bytes(range(256)) * 1024
    sink.write_model_artifact(payload)
    assert sink.read_model_artifact() == payload
    token = sink.model_artifact_fingerprint()
    assert sink.replace_model_artifact_if(payload * 2, token) is True
    assert sink.read_model_artifact() == payload * 2


def test_model_artifact_written_at_keeps_microseconds_on_mysql_and_mariadb() -> None:
    table = DatabaseOutputSink({"database_url": TEST_DATABASE_URL})._model_artifacts_table()
    for dialect in (mysql.dialect(), mariadb.MariaDBDialect()):
        assert "written_at DATETIME(6) NOT NULL" in str(CreateTable(table).compile(dialect=dialect))


def test_model_artifact_writes_in_the_same_second_are_distinguished_on_every_backend(
    track_db_output, monkeypatch
) -> None:
    stamps = iter(datetime(2026, 8, 28, 3, 0, 0, microsecond, UTC) for microsecond in (100_000, 200_000))

    class _Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return next(stamps)

    monkeypatch.setattr("cicerone.io.db_store.datetime", _Clock)
    sink = DatabaseOutputSink(track_db_output.options)
    sink.write_model_artifact(b"first")
    token = sink.model_artifact_fingerprint()
    sink.write_model_artifact(b"second")
    assert sink.model_artifact_fingerprint() != token
    assert sink.replace_model_artifact_if(b"stale", token) is False
    assert sink.read_model_artifact() == b"second"
