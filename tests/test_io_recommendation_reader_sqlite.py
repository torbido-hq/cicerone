"""SQLite smoke coverage for DB recommendation reader SQL (no TEST_DATABASE_URL)."""

from __future__ import annotations

import logging
import sqlite3
import threading
import time

import pandas as pd
import pytest
from sqlalchemy import Connection, create_engine, event, text
from sqlalchemy.exc import OperationalError, SQLAlchemyError
from support.fakes import patch_module_ref, raising
from support.waits import WAIT_SECONDS

from cicerone.io.db_recommendation_reader import DbRecommendationReader
from cicerone.io.db_store import DatabaseOutputSink
from cicerone.io.replace_users import RecommendationSchemaError
from cicerone.locks import LockLostError, WriteFence


def _sqlite_url(tmp_path) -> str:
    return f"sqlite+pysqlite:///{tmp_path / 'cicerone.db'}"


def test_sqlite_db_reader_cold_start_prefers_popular(tmp_path):
    url = _sqlite_url(tmp_path)
    sink = DatabaseOutputSink({"database_url": url})
    sink.write_recommendations(
        pd.DataFrame(
            [
                {
                    "user_id": "z_user",
                    "item_id": "i1",
                    "rank": 1,
                    "score": 0.9,
                    "source": "popular_fallback",
                },
                {
                    "user_id": "a_user",
                    "item_id": "i9",
                    "rank": 1,
                    "score": 0.4,
                    "source": "latest",
                },
            ]
        )
    )

    reader = DbRecommendationReader({"database_url": url})
    cold = reader.get_cold_start_fallback(k=1)
    assert list(cold["item_id"]) == ["i1"]
    assert list(cold["user_id"]) == ["z_user"]


def test_sqlite_db_reader_cold_start_missing_source_column(tmp_path):
    url = _sqlite_url(tmp_path)
    engine = create_engine(url)
    pd.DataFrame([{"user_id": "z_user", "item_id": "i1", "rank": 1, "score": 0.9}]).to_sql(
        "recommendations", engine, index=False, if_exists="replace"
    )

    reader = DbRecommendationReader({"database_url": url})
    cold = reader.get_cold_start_fallback(k=1)

    assert isinstance(cold, pd.DataFrame)
    assert cold.empty


def test_sqlite_db_reader_get_recommendations_and_items(tmp_path):
    url = _sqlite_url(tmp_path)
    sink = DatabaseOutputSink({"database_url": url})
    sink.write_recommendations(
        pd.DataFrame(
            [
                {"user_id": "u1", "item_id": "i2", "rank": 2, "score": 0.5, "source": "personalized"},
                {"user_id": "u1", "item_id": "i1", "rank": 1, "score": 0.9, "source": "personalized"},
            ]
        )
    )
    sink.write_items_snapshot(
        pd.DataFrame([{"item_id": "i1", "category": "beer", "published": True, "in_stock": True}])
    )

    reader = DbRecommendationReader({"database_url": url})
    assert list(reader.get_recommendations("u1", k=2)["item_id"]) == ["i1", "i2"]
    items = reader.get_items()
    assert items is not None
    assert list(items["item_id"]) == ["i1"]


def test_sqlite_db_reader_projects_configured_item_columns(tmp_path):
    url = _sqlite_url(tmp_path)
    sink = DatabaseOutputSink({"database_url": url})
    sink.write_items_snapshot(
        pd.DataFrame(
            [
                {
                    "item_id": "i1",
                    "category": "beer",
                    "published": True,
                    "in_stock": True,
                    "note": "keep off the cache",
                }
            ]
        )
    )
    reader = DbRecommendationReader({"database_url": url})
    reader.configure_item_filters(category_column="category", availability_filters=["published"])
    items = reader.get_items()
    assert items is not None
    assert set(items.columns) == {"item_id", "category", "published"}


def test_sqlite_db_reader_keeps_items_on_pandas_database_error(tmp_path, monkeypatch):
    from pandas.errors import DatabaseError

    url = _sqlite_url(tmp_path)
    sink = DatabaseOutputSink({"database_url": url})
    sink.write_recommendations(
        pd.DataFrame([{"user_id": "u1", "item_id": "i1", "rank": 1, "score": 0.9, "source": "personalized"}])
    )
    sink.write_items_snapshot(pd.DataFrame([{"item_id": "i1", "category": "beer", "published": True}]))
    reader = DbRecommendationReader({"database_url": url})
    assert list(reader.get_items()["item_id"]) == ["i1"]
    version_before = reader.items_version()

    boom = raising(DatabaseError("no such table: recommendation_items"))
    patch_module_ref(monkeypatch, "cicerone.io.db_recommendation_reader.pd", read_sql=boom)
    reader.refresh()
    assert boom.calls >= 1
    assert list(reader.get_items()["item_id"]) == ["i1"]
    assert reader.items_version() == version_before


def test_sqlite_db_reader_lists_variants_on_pandas_database_error(tmp_path, monkeypatch):
    from pandas.errors import DatabaseError

    url = _sqlite_url(tmp_path)
    sink = DatabaseOutputSink({"database_url": url})
    sink.write_recommendations(
        pd.DataFrame(
            [
                {
                    "user_id": "u1",
                    "item_id": "i1",
                    "rank": 1,
                    "score": 0.9,
                    "source": "personalized",
                    "variant": "control",
                }
            ]
        )
    )
    reader = DbRecommendationReader({"database_url": url})

    def boom(*_args, **_kwargs):
        raise DatabaseError("connection reset")

    patch_module_ref(monkeypatch, "cicerone.io.db_recommendation_reader.pd", read_sql=boom)
    assert reader.present_variant_names() is None


def test_sqlite_db_reader_assigned_variant_pandas_database_error_reraises(tmp_path, monkeypatch):
    from pandas.errors import DatabaseError

    url = _sqlite_url(tmp_path)
    sink = DatabaseOutputSink({"database_url": url})
    sink.write_recommendations(
        pd.DataFrame(
            [
                {
                    "user_id": "u1",
                    "item_id": "i1",
                    "rank": 1,
                    "score": 0.9,
                    "source": "personalized",
                    "variant": "control",
                }
            ]
        )
    )
    reader = DbRecommendationReader({"database_url": url})

    def boom(*_args, **_kwargs):
        raise DatabaseError("connection reset")

    patch_module_ref(monkeypatch, "cicerone.io.db_recommendation_reader.pd", read_sql=boom)
    with pytest.raises(DatabaseError, match="connection reset"):
        reader.get_recommendations("u1", k=1, variant="control")


def test_sqlite_db_reader_cold_start_pandas_database_error_returns_empty(tmp_path, monkeypatch):
    from pandas.errors import DatabaseError

    url = _sqlite_url(tmp_path)
    sink = DatabaseOutputSink({"database_url": url})
    sink.write_recommendations(
        pd.DataFrame(
            [
                {
                    "user_id": "regular_user",
                    "item_id": "i1",
                    "rank": 1,
                    "score": 0.9,
                    "source": "popular_fallback",
                }
            ]
        )
    )
    reader = DbRecommendationReader({"database_url": url})
    original = pd.read_sql

    def fake_read_sql(sql, *args, **kwargs):
        if ":popular" in str(sql):
            raise DatabaseError("connection reset")
        return original(sql, *args, **kwargs)

    patch_module_ref(monkeypatch, "cicerone.io.db_recommendation_reader.pd", read_sql=fake_read_sql)
    assert reader.get_cold_start_fallback(k=1).empty


def test_sqlite_clear_table_for_replace_falls_back_to_delete(tmp_path):
    url = _sqlite_url(tmp_path)
    sink = DatabaseOutputSink({"database_url": url})
    frame = pd.DataFrame(
        [{"user_id": "u1", "item_id": "i1", "rank": 1, "score": 0.9, "source": "personalized"}]
    )
    sink.write_recommendations(frame)
    sink.write_recommendations(frame)  # second write must replace, not duplicate
    engine = create_engine(url)
    count = pd.read_sql(text('SELECT COUNT(*) AS n FROM "recommendations"'), engine).iloc[0]["n"]
    assert int(count) == 1


@pytest.mark.parametrize(
    ("write", "table"),
    [("write_recommendations", "recommendations"), ("write_items_snapshot", "recommendation_items")],
)
def test_sqlite_full_write_keeps_old_rows_and_keys_when_the_delete_fails(tmp_path, monkeypatch, write, table):
    sink = DatabaseOutputSink({"database_url": _sqlite_url(tmp_path)})
    rows = pd.DataFrame([{"user_id": "u1", "item_id": "i1", "rank": 1, "score": 0.9, "source": "popular"}])
    sink.replace_recommendations_for_users(rows, user_ids=["u1"], applied_keys=["k1"])
    sink.write_items_snapshot(pd.DataFrame([{"item_id": "i1"}]))
    real_execute = Connection.execute

    def _execute(conn, statement, *args, **kwargs):  # type: ignore[no-untyped-def]
        if str(statement) == f"DELETE FROM {table}":
            raise OperationalError(str(statement), {}, Exception("database is locked"))
        return real_execute(conn, statement, *args, **kwargs)

    monkeypatch.setattr(Connection, "execute", _execute)
    with pytest.raises(OperationalError, match="database is locked"):
        getattr(sink, write)(rows)
    monkeypatch.undo()
    assert sink.applied_event_keys(["k1"]) == {"k1"}
    count = pd.read_sql(text(f'SELECT COUNT(*) AS n FROM "{table}"'), sink._engine).iloc[0]["n"]
    assert int(count) == 1


def test_sqlite_replace_recommendations_for_users(tmp_path):
    url = _sqlite_url(tmp_path)
    sink = DatabaseOutputSink({"database_url": url})
    sink.write_recommendations(
        pd.DataFrame(
            [
                {"user_id": "u1", "item_id": "old", "rank": 1, "score": 0.9, "source": "personalized"},
                {"user_id": "u2", "item_id": "keep", "rank": 1, "score": 0.8, "source": "personalized"},
            ]
        )
    )
    sink.replace_recommendations_for_users(
        pd.DataFrame([{"user_id": "u1", "item_id": "new", "rank": 1, "score": 1.0, "source": "incremental"}]),
        user_ids=["u1"],
    )
    engine = create_engine(url)
    stored = pd.read_sql(text('SELECT user_id, item_id FROM "recommendations" ORDER BY user_id'), engine)
    assert list(zip(stored["user_id"], stored["item_id"], strict=True)) == [("u1", "new"), ("u2", "keep")]
    assert sink.replace_recommendations_for_users(pd.DataFrame(), user_ids=["u1"]) == 1
    stored = pd.read_sql(text('SELECT user_id FROM "recommendations"'), engine)
    assert list(stored["user_id"]) == ["u2"]
    assert sink.replace_recommendations_for_users(pd.DataFrame(), user_ids=[]) == 0


def test_sqlite_replace_recommendations_creates_table_when_missing(tmp_path, caplog):
    url = _sqlite_url(tmp_path)
    sink = DatabaseOutputSink({"database_url": url})
    with caplog.at_level(logging.WARNING):
        sink.replace_recommendations_for_users(
            pd.DataFrame(
                [{"user_id": "u1", "item_id": "i1", "rank": 1, "score": 1.0, "source": "incremental"}]
            ),
            user_ids=["u1"],
        )
    assert any("delete skipped" in record.getMessage().lower() for record in caplog.records)
    engine = create_engine(url)
    stored = pd.read_sql(text('SELECT user_id, item_id FROM "recommendations"'), engine)
    assert list(zip(stored["user_id"], stored["item_id"], strict=True)) == [("u1", "i1")]


def test_sqlite_replace_recommendations_schema_mismatch(tmp_path, caplog):
    url = _sqlite_url(tmp_path)
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(
            text("CREATE TABLE recommendations (item_id TEXT, rank INTEGER, score REAL, source TEXT)")
        )
        conn.execute(text("INSERT INTO recommendations VALUES ('old', 1, 0.1, 'x')"))
    sink = DatabaseOutputSink({"database_url": url})
    with caplog.at_level(logging.WARNING), pytest.raises(RecommendationSchemaError, match="schema mismatch"):
        sink.replace_recommendations_for_users(
            pd.DataFrame(
                [{"user_id": "u1", "item_id": "i1", "rank": 1, "score": 1.0, "source": "incremental"}]
            ),
            user_ids=["u1"],
        )
    assert any("delete skipped" in record.getMessage().lower() for record in caplog.records)
    stored = pd.read_sql(text("SELECT item_id FROM recommendations"), engine)
    assert list(stored["item_id"]) == ["old"]


def test_sqlite_write_recommendations_missing_optional_columns(tmp_path):
    url = _sqlite_url(tmp_path)
    engine = create_engine(url)
    pd.DataFrame(
        [{"user_id": "u1", "item_id": "i1", "rank": 1, "score": 0.9, "source": "personalized"}]
    ).to_sql("recommendations", engine, index=False, if_exists="replace")
    sink = DatabaseOutputSink({"database_url": url})
    with pytest.raises(RecommendationSchemaError, match="ALTER TABLE"):
        sink.write_recommendations(
            pd.DataFrame(
                [
                    {
                        "user_id": "u1",
                        "item_id": "i1",
                        "rank": 1,
                        "score": 1.0,
                        "source": "personalized",
                        "variant": "control",
                        "reasons": "[]",
                    }
                ]
            )
        )


def test_sqlite_db_reader_filters_variant(tmp_path):
    url = _sqlite_url(tmp_path)
    sink = DatabaseOutputSink({"database_url": url})
    sink.write_recommendations(
        pd.DataFrame(
            [
                {
                    "user_id": "u1",
                    "item_id": "control-item",
                    "rank": 1,
                    "score": 0.9,
                    "source": "personalized",
                    "variant": "control",
                },
                {
                    "user_id": "u1",
                    "item_id": "treatment-item",
                    "rank": 1,
                    "score": 0.8,
                    "source": "personalized",
                    "variant": "treatment",
                },
            ]
        )
    )
    reader = DbRecommendationReader({"database_url": url})
    assert list(reader.get_recommendations("u1", k=10, variant="treatment")["item_id"]) == ["treatment-item"]
    collapsed = reader.get_recommendations("u1", k=10)
    assert list(collapsed["item_id"]) == ["control-item"]


def test_sqlite_db_reader_keeps_variant_filter_when_inspect_fails(tmp_path, monkeypatch):
    url = _sqlite_url(tmp_path)
    sink = DatabaseOutputSink({"database_url": url})
    sink.write_recommendations(
        pd.DataFrame(
            [
                {
                    "user_id": "u1",
                    "item_id": "control-item",
                    "rank": 1,
                    "score": 0.9,
                    "source": "personalized",
                    "variant": "control",
                },
                {
                    "user_id": "u1",
                    "item_id": "treatment-item",
                    "rank": 1,
                    "score": 0.8,
                    "source": "personalized",
                    "variant": "treatment",
                },
            ]
        )
    )
    reader = DbRecommendationReader({"database_url": url})
    reader._variant_supported = None

    def boom(*_args, **_kwargs):
        raise SQLAlchemyError("inspect down")

    monkeypatch.setattr("cicerone.io.db_recommendation_reader.inspect", boom)
    rows = reader.get_recommendations("u1", k=10, variant="treatment")
    assert list(rows["item_id"]) == ["treatment-item"]
    assert list(rows["variant"]) == ["treatment"]
    assert reader._variant_supported is None


def test_sqlite_db_reader_inspect_propagates_unexpected_errors(tmp_path, monkeypatch):
    url = _sqlite_url(tmp_path)
    sink = DatabaseOutputSink({"database_url": url})
    sink.write_recommendations(
        pd.DataFrame(
            [
                {
                    "user_id": "u1",
                    "item_id": "control-item",
                    "rank": 1,
                    "score": 0.9,
                    "source": "personalized",
                    "variant": "control",
                }
            ]
        )
    )
    reader = DbRecommendationReader({"database_url": url})
    reader._variant_supported = None

    class Boom(Exception):
        pass

    monkeypatch.setattr(
        "cicerone.io.db_recommendation_reader.inspect",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(Boom("bug")),
    )
    with pytest.raises(Boom, match="bug"):
        reader.get_recommendations("u1", k=10, variant="treatment")


def test_sqlite_db_reader_skips_distinct_when_unassigned(tmp_path, monkeypatch):
    url = _sqlite_url(tmp_path)
    sink = DatabaseOutputSink({"database_url": url})
    sink.write_recommendations(
        pd.DataFrame(
            [
                {
                    "user_id": "u1",
                    "item_id": "control-item",
                    "rank": 1,
                    "score": 0.9,
                    "source": "personalized",
                    "variant": "control",
                },
                {
                    "user_id": "u1",
                    "item_id": "treatment-item",
                    "rank": 1,
                    "score": 0.8,
                    "source": "personalized",
                    "variant": "treatment",
                },
            ]
        )
    )
    reader = DbRecommendationReader({"database_url": url})
    seen: list[str] = []
    original = pd.read_sql

    def tracking(sql, *args, **kwargs):
        seen.append(str(sql))
        return original(sql, *args, **kwargs)

    patch_module_ref(monkeypatch, "cicerone.io.db_recommendation_reader.pd", read_sql=tracking)
    rows = reader.get_recommendations("u1", k=10)
    assert list(rows["item_id"]) == ["control-item"]
    assert not any("DISTINCT" in sql.upper() for sql in seen)
    assert any(":fallback" in sql and "LIMIT" in sql.upper() for sql in seen)


def test_sqlite_db_reader_unassigned_picks_control_before_limit(tmp_path):
    url = _sqlite_url(tmp_path)
    sink = DatabaseOutputSink({"database_url": url})
    sink.write_recommendations(
        pd.DataFrame(
            [
                {
                    "user_id": "u1",
                    "item_id": "treatment-item",
                    "rank": 1,
                    "score": 0.9,
                    "source": "personalized",
                    "variant": "treatment",
                },
                {
                    "user_id": "u1",
                    "item_id": "control-item",
                    "rank": 2,
                    "score": 0.8,
                    "source": "personalized",
                    "variant": "control",
                },
            ]
        )
    )
    reader = DbRecommendationReader({"database_url": url})
    rows = reader.get_recommendations("u1", k=1)
    assert list(rows["item_id"]) == ["control-item"]
    assert reader.present_variant_names() == ("control", "treatment")


def test_sqlite_db_reader_missing_variant_column_falls_back(tmp_path):
    url = _sqlite_url(tmp_path)
    engine = create_engine(url)
    pd.DataFrame(
        [{"user_id": "u1", "item_id": "i1", "rank": 1, "score": 0.9, "source": "personalized"}]
    ).to_sql("recommendations", engine, index=False, if_exists="replace")
    reader = DbRecommendationReader({"database_url": url})
    assert list(reader.get_recommendations("u1", k=10, variant="treatment")["item_id"]) == ["i1"]
    other = DbRecommendationReader({"database_url": url})
    assert list(other.get_recommendations("u1", k=10)["item_id"]) == ["i1"]


def _raise_on_variant_sql(original, variant_queries: dict[str, int]):
    from sqlalchemy.exc import ProgrammingError

    def fake_read_sql(sql, *args, **kwargs):
        params = kwargs.get("params") or {}
        if params.get("variant") is not None or ":variant" in str(sql):
            variant_queries["n"] += 1
            raise ProgrammingError("SELECT", {}, Exception("column variant does not exist"))
        return original(sql, *args, **kwargs)

    return fake_read_sql


def test_sqlite_db_reader_caches_missing_variant_after_query_error(tmp_path, monkeypatch):
    url = _sqlite_url(tmp_path)
    engine = create_engine(url)
    pd.DataFrame(
        [{"user_id": "u1", "item_id": "i1", "rank": 1, "score": 0.9, "source": "personalized"}]
    ).to_sql("recommendations", engine, index=False, if_exists="replace")
    reader = DbRecommendationReader({"database_url": url})
    reader._variant_supported = True
    variant_queries = {"n": 0}
    patch_module_ref(
        monkeypatch,
        "cicerone.io.db_recommendation_reader.pd",
        read_sql=_raise_on_variant_sql(pd.read_sql, variant_queries),
    )
    assert list(reader.get_recommendations("u1", k=10, variant="treatment")["item_id"]) == ["i1"]
    assert reader._variant_supported is False
    assert list(reader.get_recommendations("u1", k=10, variant="treatment")["item_id"]) == ["i1"]
    assert variant_queries["n"] == 1


def test_sqlite_db_reader_cold_start_caches_missing_variant_after_query_error(tmp_path, monkeypatch):
    url = _sqlite_url(tmp_path)
    engine = create_engine(url)
    pd.DataFrame(
        [
            {
                "user_id": "z_user",
                "item_id": "i1",
                "rank": 1,
                "score": 0.9,
                "source": "popular_fallback",
            }
        ]
    ).to_sql("recommendations", engine, index=False, if_exists="replace")
    reader = DbRecommendationReader({"database_url": url})
    reader._variant_supported = True
    variant_queries = {"n": 0}
    patch_module_ref(
        monkeypatch,
        "cicerone.io.db_recommendation_reader.pd",
        read_sql=_raise_on_variant_sql(pd.read_sql, variant_queries),
    )
    cold = reader.get_cold_start_fallback(k=1, variant="treatment")
    assert list(cold["item_id"]) == ["i1"]
    assert reader._variant_supported is False
    assert list(reader.get_cold_start_fallback(k=1, variant="treatment")["item_id"]) == ["i1"]
    assert variant_queries["n"] == 1


def test_sqlite_db_reader_unassigned_probe_error_falls_back(tmp_path, monkeypatch):
    url = _sqlite_url(tmp_path)
    sink = DatabaseOutputSink({"database_url": url})
    sink.write_recommendations(
        pd.DataFrame(
            [
                {
                    "user_id": "u1",
                    "item_id": "control-item",
                    "rank": 1,
                    "score": 0.9,
                    "source": "personalized",
                    "variant": "control",
                }
            ]
        )
    )
    reader = DbRecommendationReader({"database_url": url})
    original = pd.read_sql

    def fake_read_sql(sql, *args, **kwargs):
        if ":fallback" in str(sql):
            raise SQLAlchemyError("prefer leftover down")
        return original(sql, *args, **kwargs)

    patch_module_ref(monkeypatch, "cicerone.io.db_recommendation_reader.pd", read_sql=fake_read_sql)
    rows = reader.get_recommendations("u1", k=10)
    assert list(rows["item_id"]) == ["control-item"]


def test_sqlite_db_reader_does_not_cache_unrelated_missing_column(tmp_path, monkeypatch):
    from sqlalchemy.exc import ProgrammingError

    url = _sqlite_url(tmp_path)
    engine = create_engine(url)
    pd.DataFrame(
        [{"user_id": "u1", "item_id": "i1", "rank": 1, "score": 0.9, "source": "personalized"}]
    ).to_sql("recommendations", engine, index=False, if_exists="replace")
    reader = DbRecommendationReader({"database_url": url})
    reader._variant_supported = True
    original = pd.read_sql

    def fake_read_sql(sql, *args, **kwargs):
        params = kwargs.get("params") or {}
        if params.get("variant") is not None or ":variant" in str(sql):
            raise ProgrammingError("SELECT", {}, Exception('column "user_id" does not exist'))
        return original(sql, *args, **kwargs)

    patch_module_ref(monkeypatch, "cicerone.io.db_recommendation_reader.pd", read_sql=fake_read_sql)
    with pytest.raises(ProgrammingError, match="user_id"):
        reader.get_recommendations("u1", k=10, variant="treatment")
    assert reader._variant_supported is True


def test_sqlite_write_manifest_skips_newer_row(tmp_path):
    url = _sqlite_url(tmp_path)
    sink = DatabaseOutputSink({"database_url": url})
    assert (
        sink.write_manifest(
            {
                "generated_at": "2099-01-01T00:00:00+00:00",
                "status": "success",
                "last_incremental_at": "2099-01-01T00:00:00+00:00",
            }
        )
        is True
    )
    assert (
        sink.write_manifest(
            {"generated_at": "2026-01-01T00:00:00+00:00", "status": "failed"},
            skip_if_newer_than="2026-01-01T00:00:00+00:00",
        )
        is False
    )
    engine = create_engine(url)
    stored = pd.read_sql("SELECT generated_at, status FROM recommendation_runs", engine)
    assert list(stored["status"]) == ["success"]


def test_sqlite_write_manifest_skips_on_newer_incremental_stamp_alone(tmp_path):
    sink = DatabaseOutputSink({"database_url": _sqlite_url(tmp_path)})
    stored = {"generated_at": "2020-01-01T00:00:00+00:00", "last_incremental_at": "2099-01-01T00:00:00+00:00"}
    assert sink.write_manifest(stored) is True
    assert sink.write_manifest({"status": "failed"}, skip_if_newer_than="2026-01-01T00:00:00+00:00") is False


def test_sqlite_write_manifest_skips_on_newer_datetime_column(tmp_path):
    url = _sqlite_url(tmp_path)
    with create_engine(url).begin() as conn:
        conn.execute(text("CREATE TABLE recommendation_runs (generated_at DATETIME)"))
        conn.execute(text("INSERT INTO recommendation_runs VALUES ('2099-01-01 00:00:00.000000')"))
    sink = DatabaseOutputSink({"database_url": url})
    assert sink.write_manifest({"status": "failed"}, skip_if_newer_than="2026-01-01T00:00:00+00:00") is False


def test_sqlite_db_sink_fence_rejects_writes(tmp_path):
    url = _sqlite_url(tmp_path)
    owned = {"v": True}
    sink = DatabaseOutputSink(
        {"database_url": url},
        fence=WriteFence(None, lambda: owned["v"], "events apply lock lost before write", "apply"),
    )
    recs = pd.DataFrame([{"user_id": "u1", "item_id": "i1", "rank": 1, "score": 0.9, "source": "latest"}])
    sink.write_recommendations(recs)
    owned["v"] = False
    with pytest.raises(LockLostError, match="events apply lock lost"):
        sink.write_manifest({"status": "success"})
    with pytest.raises(LockLostError, match="events apply lock lost"):
        sink.replace_recommendations_for_users(recs, user_ids=["u1"])
    with pytest.raises(LockLostError, match="events apply lock lost"):
        sink.write_items_snapshot(pd.DataFrame([{"item_id": "i1"}]))
    with pytest.raises(LockLostError, match="events apply lock lost"):
        sink.write_model_artifact(b"x")


def test_sqlite_db_reader_refresh_reports_a_failed_items_reload(tmp_path, monkeypatch):
    from sqlalchemy.exc import TimeoutError as PoolTimeout

    url = _sqlite_url(tmp_path)
    reader = DbRecommendationReader({"database_url": url})
    assert reader.refresh() is True

    def _read_fails(*_args, **_kwargs):
        raise PoolTimeout("pool exhausted")

    patch_module_ref(monkeypatch, "cicerone.io.db_recommendation_reader.pd", read_sql=_read_fails)
    assert reader.refresh() is False


def test_sqlite_incremental_write_keeps_old_rows_when_the_insert_fails(tmp_path, monkeypatch):
    sink = DatabaseOutputSink({"database_url": _sqlite_url(tmp_path)})
    rows = pd.DataFrame([{"user_id": "u1", "item_id": "old", "rank": 1, "score": 0.9, "source": "latest"}])
    sink.write_recommendations(rows)
    with monkeypatch.context() as patch:
        patch.setattr(pd.DataFrame, "to_sql", raising(OSError("disk full")))
        with pytest.raises(OSError, match="disk full"):
            sink.replace_recommendations_for_users(rows.assign(item_id="new"), user_ids=["u1"])
    with sink._engine.connect() as conn:
        assert list(conn.execute(text("SELECT item_id FROM recommendations")).scalars()) == ["old"]


def test_sqlite_incremental_write_waits_for_another_writer(tmp_path):
    sink = DatabaseOutputSink({"database_url": _sqlite_url(tmp_path)})
    rows = pd.DataFrame([{"user_id": "u1", "item_id": "old", "rank": 1, "score": 0.9, "source": "latest"}])
    sink.write_recommendations(rows)
    other = sqlite3.connect(tmp_path / "cicerone.db", isolation_level=None, check_same_thread=False)
    other.execute("BEGIN IMMEDIATE")
    asking = threading.Event()
    event.listen(sink._engine, "before_cursor_execute", lambda *_args: asking.set())

    def release_once_the_write_is_waiting() -> None:
        assert asking.wait(WAIT_SECONDS)
        time.sleep(0.2)
        other.execute("COMMIT")

    thread = threading.Thread(target=release_once_the_write_is_waiting)
    thread.start()
    sink.replace_recommendations_for_users(rows.assign(item_id="new"), user_ids=["u1"])
    thread.join()
    other.close()
    with sink._engine.connect() as conn:
        assert list(conn.execute(text("SELECT item_id FROM recommendations")).scalars()) == ["new"]
