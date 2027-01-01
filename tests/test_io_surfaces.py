from __future__ import annotations

import pandas as pd
import pytest
from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.exc import IntegrityError, OperationalError

from cicerone.blending import LATEST_SOURCE, POPULAR_SOURCE
from cicerone.io.dataset_store import DatasetOutputSink
from cicerone.io.db_store import DatabaseOutputSink
from cicerone.io.surfaces import (
    SURFACE_FILES,
    latest_from_items,
    neighbors_from_events,
    popular_from_events,
    surfaces_stamp_payload,
)
from cicerone.io.surfaces_reader import DatasetSurfacesReader, DbSurfacesReader, similar_as_surface
from cicerone.locks import LockLostError, WriteFence


def test_popular_from_events_breaks_user_ties_by_event_count():
    events = pd.DataFrame(
        [
            {"user_id": "u1", "item_id": "a"},
            {"user_id": "u2", "item_id": "a"},
            {"user_id": "u1", "item_id": "a"},
            {"user_id": "u1", "item_id": "b"},
            {"user_id": "u2", "item_id": "b"},
        ]
    )
    frame = popular_from_events(events, 2)
    assert list(frame["item_id"]) == ["a", "b"]
    assert list(frame["score"]) == [2, 2]


def test_popular_from_events_ranks_by_distinct_users():
    events = pd.DataFrame(
        [
            {"user_id": "u1", "item_id": "a"},
            {"user_id": "u2", "item_id": "a"},
            {"user_id": "u1", "item_id": "b"},
            {"user_id": "u1", "item_id": "a"},
        ]
    )
    frame = popular_from_events(events, 2)
    assert list(frame["item_id"]) == ["a", "b"]
    assert frame.iloc[0]["source"] == POPULAR_SOURCE
    assert frame.iloc[0]["score"] == 2


def test_latest_from_items_uses_published_at():
    items = pd.DataFrame(
        [
            {"item_id": "old", "published_at": "2026-01-01T00:00:00Z"},
            {"item_id": "new", "published_at": "2026-09-01T00:00:00Z"},
        ]
    )
    frame = latest_from_items(items, 2)
    assert list(frame["item_id"]) == ["new", "old"]
    assert frame.iloc[0]["source"] == LATEST_SOURCE


def test_neighbors_from_events_caps_per_user_history():
    events = pd.DataFrame(
        [
            {"user_id": "u1", "item_id": f"i{n}", "occurred_at": f"2026-09-01T00:{n:02d}:00Z"}
            for n in range(30)
        ]
        + [{"user_id": "u2", "item_id": "i0"}, {"user_id": "u2", "item_id": "i1"}]
    )
    frame = neighbors_from_events(events, 3, history_cap=4)
    assert set(frame["item_id"]) <= {"i0", "i1", "i26", "i27", "i28", "i29"}
    assert frame.groupby("item_id").size().max() <= 3


def test_neighbors_from_events_scores_shared_users():
    events = pd.DataFrame(
        [
            {"user_id": "u1", "item_id": "a"},
            {"user_id": "u1", "item_id": "b"},
            {"user_id": "u2", "item_id": "a"},
            {"user_id": "u2", "item_id": "b"},
            {"user_id": "u2", "item_id": "c"},
            {"user_id": "u3", "item_id": "c"},
        ]
    )
    frame = neighbors_from_events(events, 2)
    a_neighbors = frame.loc[frame["item_id"] == "a"].sort_values("rank")
    assert list(a_neighbors["neighbor_id"])[0] == "b"


def test_surface_builders_drop_blank_ids():
    events = pd.DataFrame(
        [
            {"user_id": "u1", "item_id": "a"},
            {"user_id": None, "item_id": "b"},
            {"user_id": "u2", "item_id": float("nan")},
            {"user_id": "  ", "item_id": "c"},
            {"user_id": "u3", "item_id": "  "},
        ]
    )
    popular = popular_from_events(events, 5)
    assert list(popular["item_id"]) == ["a"]
    neighbors = neighbors_from_events(events, 3)
    assert neighbors.empty
    latest = latest_from_items(
        pd.DataFrame(
            [
                {"item_id": None, "published_at": "2026-09-01T00:00:00Z"},
                {"item_id": "  ", "published_at": "2026-09-02T00:00:00Z"},
                {"item_id": "keep", "published_at": "2026-09-03T00:00:00Z"},
            ]
        ),
        5,
    )
    assert list(latest["item_id"]) == ["keep"]


def test_surface_builders_empty_inputs():
    empty = pd.DataFrame()
    assert popular_from_events(empty, 5).empty
    assert latest_from_items(empty, 5).empty
    assert neighbors_from_events(empty, 5).empty
    assert popular_from_events(pd.DataFrame([{"item_id": "a"}]), 0).empty
    assert latest_from_items(pd.DataFrame([{"item_id": "a"}]), 5).empty
    assert neighbors_from_events(pd.DataFrame([{"item_id": "a"}]), 5).empty


def test_dataset_surfaces_reader_round_trip(tmp_path):
    options = {"storage_backend": "local", "path": str(tmp_path)}
    sink = DatasetOutputSink(options)
    sink.write_surfaces(
        popular=pd.DataFrame([{"item_id": "i1", "rank": 1, "score": 3.0, "source": "popular_fallback"}]),
        latest=pd.DataFrame([{"item_id": "i2", "rank": 1, "score": 2.0, "source": "latest"}]),
        neighbors=pd.DataFrame([{"item_id": "i1", "neighbor_id": "i2", "rank": 1, "score": 0.9}]),
    )
    reader = DatasetSurfacesReader(options)
    assert list(reader.get_popular(1)["item_id"]) == ["i1"]
    assert list(reader.get_latest(1)["item_id"]) == ["i2"]
    similar = similar_as_surface(reader.get_similar("i1", 5))
    assert list(similar["item_id"]) == ["i2"]
    assert reader.get_similar("missing", 5).empty
    reader.refresh()
    assert list(reader.get_popular(1)["item_id"]) == ["i1"]
    assert (tmp_path / "surfaces_stamp.json").is_file()
    many = reader.get_similar_many(["i1", "missing"], 5)
    assert list(similar_as_surface(many["i1"])["item_id"]) == ["i2"]
    assert many["missing"].empty


def test_dataset_surfaces_reader_get_similar_many_avoids_full_frame_copy(tmp_path, monkeypatch):
    options = {"storage_backend": "local", "path": str(tmp_path)}
    sink = DatasetOutputSink(options)
    sink.write_surfaces(
        popular=pd.DataFrame([{"item_id": "i1", "rank": 1, "score": 3.0, "source": "popular_fallback"}]),
        latest=pd.DataFrame([{"item_id": "i2", "rank": 1, "score": 2.0, "source": "latest"}]),
        neighbors=pd.DataFrame(
            [
                {"item_id": "i1", "neighbor_id": "i2", "rank": 1, "score": 0.9},
                {"item_id": "i1", "neighbor_id": "i3", "rank": 2, "score": 0.8},
            ]
        ),
    )
    reader = DatasetSurfacesReader(options)

    def boom(*_args, **_kwargs):
        raise AssertionError("full neighbors frame copy should not happen")

    monkeypatch.setattr(reader._neighbors, "copy", boom)
    many = reader.get_similar_many(["i1"], 2)
    assert list(many["i1"]["neighbor_id"]) == ["i2", "i3"]


def test_db_surfaces_reader_loads_session_neighbors_in_one_query(monkeypatch):
    reader = DbSurfacesReader({"database_url": "sqlite://"})
    calls: list[object] = []

    def one_shot(*_args, **_kwargs):
        calls.append(_kwargs.get("params"))
        return pd.DataFrame(
            [
                {"item_id": "i1", "neighbor_id": "a", "rank": 1, "score": 0.9},
                {"item_id": "i2", "neighbor_id": "b", "rank": 1, "score": 0.8},
                {"item_id": "i1", "neighbor_id": "c", "rank": 2, "score": 0.1},
            ]
        )

    monkeypatch.setattr(pd, "read_sql", one_shot)
    many = reader.get_similar_many(["i1", "i2"], 1)
    assert len(calls) == 1
    assert list(many["i1"]["neighbor_id"]) == ["a"]
    assert list(many["i2"]["neighbor_id"]) == ["b"]


def test_dataset_surfaces_reader_keeps_cache_when_stamp_mismatches(tmp_path):
    options = {"storage_backend": "local", "path": str(tmp_path)}
    sink = DatasetOutputSink(options)
    sink.write_surfaces(
        popular=pd.DataFrame([{"item_id": "i1", "rank": 1, "score": 3.0, "source": "popular_fallback"}]),
        latest=pd.DataFrame([{"item_id": "i2", "rank": 1, "score": 2.0, "source": "latest"}]),
        neighbors=pd.DataFrame([{"item_id": "i1", "neighbor_id": "i2", "rank": 1, "score": 0.9}]),
    )
    reader = DatasetSurfacesReader(options)
    sink.write_surfaces(
        popular=pd.DataFrame([{"item_id": "i9", "rank": 1, "score": 9.0, "source": "popular_fallback"}]),
        latest=pd.DataFrame([{"item_id": "i8", "rank": 1, "score": 1.0, "source": "latest"}]),
        neighbors=pd.DataFrame([{"item_id": "i9", "neighbor_id": "i8", "rank": 1, "score": 0.2}]),
    )
    (tmp_path / "popular.parquet").write_bytes((tmp_path / "latest.parquet").read_bytes())
    reader.refresh()
    assert list(reader.get_popular(1)["item_id"]) == ["i1"]
    assert list(reader.get_latest(1)["item_id"]) == ["i2"]


def test_dataset_surfaces_reader_keeps_cache_when_parquet_is_unreadable(tmp_path):
    options = {"storage_backend": "local", "path": str(tmp_path)}
    sink = DatasetOutputSink(options)
    sink.write_surfaces(
        popular=pd.DataFrame([{"item_id": "i1", "rank": 1, "score": 3.0, "source": "popular_fallback"}]),
        latest=pd.DataFrame([{"item_id": "i2", "rank": 1, "score": 2.0, "source": "latest"}]),
        neighbors=pd.DataFrame([{"item_id": "i1", "neighbor_id": "i2", "rank": 1, "score": 0.9}]),
    )
    reader = DatasetSurfacesReader(options)
    (tmp_path / "popular.parquet").write_bytes(b"not-parquet")
    files = [(name, (tmp_path / name).read_bytes()) for name in SURFACE_FILES]
    (tmp_path / "surfaces_stamp.json").write_bytes(surfaces_stamp_payload(files))
    reader.refresh()
    assert list(reader.get_popular(1)["item_id"]) == ["i1"]
    assert list(reader.get_latest(1)["item_id"]) == ["i2"]


def test_dataset_surfaces_reader_keeps_legacy_trio_when_later_files_diverge(tmp_path):
    options = {"storage_backend": "local", "path": str(tmp_path)}
    pd.DataFrame([{"item_id": "i1", "rank": 1, "score": 1.0, "source": "popular_fallback"}]).to_parquet(
        tmp_path / "popular.parquet", index=False
    )
    pd.DataFrame([{"item_id": "i2", "rank": 1, "score": 2.0, "source": "latest"}]).to_parquet(
        tmp_path / "latest.parquet", index=False
    )
    pd.DataFrame([{"item_id": "i1", "neighbor_id": "i2", "rank": 1, "score": 0.9}]).to_parquet(
        tmp_path / "item_neighbors.parquet", index=False
    )
    reader = DatasetSurfacesReader(options)
    assert list(reader.get_popular(1)["item_id"]) == ["i1"]
    pd.DataFrame([{"item_id": "i9", "rank": 1, "score": 9.0, "source": "popular_fallback"}]).to_parquet(
        tmp_path / "popular.parquet", index=False
    )
    reader.refresh()
    assert list(reader.get_popular(1)["item_id"]) == ["i1"]
    assert list(reader.get_latest(1)["item_id"]) == ["i2"]


def test_dataset_surfaces_reader_ignores_partial_legacy_files(tmp_path):
    options = {"storage_backend": "local", "path": str(tmp_path)}
    pd.DataFrame([{"item_id": "i1", "rank": 1, "score": 1.0, "source": "popular_fallback"}]).to_parquet(
        tmp_path / "popular.parquet", index=False
    )
    reader = DatasetSurfacesReader(options)
    assert reader.get_popular(1).empty


def test_db_surfaces_reader_keeps_missing_table_empty(monkeypatch):
    reader = DbSurfacesReader({"database_url": "sqlite://"})

    def missing(*_args, **_kwargs):
        raise OperationalError("SELECT", {}, Exception("no such table: recommendation_popular"))

    monkeypatch.setattr(pd, "read_sql", missing)
    assert reader.get_popular(5).empty
    assert reader.get_similar("i1", 5).empty


def test_db_surfaces_reader_reraises_connectivity_errors(monkeypatch):
    reader = DbSurfacesReader({"database_url": "sqlite://"})

    def refused(*_args, **_kwargs):
        raise OperationalError("SELECT", {}, Exception("connection refused"))

    monkeypatch.setattr(pd, "read_sql", refused)
    with pytest.raises(OperationalError):
        reader.get_popular(5)
    with pytest.raises(OperationalError):
        reader.get_similar("i1", 5)


def _write_surfaces(sink, popular, latest, neighbors):
    sink.write_surfaces(
        popular=pd.DataFrame(popular, columns=["item_id", "rank"]).assign(score=1, source=POPULAR_SOURCE),
        latest=pd.DataFrame(latest, columns=["item_id", "rank"]).assign(score=1.0, source=LATEST_SOURCE),
        neighbors=pd.DataFrame(neighbors, columns=["item_id", "neighbor_id", "rank"]).assign(score=0.5),
    )


def _stored_surfaces(options):
    reader = DbSurfacesReader(options)
    return (
        list(reader.get_popular(5)["item_id"]),
        list(reader.get_latest(5)["item_id"]),
        list(reader.get_similar("i1", 5)["neighbor_id"]),
    )


def test_db_surfaces_rewrite_and_read_on_every_backend(track_db_output):
    options = track_db_output.options
    sink = DatabaseOutputSink(options)
    _write_surfaces(sink, [("i1", 1)], [("i2", 1)], [("i1", "i2", 1)])
    _write_surfaces(
        sink,
        [("i8", 2), ("i9", 1)],
        [("i7", 2), ("i8", 1)],
        [("i9", "i7", 2), ("i9", "i8", 1), ("I9", "i1", 1)],
    )
    engine = create_engine(options["database_url"])
    keys = [
        inspect(engine).get_pk_constraint(options[table])["constrained_columns"]
        for table in ("popular_table", "latest_table", "neighbors_table")
    ]
    engine.dispose()
    assert keys == [["rank"], ["rank"], ["item_id", "rank"]]

    reader = DbSurfacesReader(options)
    assert list(reader.get_popular(1)["item_id"]) == ["i9"]
    assert list(reader.get_popular(5)["item_id"]) == ["i9", "i8"]
    assert list(reader.get_latest(1)["item_id"]) == ["i8"]
    assert list(reader.get_similar("i9", 1)["neighbor_id"]) == ["i8"]
    assert list(reader.get_similar("I9", 5)["neighbor_id"]) == ["i1"]
    assert reader.get_similar("missing", 5).empty
    many = reader.get_similar_many(["i9", "missing"], 5)
    assert list(many["i9"]["neighbor_id"]) == ["i8", "i7"]
    assert many["missing"].empty

    _write_surfaces(sink, [], [], [])
    assert _stored_surfaces(options) == ([], [], [])


def test_db_surfaces_lost_lock_keeps_the_previous_rows(track_db_output):
    held = {"ok": True}
    options = track_db_output.options
    sink = DatabaseOutputSink(options, fence=WriteFence(check=lambda: held["ok"]))
    _write_surfaces(sink, [("i1", 1)], [("i2", 1)], [("i1", "i2", 1)])

    def _lose_lock(_conn, _cursor, statement, *_args):
        if statement.startswith("INSERT") and options["neighbors_table"] in statement:
            held["ok"] = False

    event.listen(sink._engine, "after_cursor_execute", _lose_lock)
    try:
        with pytest.raises(LockLostError):
            _write_surfaces(sink, [("i8", 1)], [("i9", 1)], [("i1", "i9", 1)])
    finally:
        event.remove(sink._engine, "after_cursor_execute", _lose_lock)
    assert _stored_surfaces(options) == (["i1"], ["i2"], ["i2"])


def test_db_surfaces_failed_rewrite_keeps_the_previous_rows(track_db_output):
    options = track_db_output.options
    sink = DatabaseOutputSink(options)
    _write_surfaces(sink, [("i1", 1)], [("i2", 1)], [("i1", "i2", 1)])
    # The rewrite has to create this table again, which on MySQL commits any rows already written.
    with sink._engine.begin() as conn:
        conn.execute(text(f"DROP TABLE {options['neighbors_table']}"))
    with pytest.raises(IntegrityError):
        _write_surfaces(sink, [("i8", 1)], [("i9", 1)], [("i1", "i8", 1), ("i1", "i9", 1)])
    assert _stored_surfaces(options) == (["i1"], ["i2"], [])


def test_db_surfaces_default_table_names(tmp_path):
    sink = DatabaseOutputSink({"database_url": f"sqlite:///{tmp_path / 'surfaces.db'}"})
    _write_surfaces(sink, [("i1", 1)], [("i2", 1)], [("i1", "i2", 1)])
    tables = set(inspect(sink._engine).get_table_names())
    assert tables == {"recommendation_popular", "recommendation_latest", "item_neighbors"}


def test_db_surfaces_write_after_the_neighbors_table_is_renamed(track_db_output):
    options = track_db_output.options
    table = options["neighbors_table"]
    sink = DatabaseOutputSink(options)
    _write_surfaces(sink, [("i1", 1)], [("i2", 1)], [("i1", "i2", 1)])
    engine = create_engine(options["database_url"])
    with engine.begin() as conn:
        conn.execute(text(f"ALTER TABLE {table} RENAME TO {table}_old"))
    try:
        _write_surfaces(sink, [("i1", 1)], [("i2", 1)], [("i1", "i3", 1)])
        assert _stored_surfaces(options) == (["i1"], ["i2"], ["i3"])
    finally:
        with engine.begin() as conn:
            conn.execute(text(f"DROP TABLE {table}_old"))
        engine.dispose()


def test_db_surfaces_leave_out_item_ids_too_long_for_mysql(track_db_output, caplog):
    options = track_db_output.options
    longest, too_long = "x" * 255, "y" * 256
    _write_surfaces(
        DatabaseOutputSink(options),
        [(too_long, 1)],
        [(too_long, 1)],
        [(longest, "i1", 1), (too_long, "i1", 1), ("i1", too_long, 1)],
    )
    on_mysql = options["database_url"].startswith("mysql")
    assert _stored_surfaces(options) == ([too_long], [too_long], [too_long])
    reader = DbSurfacesReader(options)
    assert list(reader.get_similar(longest, 5)["neighbor_id"]) == ["i1"]
    assert reader.get_similar(too_long, 5).empty is on_mysql
    assert ("Storing no neighbors for 1 item(s)" in caplog.text) is on_mysql


def test_db_surfaces_reader_errors_hide_ids(tmp_path):
    url = f"sqlite:///{tmp_path / 'surfaces.db'}"
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE item_neighbors (other TEXT)"))
    engine.dispose()
    with pytest.raises(OperationalError) as error:
        DbSurfacesReader({"database_url": url}).get_similar("secret-item", 5)
    assert "secret-item" not in str(error.value)
