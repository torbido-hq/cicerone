from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from types import SimpleNamespace
from typing import Any, cast

import pandas as pd
import pytest
from sqlalchemy import Column, event, inspect, text
from sqlalchemy.exc import DataError, SQLAlchemyError
from sqlalchemy.schema import CreateTable
from support.db_tables import assert_mysql_engine_and_charset, stored_column_types
from support.fakes import FakeLock, FenceCheck, patch_module_ref, raising
from support.settings import local_output, sqlite_output

from cicerone.config import ConfigError, IOSettings
from cicerone.io.engines import quote_identifier, store_table
from cicerone.job_eval import persist_track_outputs, retrain_fence
from cicerone.locks import WriteFence
from cicerone.track.normalize import TrackNormalizeError, normalize_track, recommendation_rows
from cicerone.track.store import TrackStore


def test_lookback_since_uses_floor() -> None:
    from cicerone.track.store_common import lookback_since

    stamp = pd.to_datetime(lookback_since(1.0), utc=True)
    now = pd.Timestamp.now(tz="UTC")
    assert 24.0 * 90 - 1 <= (now - stamp).total_seconds() / 3600.0 <= 24.0 * 90 + 1


def test_track_row_sql_filter_since_uses_date_floor() -> None:
    from cicerone.track.store_common import track_row_sql_filter

    clause, params = track_row_sql_filter(kind=None, experiment_id=None, since="2026-08-29T05:00:00+00:00")
    assert "occurred_at >= :since" in clause
    assert "!= ''" not in clause
    assert params["since"] == "2026-08-28"


def test_track_row_sql_filter_invalid_since_is_empty() -> None:
    from cicerone.track.store_common import track_row_sql_filter

    clause, params = track_row_sql_filter(kind=None, experiment_id=None, since="not-a-date")
    assert "1 = 0" in clause
    assert "occurred_at >= :since" not in clause
    assert "since" not in params


def test_store_constants() -> None:
    from cicerone.track.store_common import (
        DEFAULT_EVAL_TABLE,
        DEFAULT_HISTORY_TABLE,
        DEFAULT_TRACK_TABLE,
        TRACK_LOG_BACKEND_ERROR,
    )

    assert DEFAULT_TRACK_TABLE == "recommendation_track"
    assert DEFAULT_EVAL_TABLE == "recommendation_eval"
    assert DEFAULT_HISTORY_TABLE == "recommendation_history"
    assert "output kind" in TRACK_LOG_BACKEND_ERROR


def _row(**overrides):
    payload = {
        "kind": "impression",
        "user_id": "alice",
        "item_id": "ipa-001",
        "rank": 1,
        "occurred_at": "2026-08-28T12:00:00Z",
        "event_id": "imp-1",
    }
    payload.update(overrides)
    return normalize_track(payload).as_row()


def test_normalize_track_requires_kind_and_rank():
    with pytest.raises(TrackNormalizeError, match="missing"):
        normalize_track({"user_id": "a", "item_id": "i", "occurred_at": "2026-08-28T12:00:00Z"})
    with pytest.raises(TrackNormalizeError, match="kind"):
        normalize_track(
            {
                "kind": "view",
                "user_id": "a",
                "item_id": "i",
                "occurred_at": "2026-08-28T12:00:00Z",
            }
        )
    with pytest.raises(TrackNormalizeError, match="rank"):
        normalize_track(
            {
                "kind": "impression",
                "user_id": "a",
                "item_id": "i",
                "rank": 0,
                "occurred_at": "2026-08-28T12:00:00Z",
            }
        )
    with pytest.raises(TrackNormalizeError, match="JSON object"):
        normalize_track("nope")
    with pytest.raises(TrackNormalizeError, match="rank"):
        normalize_track(
            {
                "kind": "impression",
                "user_id": "a",
                "item_id": "i",
                "rank": "x",
                "occurred_at": "2026-08-28T12:00:00Z",
            }
        )
    with pytest.raises(TrackNormalizeError, match="rank"):
        normalize_track(
            {
                "kind": "impression",
                "user_id": "a",
                "item_id": "i",
                "occurred_at": "2026-08-28T12:00:00Z",
            }
        )
    with pytest.raises(TrackNormalizeError, match="non-empty"):
        normalize_track(
            {
                "kind": "impression",
                "user_id": "  ",
                "item_id": "i",
                "occurred_at": "2026-08-28T12:00:00Z",
            }
        )


def test_stable_event_id_does_not_collide_on_pipe_in_ids() -> None:
    base = {
        "kind": "impression",
        "rank": 1,
        "occurred_at": "2026-08-28T12:00:00Z",
    }
    left = normalize_track({**base, "user_id": "a|b", "item_id": "c"})
    right = normalize_track({**base, "user_id": "a", "item_id": "b|c"})
    assert left.event_id != right.event_id
    assert normalize_track({**base, "user_id": "a|b", "item_id": "c"}).event_id == left.event_id


def test_track_store_roundtrip_dataset(tmp_path) -> None:
    output = local_output(tmp_path)
    store = TrackStore(output)
    assert store.read_rows() == []
    assert len(store.append_accepted_rows([])) == 0
    first = len(store.append_accepted_rows([_row(), _row(kind="click", event_id="clk-1", rank=None)]))
    assert first == 2
    again = len(store.append_accepted_rows([_row(), _row(kind="click", event_id="clk-1")]))
    assert again == 0
    rows = store.read_rows()
    assert {row["event_id"] for row in rows} == {"imp-1", "clk-1"}
    assert [row["event_id"] for row in store.read_rows(kind="click")] == ["clk-1"]
    store.write_eval({"track_eval": {"overall": {"n_impressions": 1}}})
    report = store.read_eval()
    assert report is not None
    assert report["track_eval"]["overall"]["n_impressions"] == 1
    recs = pd.DataFrame(
        [
            {
                "user_id": "alice",
                "item_id": "ipa-001",
                "rank": 1,
                "source": "personalized",
                "variant": "control",
            }
        ]
    )
    store.append_history(recs, generated_at="2026-08-28T03:00:00+00:00")
    history = store.read_history()
    assert len(history) == 1
    assert str(history.iloc[0]["user_id"]) == "alice"
    store.append_history(recs, generated_at="2026-08-29T03:00:00+00:00")
    parts = list((tmp_path / "recommendation_history").glob("*.parquet"))
    assert len(parts) == 2
    assert all(len(pd.read_parquet(part)) == 1 for part in parts)
    assert len(store.read_history()) == 2


def test_track_store_roundtrip_sqlite(tmp_path) -> None:
    output = sqlite_output(tmp_path / "track.db")
    store = TrackStore(output)
    assert store.read_rows() == []
    assert store.read_eval() is None
    assert len(store.append_accepted_rows([_row(), _row()])) == 1
    assert len(store.append_accepted_rows([_row()])) == 0
    rows = store.read_rows()
    assert len(rows) == 1
    assert rows[0]["user_id"] == "alice"
    store.write_eval({"ok": True})
    assert store.read_eval() == {"ok": True}
    recs = pd.DataFrame([{"user_id": "alice", "item_id": "ipa-001", "rank": 1, "source": "personalized"}])
    store.append_history(recs, generated_at="2026-08-28T03:00:00+00:00")
    assert len(store.read_history()) == 1
    engine = store.backend.engine()
    store.append_accepted_rows([_row(event_id="imp-2", item_id="ipa-002")])
    assert store.backend.engine() is engine
    assert len(store.read_rows()) == 2


def test_track_and_eval_tables_are_created_in_one_statement(tmp_path) -> None:
    from sqlalchemy import event

    store = TrackStore(sqlite_output(tmp_path / "track.db"))
    statements: list[str] = []
    engine = store.backend.engine()
    event.listen(engine, "before_cursor_execute", lambda *args: statements.append(args[2]))

    store.append_accepted_rows([_row()])
    store.write_eval({"ok": True})

    creates = [sql.strip() for sql in statements if "CREATE TABLE" in sql]
    assert len(creates) == 2
    # IF NOT EXISTS, not a separate existence check that a concurrent writer can race.
    assert all(sql.startswith("CREATE TABLE IF NOT EXISTS") for sql in creates)
    assert not any("PRAGMA" in sql for sql in statements)


def test_track_read_and_append_do_not_create_indexes(tmp_path) -> None:
    from sqlalchemy import create_engine, text

    url = f"sqlite+pysqlite:///{tmp_path / 'track.db'}"
    output = sqlite_output(tmp_path / "track.db")
    store = TrackStore(output)
    assert store.read_rows() == []
    assert len(store.append_accepted_rows([_row()])) == 1
    assert store.read_rows()[0]["event_id"] == "imp-1"
    engine = create_engine(url)
    with engine.connect() as conn:
        names = [row[1] for row in conn.execute(text('PRAGMA index_list("recommendation_track")'))]
    assert names == ["sqlite_autoindex_recommendation_track_1"]


def test_track_store_db_concurrent_same_event_accepts_once(track_db_output) -> None:
    store = TrackStore(track_db_output)
    row = _row()
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: store.append_accepted_rows([row]), range(8)))
    assert sum(len(accepted) for accepted in results) == 1
    assert [row["event_id"] for row in store.read_rows()] == ["imp-1"]


def test_track_store_sqlite_concurrent_engine_init_reuses_one(tmp_path) -> None:
    store = TrackStore(sqlite_output(tmp_path / "track.db"))
    with ThreadPoolExecutor(max_workers=8) as pool:
        engines = list(pool.map(lambda _: store.backend.engine(), range(8)))
    assert len({id(engine) for engine in engines}) == 1


def test_track_store_ignores_invalid_eval_json(tmp_path) -> None:
    output = local_output(tmp_path)
    (tmp_path / "track_eval.json").write_text("not-json", encoding="utf-8")
    assert TrackStore(output).read_eval() is None


def test_append_track_rejects_object_store(s3_options) -> None:
    output = IOSettings(kind="dataset", options=s3_options)
    with pytest.raises(ConfigError, match="not atomic"):
        TrackStore(output).append_accepted_rows([_row()])


def test_track_jsonl_skips_bad_lines(tmp_path) -> None:
    output = local_output(tmp_path)
    path = tmp_path / "track.jsonl"
    path.write_text("not-json\n" + json.dumps(_row()) + "\n\n", encoding="utf-8")
    rows = TrackStore(output).read_rows()
    assert len(rows) == 1
    assert rows[0]["event_id"] == "imp-1"


def test_track_jsonl_read_rejects_file_over_storage_cap(tmp_path, monkeypatch) -> None:
    output = local_output(tmp_path)
    (tmp_path / "track.jsonl").write_text(json.dumps(_row()) + "\n", encoding="utf-8")
    monkeypatch.setattr("cicerone.io.blob.DEFAULT_MAX_STORAGE_READ_BYTES", 8)
    with pytest.raises(ValueError, match="max is 8"):
        TrackStore(output).read_rows()


def test_track_jsonl_append_streams_file_over_storage_cap(tmp_path, monkeypatch) -> None:
    output = local_output(tmp_path)
    (tmp_path / "track.jsonl").write_text(json.dumps(_row()) + "\n", encoding="utf-8")
    monkeypatch.setattr("cicerone.io.blob.DEFAULT_MAX_STORAGE_READ_BYTES", 8)
    store = TrackStore(output)
    assert len(store.append_accepted_rows([_row()])) == 0
    assert len(store.append_accepted_rows([_row(event_id="imp-2", item_id="ipa-002")])) == 1


def test_track_eval_roundtrip_s3(s3_options) -> None:
    output = IOSettings(kind="dataset", options=s3_options)
    store = TrackStore(output)
    assert store.read_eval() is None
    assert store.read_rows() == []
    store.write_eval({"ok": True})
    assert store.read_eval() == {"ok": True}
    history = store.read_history()
    assert history.empty
    store.append_history(pd.DataFrame(), generated_at="t")
    assert store.read_history().empty
    recs = pd.DataFrame([{"user_id": "alice", "item_id": "ipa-001", "rank": 1, "source": "personalized"}])
    store.append_history(recs, generated_at="2026-08-28T03:00:00+00:00")
    store.append_history(recs, generated_at="2026-08-29T03:00:00+00:00")
    assert len(store.read_history()) == 2


def test_track_store_sqlite_missing_tables(tmp_path) -> None:
    output = sqlite_output(tmp_path / "empty.db")
    store = TrackStore(output)
    assert store.read_rows() == []
    assert store.read_eval() is None
    assert store.read_history().empty


def test_track_history_reads_legacy_single_file(tmp_path) -> None:
    output = local_output(tmp_path)
    recs = pd.DataFrame(
        [{"user_id": "alice", "item_id": "ipa-001", "rank": 1, "source": "personalized", "variant": None}]
    )
    recs["generated_at"] = "2026-08-20T00:00:00+00:00"
    recs.to_parquet(tmp_path / "recommendation_history.parquet", index=False)
    store = TrackStore(output)
    store.append_history(
        pd.DataFrame([{"user_id": "bob", "item_id": "stout", "rank": 1, "source": "personalized"}]),
        generated_at="2026-08-28T03:00:00+00:00",
    )
    users = set(store.read_history()["user_id"].astype(str))
    assert users == {"alice", "bob"}


def test_track_read_history_generated_ats_skips_legacy_without_stamp(tmp_path) -> None:
    output = local_output(tmp_path)
    recs = pd.DataFrame([{"user_id": "alice", "item_id": "ipa-001", "rank": 1, "source": "personalized"}])
    recs.to_parquet(tmp_path / "recommendation_history.parquet", index=False)
    store = TrackStore(output)
    store.append_history(recs, generated_at="2026-08-29T03:00:00+00:00")
    history = store.read_history(generated_ats=["2026-08-29T03:00:00+00:00"])
    assert len(history) == 1
    assert str(history.iloc[0]["generated_at"]) == "2026-08-29T03:00:00+00:00"
    assert str(history.iloc[0]["user_id"]) == "alice"


def test_track_read_history_since_skips_legacy_without_stamp(tmp_path) -> None:
    output = local_output(tmp_path)
    recs = pd.DataFrame([{"user_id": "alice", "item_id": "ipa-001", "rank": 1, "source": "personalized"}])
    recs.to_parquet(tmp_path / "recommendation_history.parquet", index=False)
    store = TrackStore(output)
    store.append_history(recs, generated_at="2026-08-29T03:00:00+00:00")
    history = store.read_history(since="2026-08-29T00:00:00+00:00")
    assert len(history) == 1
    assert str(history.iloc[0]["generated_at"]) == "2026-08-29T03:00:00+00:00"


def test_track_read_history_filtered_skips_unreadable_legacy(tmp_path) -> None:
    output = local_output(tmp_path)
    (tmp_path / "recommendation_history.parquet").write_bytes(b"not parquet")
    store = TrackStore(output)
    recs = pd.DataFrame([{"user_id": "alice", "item_id": "ipa-001", "rank": 1, "source": "personalized"}])
    store.append_history(recs, generated_at="2026-08-29T03:00:00+00:00")
    history = store.read_history(generated_ats=["2026-08-29T03:00:00+00:00"])
    assert len(history) == 1
    assert str(history.iloc[0]["user_id"]) == "alice"
    assert len(store.read_history(since="2026-08-29T00:00:00+00:00")) == 1


def test_history_part_name_sanitizes_timestamp() -> None:
    from cicerone.track.store_common import _unslug_history_stem, history_stem_before
    from cicerone.track.store_dataset import history_part_name

    assert history_part_name("2026-08-28T03:00:00+00:00") == "2026-08-28T03-00-00+00-00.parquet"
    assert history_part_name("   ") == "snapshot.parquet"
    assert _unslug_history_stem("2026-08-28T03-00-00+00-00") == "2026-08-28T03:00:00+00:00"
    assert _unslug_history_stem("2026-08-28T03-00-00Z") == "2026-08-28T03:00:00Z"
    assert _unslug_history_stem("2026-08-28T03-00-00-05-00") == "2026-08-28T03:00:00-05:00"
    assert _unslug_history_stem("2026-08-28T03-00-00.123+00-00") == "2026-08-28T03:00:00.123+00:00"
    assert history_stem_before("2026-08-28T03-00-00+00-00", "2026-08-29T00:00:00+00:00")
    assert not history_stem_before("2026-08-29T03-00-00+00-00", "2026-08-29T00:00:00+00:00")
    from cicerone.track.store_common import history_frame

    frame = history_frame(
        pd.DataFrame([{"user_id": "u1", "item_id": "i1"}]),
        generated_at="t",
    )
    assert list(frame.columns) == ["user_id", "item_id", "rank", "source", "variant", "generated_at"]


def test_track_eval_ignores_non_object_json(tmp_path) -> None:
    output = local_output(tmp_path)
    (tmp_path / "track_eval.json").write_text("[1]", encoding="utf-8")
    assert TrackStore(output).read_eval() is None


def test_track_store_sqlite_read_errors(tmp_path, monkeypatch) -> None:
    from sqlalchemy import text

    output = sqlite_output(tmp_path / "track.db")
    store = TrackStore(output)
    store.append_accepted_rows([_row()])
    store.write_eval({"ok": True})
    engine = store.backend.engine()
    with engine.begin() as conn:
        conn.execute(
            text('UPDATE "recommendation_eval" SET payload = :payload'),
            {"payload": "not-json"},
        )
    assert store.read_eval() is None
    with engine.begin() as conn:
        conn.execute(
            text('UPDATE "recommendation_eval" SET payload = :payload'),
            {"payload": "[1]"},
        )
    assert store.read_eval() is None
    with engine.begin() as conn:
        conn.execute(text('DELETE FROM "recommendation_track"'))
        conn.execute(text('DELETE FROM "recommendation_eval"'))
    assert store.read_rows() == []
    assert store.read_eval() is None

    patch_module_ref(monkeypatch, "cicerone.io.sql_rows.pd", read_sql=raising(RuntimeError("db down")))
    with pytest.raises(RuntimeError, match="db down"):
        store.read_rows()
    with pytest.raises(RuntimeError, match="db down"):
        store.read_eval()
    with pytest.raises(RuntimeError, match="db down"):
        store.read_history()


def test_track_store_sqlite_operational_error_reraises(tmp_path, monkeypatch) -> None:
    from sqlalchemy.exc import OperationalError

    output = sqlite_output(tmp_path / "track.db")
    store = TrackStore(output)
    store.append_accepted_rows([_row()])

    monkeypatch.setattr(
        pd, "read_sql", raising(OperationalError("SELECT 1", {}, Exception("connection refused")))
    )
    with pytest.raises(OperationalError, match="connection refused"):
        store.read_rows()
    with pytest.raises(OperationalError, match="connection refused"):
        store.read_eval()
    with pytest.raises(OperationalError, match="connection refused"):
        store.read_history()


def test_track_jsonl_same_batch_duplicate_event_id(tmp_path) -> None:
    output = local_output(tmp_path)
    store = TrackStore(output)
    assert len(store.append_accepted_rows([_row(), _row()])) == 1
    assert len(store.read_rows()) == 1


def test_track_jsonl_append_skips_reread_when_warm(tmp_path, monkeypatch) -> None:
    output = local_output(tmp_path)
    store = TrackStore(output)
    assert len(store.append_accepted_rows([_row()])) == 1
    reads = {"n": 0}
    original = store.backend._iter_track_lines

    def _count():
        reads["n"] += 1
        return original()

    monkeypatch.setattr(store.backend, "_iter_track_lines", _count)
    assert len(store.append_accepted_rows([_row(event_id="imp-2", item_id="ipa-002")])) == 1
    assert reads["n"] == 0
    assert {row["event_id"] for row in store.read_rows()} == {"imp-1", "imp-2"}


def test_track_jsonl_append_writer_lock_busy(tmp_path, no_lock_wait) -> None:
    output = local_output(tmp_path)
    store = TrackStore(output, fence=WriteFence(FakeLock(acquires=False, owned=False)))
    with pytest.raises(RuntimeError, match="dataset writer lock busy"):
        store.append_accepted_rows([_row()])


def test_track_jsonl_append_rechecks_owned_before_write(tmp_path) -> None:
    from cicerone.locks import LockLostError

    output = local_output(tmp_path)
    store = TrackStore(output, fence=WriteFence(FakeLock(owned=FenceCheck(2))))
    with pytest.raises(LockLostError, match="dataset writer lock lost before write"):
        store.append_accepted_rows([_row()])
    assert store.read_rows() == []


def test_track_jsonl_append_honors_caller_fence(tmp_path) -> None:
    from cicerone.locks import LockLostError

    output = local_output(tmp_path)
    store = TrackStore(
        output,
        fence=retrain_fence(None, lambda: False),
    )
    with pytest.raises(LockLostError, match="retrain lock lost before write") as exc:
        store.append_accepted_rows([_row()])
    assert exc.value.kind == "retrain"
    assert store.read_rows() == []


def test_track_db_append_honors_caller_fence(track_db_output) -> None:
    from cicerone.locks import LockLostError

    store = TrackStore(
        track_db_output,
        fence=retrain_fence(None, lambda: False),
    )
    with pytest.raises(LockLostError, match="retrain lock lost before write") as exc:
        store.append_accepted_rows([_row()])
    assert exc.value.kind == "retrain"
    assert store.read_rows() == []


def test_write_eval_db_honors_fence(track_db_output) -> None:
    from cicerone.locks import LockLostError

    store = TrackStore(
        track_db_output,
        fence=retrain_fence(None, lambda: False),
    )
    with pytest.raises(LockLostError, match="retrain lock lost before write") as exc:
        store.write_eval({"ok": True})
    assert exc.value.kind == "retrain"
    assert store.read_eval() is None


def test_write_eval_db_rechecks_fence_after_delete(track_db_output) -> None:
    from cicerone.locks import LockLostError

    fence = FenceCheck(2)

    store = TrackStore(
        track_db_output,
        fence=retrain_fence(None, fence),
    )
    with pytest.raises(LockLostError, match="retrain lock lost before write") as exc:
        store.write_eval({"ok": True})
    assert exc.value.kind == "retrain"
    assert store.read_eval() is None
    assert fence.calls >= 2


def test_append_history_db_rolls_back_when_fence_lost_after_insert(track_db_output, monkeypatch) -> None:
    from cicerone.locks import LockLostError

    held = {"ok": True}

    def fence() -> bool:
        return held["ok"]

    original = pd.DataFrame.to_sql

    def _to_sql(self, *args, **kwargs):
        original(self, *args, **kwargs)
        held["ok"] = False

    monkeypatch.setattr(pd.DataFrame, "to_sql", _to_sql)
    store = TrackStore(
        track_db_output,
        fence=retrain_fence(None, fence),
    )
    recs = pd.DataFrame([{"user_id": "alice", "item_id": "ipa-001", "rank": 1, "source": "personalized"}])
    with pytest.raises(LockLostError, match="retrain lock lost before write") as exc:
        store.append_history(recs, generated_at="2026-08-28T03:00:00+00:00")
    assert exc.value.kind == "retrain"
    assert store.read_history().empty


def test_write_eval_and_history_skip_acquire_when_held_here(tmp_path) -> None:
    from cicerone.locks import WriteFence

    output = local_output(tmp_path)
    lock = FakeLock()
    store = TrackStore(output, fence=WriteFence(lock))
    recs = pd.DataFrame([{"user_id": "alice", "item_id": "ipa-001", "rank": 1, "source": "personalized"}])
    with WriteFence(lock).hold():
        store.write_eval({"ok": True})
        store.append_history(recs, generated_at="2026-08-28T03:00:00+00:00")
        store.append_accepted_rows([_row(event_id="held-1")])
    assert lock.events.count("acquire") == 1
    assert store.read_eval() == {"ok": True}
    assert len(store.read_history()) == 1
    assert any(row["event_id"] == "held-1" for row in store.read_rows())


def test_write_eval_takes_writer_lock(tmp_path) -> None:
    from cicerone.locks import LockLostError

    output = local_output(tmp_path)
    store = TrackStore(output, fence=WriteFence(FakeLock(owned=False)))
    with pytest.raises(LockLostError, match="dataset writer lock lost before write"):
        store.write_eval({"ok": True})
    assert store.read_eval() is None


def test_track_jsonl_append_without_fcntl(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("cicerone.io.options.fcntl", None)
    output = local_output(tmp_path)
    store = TrackStore(output)
    assert len(store.append_accepted_rows([_row()])) == 1
    assert len(store.append_accepted_rows([_row()])) == 0
    assert len(store.append_accepted_rows([_row(event_id="imp-2", item_id="ipa-002")])) == 1


def test_track_jsonl_assigns_event_id_when_missing(tmp_path) -> None:
    output = local_output(tmp_path)
    row = {
        "kind": "impression",
        "user_id": "alice",
        "item_id": "ipa-001",
        "rank": 1,
        "occurred_at": "2026-08-28T12:00:00Z",
        "event_id": "",
    }
    store = TrackStore(output)
    assert len(store.append_accepted_rows([row, dict(row)])) == 1
    ids = [str(item["event_id"]) for item in store.read_rows()]
    assert len(ids) == 1
    assert all(ids)


def test_assign_missing_event_id_hashes_raw_occurred_at() -> None:
    from cicerone.track.normalize import assign_missing_event_id

    row = {
        "kind": "click",
        "user_id": "alice",
        "item_id": "ipa-001",
        "occurred_at": "not-a-time",
        "event_id": "",
    }
    first = assign_missing_event_id(row)
    second = assign_missing_event_id(dict(row))
    assert first["event_id"]
    assert first["event_id"] == second["event_id"]


def test_track_jsonl_second_store_respects_existing_event_ids(tmp_path) -> None:
    output = local_output(tmp_path)
    assert len(TrackStore(output).append_accepted_rows([_row()])) == 1
    assert len(TrackStore(output).append_accepted_rows([_row()])) == 0


def test_track_jsonl_dedupes_duplicate_event_ids(tmp_path) -> None:
    output = local_output(tmp_path)
    path = tmp_path / "track.jsonl"
    path.write_text(json.dumps(_row()) + "\n" + json.dumps(_row()) + "\n", encoding="utf-8")
    rows = TrackStore(output).read_rows()
    assert len(rows) == 1
    assert rows[0]["event_id"] == "imp-1"


def test_track_store_sqlite_missing_table_error_helper(tmp_path, monkeypatch) -> None:
    from sqlalchemy.exc import SQLAlchemyError

    output = sqlite_output(tmp_path / "track.db")
    store = TrackStore(output)
    store.append_accepted_rows([_row()])
    monkeypatch.setattr(
        pd,
        "read_sql",
        raising(SQLAlchemyError("x")),
    )
    monkeypatch.setattr("cicerone.io.sql_rows.is_missing_table_error", lambda _exc: True)
    assert store.read_rows() == []
    assert store.read_eval() is None
    assert store.read_history().empty


def test_track_store_sqlite_pandas_database_error_is_empty(tmp_path, monkeypatch) -> None:
    from pandas.errors import DatabaseError

    store = TrackStore(sqlite_output(tmp_path / "track.db"))
    store.append_accepted_rows([_row()])
    monkeypatch.setattr(
        pd,
        "read_sql",
        raising(DatabaseError("no such table: track")),
    )
    assert store.read_rows() == []
    assert store.read_eval() is None
    assert store.read_history().empty


def test_track_store_sqlite_pandas_database_error_unexpected_reraises(tmp_path, monkeypatch) -> None:
    from pandas.errors import DatabaseError

    store = TrackStore(sqlite_output(tmp_path / "track.db"))
    store.append_accepted_rows([_row()])
    patch_module_ref(
        monkeypatch, "cicerone.io.sql_rows.pd", read_sql=raising(DatabaseError("connection refused"))
    )
    with pytest.raises(DatabaseError, match="connection refused"):
        store.read_rows()


def test_track_store_sqlite_unexpected_error_ignores_missing_table_helper(tmp_path, monkeypatch) -> None:
    output = sqlite_output(tmp_path / "track.db")
    store = TrackStore(output)
    store.append_accepted_rows([_row()])
    patch_module_ref(monkeypatch, "cicerone.io.sql_rows.pd", read_sql=raising(RuntimeError("x")))
    monkeypatch.setattr("cicerone.io.sql_rows.is_missing_table_error", lambda _exc: True)
    with pytest.raises(RuntimeError, match="x"):
        store.read_rows()


def test_track_history_non_s3_error_reraises(tmp_path, monkeypatch, s3_options) -> None:
    output = IOSettings(kind="dataset", options=s3_options)
    monkeypatch.setattr(
        "cicerone.io.blob.read_parquet",
        raising(RuntimeError("corrupt")),
    )
    monkeypatch.setattr("cicerone.track.store_dataset.is_s3_not_found", lambda _exc: False)
    with pytest.raises(RuntimeError, match="corrupt"):
        TrackStore(output).read_history()


def test_track_read_bytes_s3_generic_error(monkeypatch, s3_options) -> None:
    class _Boom:
        def get_object(self, **_kwargs):
            raise RuntimeError("network")

    monkeypatch.setattr("cicerone.io.blob.build_s3_client", lambda _options: _Boom())
    output = IOSettings(kind="dataset", options=s3_options)
    with pytest.raises(RuntimeError, match="network"):
        TrackStore(output).read_eval()


def test_track_history_s3_unexpected_error_ignores_not_found_helper(monkeypatch, s3_options) -> None:
    class _Boom:
        def list_objects_v2(self, **_kwargs):
            raise RuntimeError("list failed")

    monkeypatch.setattr("cicerone.io.blob.read_parquet", raising(FileNotFoundError("legacy")))
    monkeypatch.setattr("cicerone.track.store_dataset.build_s3_client", lambda _options: _Boom())
    monkeypatch.setattr("cicerone.track.store_dataset.is_s3_not_found", lambda _exc: True)
    with pytest.raises(RuntimeError, match="list failed"):
        TrackStore(IOSettings(kind="dataset", options=s3_options)).read_history()


def test_track_history_s3_access_denied_reraises(monkeypatch, s3_options) -> None:
    from botocore.exceptions import ClientError

    denied = ClientError({"Error": {"Code": "AccessDenied", "Message": "nope"}}, "ListObjectsV2")

    class _Denied:
        def list_objects_v2(self, **_kwargs):
            raise denied

    monkeypatch.setattr("cicerone.io.blob.read_parquet", raising(FileNotFoundError("legacy")))
    monkeypatch.setattr("cicerone.track.store_dataset.build_s3_client", lambda _options: _Denied())
    with pytest.raises(ClientError, match="AccessDenied"):
        TrackStore(IOSettings(kind="dataset", options=s3_options)).read_history()


def test_track_history_s3_part_unexpected_error_reraises(monkeypatch, s3_options) -> None:
    class _Boom:
        def get_object(self, **_kwargs):
            raise RuntimeError("get failed")

    monkeypatch.setattr("cicerone.track.store_dataset.build_s3_client", lambda _options: _Boom())
    with pytest.raises(RuntimeError, match="get failed"):
        TrackStore(IOSettings(kind="dataset", options=s3_options)).read_history(generated_ats=["t"])


def test_track_history_s3_part_access_denied_reraises(monkeypatch, s3_options) -> None:
    from botocore.exceptions import ClientError

    class _Denied:
        def get_object(self, **_kwargs):
            raise ClientError({"Error": {"Code": "AccessDenied", "Message": "nope"}}, "GetObject")

    monkeypatch.setattr("cicerone.track.store_dataset.build_s3_client", lambda _options: _Denied())
    with pytest.raises(ClientError, match="AccessDenied"):
        TrackStore(IOSettings(kind="dataset", options=s3_options)).read_history(generated_ats=["t"])


@pytest.mark.parametrize(
    "query",
    [
        {"since": "2026-01-01T00:00:00+00:00"},
        {"generated_ats": ["2026-08-28T03:00:00Z", "2026-08-29T03:00:00+00:00", "2026-08-30T03:00:00Z"]},
    ],
)
def test_track_history_s3_parts_share_one_get_object_client(monkeypatch, caplog, s3_options, query) -> None:
    import logging

    from cicerone.io import options as io_options
    from cicerone.track import store_dataset

    store = TrackStore(IOSettings(kind="dataset", options=s3_options))
    recs = pd.DataFrame([{"user_id": "alice", "item_id": "ipa-001", "rank": 1, "source": "personalized"}])
    store.append_history(recs, generated_at="2026-08-28T03:00:00+00:00")
    store.append_history(recs, generated_at="2026-08-29T03:00:00+00:00")
    clients: list[object] = []
    real_client = store_dataset.build_s3_client

    def _client(options):
        clients.append(options)
        return real_client(options)

    monkeypatch.setattr(store_dataset, "build_s3_client", _client)
    monkeypatch.setattr(
        io_options, "_read_s3_parquet_pyarrow", raising(AssertionError("history parts skip pyarrow"))
    )
    with caplog.at_level(logging.INFO, logger="cicerone.io.options"):
        history = store.read_history(**query)
    assert len(history) == 2
    assert len(clients) == 1
    assert not [record for record in caplog.records if record.name == "cicerone.io.options"]


def test_track_history_local_part_removed_after_listing_raises(tmp_path, monkeypatch) -> None:
    from cicerone.track import store_dataset

    store = TrackStore(local_output(tmp_path))
    recs = pd.DataFrame([{"user_id": "alice", "item_id": "ipa-001", "rank": 1}])
    store.append_history(recs, generated_at="2026-08-28T03:00:00+00:00")
    gone = tmp_path / "recommendation_history" / "gone.parquet"
    monkeypatch.setattr(store_dataset, "_local_history_paths", lambda _root, _stamps: [gone])
    with pytest.raises(FileNotFoundError):
        store.read_history(generated_ats=["2026-08-28T03:00:00+00:00"])


def test_unique_event_rows_skips_known_and_repeated_ids_keeps_blank_ids() -> None:
    from cicerone.track.store_common import unique_event_rows

    rows = [
        {"event_id": "a"},
        {"event_id": "b"},
        {"event_id": "b", "n": 2},
        {"event_id": ""},
        {"n": 3},
    ]
    assert unique_event_rows(rows, {"a"}) == [{"event_id": "b"}, {"event_id": ""}, {"n": 3}]


def test_track_dataset_known_ids_skip_blank_event_ids(tmp_path) -> None:
    from cicerone.track.store_dataset import TrackDatasetBackend

    backend = TrackDatasetBackend(local_output(tmp_path), WriteFence())
    fresh = backend.append_accepted([_row(), {**_row(event_id="imp-2"), "event_id": ""}])
    assert len(fresh) == 2
    assert backend._known_ids == {"imp-1"}


def test_track_db_stores_null_for_missing_optional_columns(track_db_output) -> None:
    store = TrackStore(track_db_output)
    row = _row()
    row.update({"rank": None, "variant": None, "experiment_id": None, "generated_at": None, "kind": None})
    assert len(store.append_accepted_rows([row])) == 1
    with store.backend.engine().connect() as conn:
        rank = quote_identifier(conn, "rank")
        table = quote_identifier(conn, track_db_output.options["track_table"])
        stored = conn.execute(
            text(
                f"SELECT kind, {rank} IS NULL, variant IS NULL, experiment_id IS NULL, generated_at IS NULL "
                f"FROM {table}"
            )
        ).one()
    assert tuple(stored) == ("", 1, 1, 1, 1)


def test_track_read_eval_s3_access_denied_reraises(monkeypatch, s3_options) -> None:
    from botocore.exceptions import ClientError

    class _Denied:
        def get_object(self, **_kwargs):
            raise ClientError({"Error": {"Code": "AccessDenied", "Message": "nope"}}, "GetObject")

    monkeypatch.setattr("cicerone.io.blob.build_s3_client", lambda _options: _Denied())
    with pytest.raises(ClientError, match="AccessDenied"):
        TrackStore(IOSettings(kind="dataset", options=s3_options)).read_eval()


def test_track_read_rows_filters_experiment_and_since(tmp_path) -> None:
    output = local_output(tmp_path)
    store = TrackStore(output)
    store.append_accepted_rows(
        [
            _row(event_id="a", experiment_id="exp-a", occurred_at="2026-08-28T10:00:00Z"),
            _row(event_id="b", experiment_id="exp-b", occurred_at="2026-08-28T12:00:00Z"),
            _row(event_id="untagged", experiment_id="", occurred_at="2026-08-28T13:00:00Z"),
        ]
    )
    matched = store.read_rows(experiment_id="exp-a")
    assert {row["event_id"] for row in matched} == {"a"}
    recent = store.read_rows(since="2026-08-28T12:00:00Z")
    assert {row["event_id"] for row in recent} == {"b", "untagged"}


def test_track_read_rows_since_indexes_old_event_ids(tmp_path) -> None:
    output = local_output(tmp_path)
    store = TrackStore(output)
    store.append_accepted_rows(
        [
            _row(event_id="old", occurred_at="2026-08-20T12:00:00Z"),
            _row(event_id="new", occurred_at="2026-08-28T13:00:00Z"),
        ]
    )
    store.backend._known_ids = None
    recent = store.read_rows(since="2026-08-28T12:00:00Z")
    assert {row["event_id"] for row in recent} == {"new"}
    assert store.backend._known_ids is not None
    assert {"old", "new"} <= store.backend._known_ids


def test_track_read_rows_since_drops_untimed(tmp_path) -> None:
    output = local_output(tmp_path)
    store = TrackStore(output)
    store.append_accepted_rows([_row(event_id="timed", occurred_at="2026-08-28T13:00:00Z")])
    path = tmp_path / "track.jsonl"
    path.write_text(
        path.read_text()
        + json.dumps(
            {
                "kind": "impression",
                "user_id": "alice",
                "item_id": "ipa-001",
                "rank": 1,
                "occurred_at": "",
                "event_id": "untimed",
            }
        )
        + "\n"
    )
    assert {row["event_id"] for row in store.read_rows(since="2026-08-28T12:00:00Z")} == {"timed"}


def test_track_read_rows_filters_db(track_db_output) -> None:
    store = TrackStore(track_db_output)
    store.append_accepted_rows(
        [
            _row(event_id="a", experiment_id="exp-a", occurred_at="2026-08-28T10:00:00Z"),
            _row(event_id="b", experiment_id="exp-b", occurred_at="2026-08-28T12:00:00Z"),
            _row(event_id="untagged", experiment_id="", occurred_at="2026-08-28T13:00:00Z"),
        ]
    )
    matched = store.read_rows(experiment_id="exp-a")
    assert {row["event_id"] for row in matched} == {"a"}
    recent = store.read_rows(since="2026-08-28T12:00:00Z")
    assert {row["event_id"] for row in recent} == {"b", "untagged"}


def test_track_read_rows_db_since_uses_instant(track_db_output) -> None:
    store = TrackStore(track_db_output)
    offset = {
        "kind": "impression",
        "user_id": "alice",
        "item_id": "ipa-001",
        "rank": 1,
        "occurred_at": "2026-08-29T00:30:00-05:00",
        "event_id": "offset",
        "variant": None,
        "experiment_id": None,
        "generated_at": None,
    }
    store.append_accepted_rows([_row(event_id="early", occurred_at="2026-08-28T12:00:00Z"), offset])
    recent = store.read_rows(since="2026-08-29T05:00:00+00:00")
    assert {row["event_id"] for row in recent} == {"offset"}


def test_track_read_history_generated_ats_skips_other_parts(tmp_path) -> None:
    output = local_output(tmp_path)
    recs = pd.DataFrame([{"user_id": "alice", "item_id": "ipa-001", "rank": 1, "source": "personalized"}])
    store = TrackStore(output)
    store.append_history(recs, generated_at="2026-08-28T03:00:00+00:00")
    store.append_history(recs, generated_at="2026-08-29T03:00:00+00:00")
    history = store.read_history(generated_ats=["2026-08-29T03:00:00+00:00"])
    assert len(history) == 1
    assert str(history.iloc[0]["generated_at"]) == "2026-08-29T03:00:00+00:00"
    assert store.read_history(generated_ats=[]).empty
    assert len(store.read_history(since="2026-08-29T00:00:00+00:00")) == 1


def test_track_read_history_since_skips_older_part_files(tmp_path) -> None:
    output = local_output(tmp_path)
    recs = pd.DataFrame([{"user_id": "alice", "item_id": "ipa-001", "rank": 1, "source": "personalized"}])
    store = TrackStore(output)
    store.append_history(recs, generated_at="2026-08-28T03:00:00+00:00")
    store.append_history(recs, generated_at="2026-08-29T03:00:00+00:00")
    old = tmp_path / "recommendation_history" / "2026-08-28T03-00-00+00-00.parquet"
    old.write_bytes(b"not parquet")
    history = store.read_history(since="2026-08-29T00:00:00+00:00")
    assert len(history) == 1
    assert str(history.iloc[0]["generated_at"]) == "2026-08-29T03:00:00+00:00"


def test_track_read_history_s3_since_skips_older_parts(s3_options) -> None:
    import boto3

    client = boto3.client("s3", region_name="us-east-1")
    output = IOSettings(kind="dataset", options=s3_options)
    recs = pd.DataFrame([{"user_id": "alice", "item_id": "ipa-001", "rank": 1, "source": "personalized"}])
    store = TrackStore(output)
    store.append_history(recs, generated_at="2026-08-28T03:00:00+00:00")
    store.append_history(recs, generated_at="2026-08-29T03:00:00+00:00")
    client.put_object(
        Bucket=s3_options["bucket"],
        Key=f"{s3_options['prefix']}/recommendation_history/2026-08-28T03-00-00+00-00.parquet",
        Body=b"not parquet",
    )
    history = store.read_history(since="2026-08-29T00:00:00+00:00")
    assert len(history) == 1
    assert str(history.iloc[0]["generated_at"]) == "2026-08-29T03:00:00+00:00"


def test_track_read_history_sqlite_generated_ats(tmp_path) -> None:
    output = sqlite_output(tmp_path / "track.db")
    recs = pd.DataFrame([{"user_id": "alice", "item_id": "ipa-001", "rank": 1, "source": "personalized"}])
    store = TrackStore(output)
    store.append_history(recs, generated_at="2026-08-28T03:00:00+00:00")
    store.append_history(recs, generated_at="2026-08-29T03:00:00+00:00")
    history = store.read_history(generated_ats=["2026-08-29T03:00:00+00:00"])
    assert len(history) == 1
    assert len(store.read_history(generated_ats=["2026-08-29T03:00:00Z"])) == 1
    assert len(store.read_history(since="2026-08-29T00:00:00+00:00")) == 1


def test_jsonl_append_retries_after_write_failure(tmp_path, monkeypatch) -> None:
    output = local_output(tmp_path)
    store = TrackStore(output)
    with monkeypatch.context() as patched:
        patched.setattr("cicerone.track.store_dataset.append_storage_bytes", raising(OSError("disk full")))
        with pytest.raises(OSError, match="disk full"):
            store.append_accepted_rows([_row(event_id="retry-1")])
    accepted = store.append_accepted_rows([_row(event_id="retry-1")])
    assert [row["event_id"] for row in accepted] == ["retry-1"]
    assert [row["event_id"] for row in store.read_rows()] == ["retry-1"]


def test_track_read_history_generated_ats_matches_z_and_offset(tmp_path) -> None:
    output = local_output(tmp_path)
    recs = pd.DataFrame([{"user_id": "alice", "item_id": "ipa-001", "rank": 1, "source": "personalized"}])
    store = TrackStore(output)
    store.append_history(recs, generated_at="2026-08-28T03:00:00+00:00")
    history = store.read_history(generated_ats=["2026-08-28T03:00:00Z"])
    assert len(history) == 1


def test_track_read_history_generated_ats_skips_glob_when_exact_name_exists(tmp_path, monkeypatch) -> None:
    from pathlib import Path

    output = local_output(tmp_path)
    recs = pd.DataFrame([{"user_id": "alice", "item_id": "ipa-001", "rank": 1, "source": "personalized"}])
    store = TrackStore(output)
    store.append_history(recs, generated_at="2026-08-29T03:00:00+00:00")
    history_dir = tmp_path / "recommendation_history"
    original = Path.glob

    def _glob(self: Path, pattern: str, *args, **kwargs):
        if self.resolve() == history_dir.resolve():
            raise AssertionError("glob should not run when exact history parts exist")
        return original(self, pattern, *args, **kwargs)

    monkeypatch.setattr(Path, "glob", _glob)
    history = store.read_history(generated_ats=["2026-08-29T03:00:00+00:00"])
    assert len(history) == 1


def test_track_read_history_s3_empty_exact_key_skips_list(monkeypatch, s3_options) -> None:
    import boto3

    from cicerone.track import store_dataset
    from cicerone.track.store_common import HISTORY_COLUMNS, HISTORY_DIR
    from cicerone.track.store_dataset import history_part_name

    stamp = "2026-08-29T03:00:00+00:00"
    client = boto3.client("s3", region_name="us-east-1")
    buf = BytesIO()
    pd.DataFrame(columns=list(HISTORY_COLUMNS)).to_parquet(buf, index=False)
    client.put_object(
        Bucket=s3_options["bucket"],
        Key=f"{s3_options['prefix']}/{HISTORY_DIR}/{history_part_name(stamp)}",
        Body=buf.getvalue(),
    )
    output = IOSettings(kind="dataset", options=s3_options)

    monkeypatch.setattr(
        store_dataset,
        "_list_s3_parquet_keys",
        raising(AssertionError("list should not run when the exact history key exists")),
    )
    history = TrackStore(output).read_history(generated_ats=[stamp])
    assert history.empty


def test_track_read_history_s3_generated_ats_skips_list_when_exact_key_exists(
    monkeypatch, s3_options
) -> None:

    from cicerone.track import store_dataset

    output = IOSettings(kind="dataset", options=s3_options)
    recs = pd.DataFrame([{"user_id": "alice", "item_id": "ipa-001", "rank": 1, "source": "personalized"}])
    store = TrackStore(output)
    store.append_history(recs, generated_at="2026-08-29T03:00:00+00:00")

    monkeypatch.setattr(
        store_dataset,
        "_list_s3_parquet_keys",
        raising(AssertionError("list should not run when exact history keys exist")),
    )
    history = store.read_history(generated_ats=["2026-08-29T03:00:00+00:00"])
    assert len(history) == 1


def test_track_read_history_s3_generated_ats_matches_z_and_offset(s3_options) -> None:
    output = IOSettings(kind="dataset", options=s3_options)
    recs = pd.DataFrame([{"user_id": "alice", "item_id": "ipa-001", "rank": 1, "source": "personalized"}])
    store = TrackStore(output)
    store.append_history(recs, generated_at="2026-08-28T03:00:00+00:00")
    history = store.read_history(generated_ats=["2026-08-28T03:00:00Z"])
    assert len(history) == 1


def test_track_db_existing_ids_skip_empty_ids() -> None:
    from cicerone.track.store_db import _existing_event_ids

    assert _existing_event_ids(None, "recommendation_track", ["", ""]) == set()


def test_build_track_backend_picks_the_output_kind(tmp_path) -> None:
    from cicerone.track.store import build_track_backend
    from cicerone.track.store_dataset import TrackDatasetBackend
    from cicerone.track.store_db import TrackDbBackend

    db = sqlite_output(tmp_path / "track.db")
    dataset = local_output(tmp_path)
    store = TrackStore(db)
    assert isinstance(store.backend, TrackDbBackend)
    assert isinstance(TrackStore(dataset).backend, TrackDatasetBackend)
    assert isinstance(build_track_backend(dataset, store.fence), TrackDatasetBackend)


@pytest.mark.parametrize("kind", ["dataset", "db"])
def test_track_writes_encode_before_taking_the_writer_lease(tmp_path, kind) -> None:
    output = local_output(tmp_path) if kind == "dataset" else sqlite_output(tmp_path / "out.db")
    store = TrackStore(
        output,
        fence=WriteFence(
            FakeLock(
                acquires=raising(AssertionError("encoding must fail before the writer lease is taken")),
                owned=False,
            )
        ),
    )
    with pytest.raises(TypeError):
        store.write_eval({"report": object()})
    assert not (tmp_path / "track_eval.json").exists()


def test_track_table_quotes_its_columns_for_the_dialect():
    # rank is reserved on MySQL.
    from sqlalchemy.dialects import mysql

    from cicerone.locks import WriteFence
    from cicerone.track.store_db import TrackDbBackend

    dialect = mysql.dialect()
    executed: list[str] = []
    conn = SimpleNamespace(
        dialect=dialect, execute=lambda statement: executed.append(str(statement.compile(dialect=dialect)))
    )

    TrackDbBackend(
        {"database_url": "sqlite+pysqlite://", "track_table": "track"}, WriteFence()
    )._ensure_track_table(conn)

    assert "`rank` INTEGER" in executed[0]
    assert executed[0].strip().startswith("CREATE TABLE IF NOT EXISTS track (")
    assert "event_id VARCHAR(255) COLLATE utf8mb4_0900_bin NOT NULL" in executed[0]
    assert "PRIMARY KEY (event_id)" in executed[0]
    assert "CHARSET=utf8mb4" in executed[0]
    assert "ENGINE=InnoDB" in executed[0]


_TRACK_COLUMNS = [
    ("event_id", "TEXT", False),
    ("kind", "TEXT", False),
    ("user_id", "TEXT", False),
    ("item_id", "TEXT", False),
    ("rank", "INTEGER", True),
    ("occurred_at", "TEXT", False),
    ("variant", "TEXT", True),
    ("experiment_id", "TEXT", True),
    ("generated_at", "TEXT", True),
    ("surface", "TEXT", True),
]


def _stored_columns(store, output) -> list[tuple[str, str, bool]]:
    store.append_accepted_rows([_row()])
    table = output.options["track_table"]
    engine = store.backend.engine()
    assert inspect(engine).get_pk_constraint(table)["constrained_columns"] == ["event_id"]
    return stored_column_types(engine, table)


def test_track_db_table_keeps_column_types_and_order(non_mysql_track_output) -> None:
    store = TrackStore(non_mysql_track_output)
    assert _stored_columns(store, non_mysql_track_output) == _TRACK_COLUMNS


def test_track_db_table_on_mysql_bounds_only_event_id(mysql_track_output) -> None:
    store = TrackStore(mysql_track_output)
    assert _stored_columns(store, mysql_track_output) == [("event_id", "VARCHAR", False), *_TRACK_COLUMNS[1:]]
    event_id = inspect(store.backend.engine()).get_columns(mysql_track_output.options["track_table"])[0]
    assert event_id["type"].length == 255
    assert event_id["type"].collation == "utf8mb4_0900_bin"


def test_track_db_appends_to_a_table_from_the_previous_create_statement(non_mysql_track_output) -> None:
    store = TrackStore(non_mysql_track_output)
    engine = store.backend.engine()
    table = quote_identifier(engine, non_mysql_track_output.options["track_table"])
    with engine.begin() as conn:
        conn.execute(
            text(
                f"CREATE TABLE {table} (event_id TEXT PRIMARY KEY, kind TEXT NOT NULL, "
                "user_id TEXT NOT NULL, item_id TEXT NOT NULL, rank INTEGER, occurred_at TEXT NOT NULL, "
                "variant TEXT, experiment_id TEXT, generated_at TEXT)"
            )
        )
        conn.execute(
            text(
                f"INSERT INTO {table} (event_id, kind, user_id, item_id, occurred_at) "
                "VALUES ('seed', 'click', 'alice', 'ipa-001', '2026-08-28T12:00:00+00:00')"
            )
        )
    assert len(store.append_accepted_rows([_row()])) == 1
    assert len(store.append_accepted_rows([_row()])) == 0
    assert {row["event_id"] for row in store.read_rows()} == {"seed", "imp-1"}


def test_track_db_reads_nothing_before_the_table_exists(track_db_output) -> None:
    assert TrackStore(track_db_output).read_rows() == []


def _capture_statements(store) -> list[str]:
    statements: list[str] = []
    event.listen(store.backend.engine(), "before_cursor_execute", lambda *args: statements.append(args[2]))
    return statements


def test_track_db_creates_the_table_once_per_store_on_mysql(mysql_track_output) -> None:
    store = TrackStore(mysql_track_output)
    statements = _capture_statements(store)
    store.append_accepted_rows([_row()])
    store.append_accepted_rows([_row(event_id="imp-2")])
    assert sum("CREATE TABLE" in sql for sql in statements) == 1
    assert len(store.read_rows()) == 2


def test_track_db_retries_a_failed_create_on_mysql(mysql_track_output) -> None:
    store = TrackStore(mysql_track_output)
    failures = [RuntimeError("create failed")]

    def fail_first_create(*args) -> None:
        if "CREATE TABLE" in args[2] and failures:
            raise failures.pop()

    event.listen(store.backend.engine(), "before_cursor_execute", fail_first_create)
    with pytest.raises(RuntimeError, match="create failed"):
        store.append_accepted_rows([_row()])
    assert len(store.append_accepted_rows([_row()])) == 1


def test_track_db_dropped_table_stays_gone_until_a_new_store_on_mysql(mysql_track_output) -> None:
    store = TrackStore(mysql_track_output)
    store.append_accepted_rows([_row()])
    engine = store.backend.engine()
    with engine.begin() as conn:
        table = quote_identifier(conn, mysql_track_output.options["track_table"])
        conn.execute(text(f"DROP TABLE {table}"))
    with pytest.raises(SQLAlchemyError):
        store.append_accepted_rows([_row()])
    assert len(TrackStore(mysql_track_output).append_accepted_rows([_row()])) == 1


def test_track_db_creates_the_table_on_every_append_on_other_backends(non_mysql_track_output) -> None:
    store = TrackStore(non_mysql_track_output)
    statements = _capture_statements(store)
    store.append_accepted_rows([_row()])
    store.append_accepted_rows([_row(event_id="imp-2")])
    assert sum("CREATE TABLE" in sql for sql in statements) == 2


def test_track_db_duplicate_event_ids_keep_the_first_row(track_db_output) -> None:
    store = TrackStore(track_db_output)
    assert len(store.append_accepted_rows([_row(), _row(item_id="same-batch")])) == 1
    assert len(store.append_accepted_rows([_row(item_id="later-batch")])) == 0
    assert len(store.append_accepted_rows([_row(item_id="later-batch"), _row(event_id="imp-2")])) == 1
    rows = {row["event_id"]: row["item_id"] for row in store.read_rows()}
    assert rows == {"imp-1": "ipa-001", "imp-2": "ipa-001"}


def test_track_db_insert_ignores_a_duplicate_the_precheck_missed(track_db_output, monkeypatch) -> None:
    store = TrackStore(track_db_output)
    store.append_accepted_rows([_row()])
    monkeypatch.setattr("cicerone.track.store_db._existing_event_ids", lambda *_args: set())
    statements = _capture_statements(store)

    # Counted as accepted: the store can't tell the insert dropped it.
    assert len(store.append_accepted_rows([_row(item_id="racing-writer")])) == 1

    assert [row["item_id"] for row in store.read_rows()] == ["ipa-001"]
    # VALUES(col) warns as deprecated on MySQL 8.4.
    assert not any("= VALUES(" in sql for sql in statements)


def test_track_db_concurrent_stores_keep_one_row(track_db_output) -> None:
    stores = [TrackStore(track_db_output) for _ in range(8)]
    stores[0].append_accepted_rows([_row(event_id="created-first")])
    row = _row()
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda store: len(store.append_accepted_rows([row])), stores))
    assert sorted(row["event_id"] for row in stores[0].read_rows()) == ["created-first", "imp-1"]


def test_track_db_rolls_back_rows_when_the_fence_is_lost_after_insert(track_db_output) -> None:
    from cicerone.locks import LockLostError

    # Checked on the lease, before the insert, then after it.
    fence = FenceCheck(3)
    store = TrackStore(track_db_output, fence=retrain_fence(None, fence))
    with pytest.raises(LockLostError, match="retrain lock lost before write"):
        store.append_accepted_rows([_row()])
    assert fence.calls == 3
    assert store.read_rows() == []


def test_track_db_inserts_in_key_order_on_mysql_and_reports_in_input_order(mysql_track_output) -> None:
    store = TrackStore(mysql_track_output)
    batches: list[Any] = []
    event.listen(store.backend.engine(), "before_cursor_execute", lambda *args: batches.append(args[3]))

    accepted = store.append_accepted_rows([_row(event_id="b"), _row(event_id="a")])

    assert [row["event_id"] for row in accepted] == ["b", "a"]
    assert [params["event_id"] for params in batches[-1]] == ["a", "b"]


def test_track_db_keeps_input_order_on_other_backends(non_mysql_track_output) -> None:
    store = TrackStore(non_mysql_track_output)
    store.append_accepted_rows([_row(event_id="b"), _row(event_id="a")])
    assert [row["event_id"] for row in store.read_rows()] == ["b", "a"]


def test_track_db_rejects_values_mysql_would_clamp(mysql_track_output) -> None:
    # INSERT IGNORE would store the clamped value with only a warning.
    store = TrackStore(mysql_track_output)
    row = _row()
    row["rank"] = 2**40
    with pytest.raises(DataError):
        store.append_accepted_rows([row])
    assert store.read_rows() == []


def test_insert_for_an_unsupported_dialect_names_the_supported_ones() -> None:
    from sqlalchemy import Column, Engine, MetaData, Table, Text

    from cicerone.track.store_db import _insert_ignoring_duplicates

    engine = SimpleNamespace(dialect=SimpleNamespace(name="oracle"))
    table = Table("track", MetaData(), Column("event_id", Text, primary_key=True))
    with pytest.raises(ConfigError, match="mysql, postgresql, sqlite, not oracle"):
        _insert_ignoring_duplicates(cast(Engine, engine), table)


def test_track_db_event_ids_differing_by_case_accent_or_trailing_space_stay_distinct(track_db_output) -> None:
    store = TrackStore(track_db_output)
    # normalize_track strips ids, so only a direct store call can pass the trailing space.
    ids = {"ABC", "abc", "ábc", "abc "}
    assert (
        len(store.append_accepted_rows([{**_row(), "event_id": event_id} for event_id in sorted(ids)])) == 4
    )
    assert (
        len(store.append_accepted_rows([{**_row(), "event_id": event_id} for event_id in sorted(ids)])) == 0
    )
    assert {row["event_id"] for row in store.read_rows()} == ids


def test_track_db_read_filters_stay_exact(track_db_output) -> None:
    store = TrackStore(track_db_output)
    store.append_accepted_rows(
        [
            _row(event_id="upper", experiment_id="EXP"),
            _row(event_id="lower", experiment_id="exp"),
            _row(event_id="accent", experiment_id="éxp"),
        ]
    )
    statements = _capture_statements(store)
    assert {row["event_id"] for row in store.read_rows(experiment_id="exp")} == {"lower"}
    assert any("experiment_id = " in sql for sql in statements)
    assert store.read_rows(kind="IMPRESSION") == []
    assert any("kind = " in sql for sql in statements)
    assert len(store.read_rows(kind="impression")) == 3


def test_track_db_stores_timestamps_as_written(track_db_output) -> None:
    store = TrackStore(track_db_output)
    row = _row(occurred_at="2026-08-28T12:00:00.123456+02:00", generated_at="2026-08-28T03:00:00+00:00")
    store.append_accepted_rows([row])
    stored = store.read_rows()[0]
    assert stored["occurred_at"] == row["occurred_at"]
    assert stored["generated_at"] == "2026-08-28T03:00:00+00:00"
    assert store.read_rows(since="2026-08-28T10:00:00+00:00") != []
    assert store.read_rows(since="2026-08-28T10:00:01+00:00") == []


_LONGEST_VALUES = [
    pytest.param({"event_id": "x" * 255}, id="event_id-ascii"),
    pytest.param({"event_id": "😀" * 255}, id="event_id-4-byte"),
    pytest.param({"user_id": "x" * 65535}, id="user_id-ascii"),
    pytest.param({"item_id": "é" * 32767 + "x"}, id="item_id-2-byte"),
    pytest.param({"variant": "x" * 65535}, id="variant"),
    pytest.param({"experiment_id": "x" * 65535}, id="experiment_id"),
    pytest.param({"generated_at": "x" * 65535}, id="generated_at"),
]
_TOO_LONG_VALUES = [
    pytest.param({"event_id": "x" * 256}, "event_id is longer than 255 characters", id="event_id-ascii"),
    pytest.param({"event_id": "😀" * 256}, "event_id is longer than 255 characters", id="event_id-4-byte"),
    pytest.param({"user_id": "x" * 65536}, "user_id is longer than 65535 bytes", id="user_id-ascii"),
    pytest.param({"item_id": "é" * 32768}, "item_id is longer than 65535 bytes", id="item_id-2-byte"),
    pytest.param({"variant": "x" * 65536}, "variant is longer than 65535 bytes", id="variant"),
    pytest.param({"experiment_id": "x" * 65536}, "experiment_id is longer", id="experiment_id"),
    pytest.param({"generated_at": "x" * 65536}, "generated_at is longer", id="generated_at"),
]
_TOO_LONG_OVERRIDES = [pytest.param(param.values[0], id=param.id) for param in _TOO_LONG_VALUES]


@pytest.mark.parametrize("overrides", _LONGEST_VALUES)
def test_track_db_stores_the_longest_values_on_every_backend(track_db_output, overrides) -> None:
    store = TrackStore(track_db_output)
    assert len(store.append_accepted_rows([_row(**overrides)])) == 1
    (stored,) = store.read_rows()
    for name, value in overrides.items():
        assert stored[name] == value


@pytest.mark.parametrize(("overrides", "message"), _TOO_LONG_VALUES)
@pytest.mark.parametrize("too_long_first", [True, False], ids=["too-long-first", "too-long-last"])
def test_track_db_rejects_a_batch_with_a_too_long_value_on_mysql(
    mysql_track_output, overrides, message, too_long_first
) -> None:
    store = TrackStore(mysql_track_output)
    batch = [_row(event_id="good"), _row(**{"event_id": "bad", **overrides})]
    with pytest.raises(TrackNormalizeError, match=message):
        store.append_accepted_rows(batch[::-1] if too_long_first else batch)
    assert store.read_rows() == []


@pytest.mark.parametrize("column", ["kind", "occurred_at"])
def test_track_db_rejects_too_long_columns_normalize_bounds_on_mysql(mysql_track_output, column) -> None:
    store = TrackStore(mysql_track_output)
    with pytest.raises(TrackNormalizeError, match=f"{column} is longer than 65535 bytes"):
        store.append_accepted_rows([{**_row(), column: "x" * 65536}])
    assert store.read_rows() == []


@pytest.mark.parametrize("column", ["event_id", "user_id"])
def test_track_db_rejects_a_lone_surrogate_on_mysql(mysql_track_output, column) -> None:
    store = TrackStore(mysql_track_output)
    with pytest.raises(TrackNormalizeError, match=f"{column} is not valid UTF-8 text"):
        store.append_accepted_rows([{**_row(), column: "\ud800"}])
    assert store.read_rows() == []


@pytest.mark.parametrize("overrides", _TOO_LONG_OVERRIDES)
def test_track_db_accepts_too_long_values_on_other_backends(non_mysql_track_output, overrides) -> None:
    store = TrackStore(non_mysql_track_output)
    assert (
        len(store.append_accepted_rows([_row(event_id="good"), _row(**{"event_id": "long", **overrides})]))
        == 2
    )
    assert len(store.read_rows()) == 2


_RECS = pd.DataFrame([{"user_id": "alice", "item_id": "ipa-001", "rank": 1, "source": "personalized"}])
_EVAL_COLUMNS = [("payload", "TEXT", False), ("written_at", "TEXT", False)]
_HISTORY_COLUMNS = [
    ("user_id", "TEXT", True),
    ("item_id", "TEXT", True),
    ("rank", "BIGINT", True),
    ("source", "TEXT", True),
    ("variant", "TEXT", True),
    ("generated_at", "TEXT", True),
]
_GENERATED_AT = "2026-08-28T03:00:00+00:00"


def test_persist_track_outputs_writes_eval_and_history_on_every_backend(track_db_output) -> None:
    store = TrackStore(track_db_output)
    persist_track_outputs(
        store, kind="db", eval_report={"ok": True}, recommendations=_RECS, generated_at=_GENERATED_AT
    )
    assert store.read_eval() == {"ok": True}
    stored = store.read_history().to_dict(orient="records")
    assert len(stored) == 1
    assert stored[0]["user_id"] == "alice"
    assert stored[0]["item_id"] == "ipa-001"
    assert stored[0]["rank"] == 1
    assert stored[0]["source"] == "personalized"
    assert stored[0]["generated_at"] == _GENERATED_AT
    assert len(store.append_accepted_rows([_row()])) == 1
    assert len(store.read_rows()) == 1


def test_eval_and_history_tables_keep_column_types_and_order(non_mysql_track_output) -> None:
    store = TrackStore(non_mysql_track_output)
    engine = store.backend.engine()
    store.write_eval({"ok": True})
    store.append_history(_RECS, generated_at=_GENERATED_AT)
    assert stored_column_types(engine, non_mysql_track_output.options["eval_table"]) == _EVAL_COLUMNS
    assert stored_column_types(engine, non_mysql_track_output.options["history_table"]) == _HISTORY_COLUMNS


def test_eval_and_history_tables_on_mysql_widen_only_the_payload(mysql_track_output) -> None:
    store = TrackStore(mysql_track_output)
    engine = store.backend.engine()
    store.write_eval({"ok": True})
    store.append_history(_RECS, generated_at=_GENERATED_AT)
    options = mysql_track_output.options
    payload_widened = [("payload", "MEDIUMTEXT", False), *_EVAL_COLUMNS[1:]]
    assert stored_column_types(engine, options["eval_table"]) == payload_widened
    assert stored_column_types(engine, options["history_table"]) == _HISTORY_COLUMNS


def test_eval_and_history_tables_set_engine_and_charset_for_mysql(tmp_path) -> None:
    backend = TrackStore(sqlite_output(tmp_path / "track.db")).backend
    assert_mysql_engine_and_charset(backend._eval_table, backend._history_table)


@pytest.mark.parametrize("previous_rank", [float("nan"), None], ids=["float-rank", "text-rank"])
def test_eval_and_history_append_to_previously_created_tables(non_mysql_track_output, previous_rank) -> None:
    store = TrackStore(non_mysql_track_output)
    options = non_mysql_track_output.options
    engine = store.backend.engine()
    previous = _RECS.assign(rank=[previous_rank], variant=None, generated_at="2026-08-27T03:00:00+00:00")
    with engine.begin() as conn:
        eval_table = quote_identifier(conn, options["eval_table"])
        conn.execute(text(f'CREATE TABLE {eval_table} ("payload" TEXT NOT NULL, "written_at" TEXT NOT NULL)'))
        previous.to_sql(options["history_table"], conn, index=False)
    history_types = stored_column_types(engine, options["history_table"])
    store.write_eval({"ok": True})
    store.append_history(_RECS, generated_at=_GENERATED_AT)
    store.append_history(_RECS.drop(columns="rank"), generated_at="2026-08-29T03:00:00+00:00")
    assert store.read_eval() == {"ok": True}
    assert len(store.read_history()) == 3
    assert stored_column_types(engine, options["eval_table"]) == _EVAL_COLUMNS
    assert stored_column_types(engine, options["history_table"]) == history_types


def test_write_eval_replaces_the_report_on_every_backend(track_db_output) -> None:
    store = TrackStore(track_db_output)
    assert store.read_eval() is None
    store.write_eval({"run": 1})
    store.write_eval({"run": 2})
    assert store.read_eval() == {"run": 2}
    with store.backend.engine().connect() as conn:
        table = quote_identifier(conn, track_db_output.options["eval_table"])
        assert conn.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar_one() == 1


def test_write_eval_stores_a_report_larger_than_text_on_every_backend(track_db_output) -> None:
    store = TrackStore(track_db_output)
    report = {"by_rank": ["x" * 1024] * 128}
    assert len(json.dumps(report)) > 65535
    store.write_eval(report)
    assert store.read_eval() == report


def test_write_eval_keeps_the_previous_report_when_the_fence_is_lost(track_db_output, monkeypatch) -> None:
    from cicerone.io.sql_rows import insert_sql
    from cicerone.locks import LockLostError

    held = {"ok": True}

    def _insert_sql(*args):
        held["ok"] = False
        return insert_sql(*args)

    store = TrackStore(track_db_output, fence=retrain_fence(None, lambda: held["ok"]))
    store.write_eval({"run": 1})
    monkeypatch.setattr("cicerone.io.sql_rows.insert_sql", _insert_sql)
    with pytest.raises(LockLostError):
        store.write_eval({"run": 2})
    held["ok"] = True
    assert store.read_eval() == {"run": 1}


def test_write_eval_too_large_for_mediumtext_keeps_the_previous_report_on_mysql(mysql_track_output) -> None:
    store = TrackStore(mysql_track_output)
    store.write_eval({"run": 1})
    with pytest.raises(DataError):
        store.write_eval({"run": 2, "by_rank": "x" * 2**24})
    assert store.read_eval() == {"run": 1}


def test_history_roundtrip_on_every_backend(track_db_output) -> None:
    store = TrackStore(track_db_output)
    assert store.read_history().empty
    first = pd.DataFrame(
        [
            {"user_id": "alice", "item_id": "🍺-1", "rank": 1, "source": "personalized", "variant": "a"},
            {"user_id": "bob", "item_id": "ipa-002", "rank": None, "source": None, "variant": None},
        ]
    )
    store.append_history(first, generated_at=_GENERATED_AT)
    store.append_history(_RECS, generated_at="2026-08-29T03:00:00+00:00")
    assert len(store.read_history()) == 3
    # The stored stamp matches however the caller spells the same instant.
    matched = store.read_history(generated_ats={"2026-08-28T03:00:00Z"})
    rows = {row["user_id"]: row for row in matched.to_dict(orient="records")}
    assert set(rows) == {"alice", "bob"}
    assert rows["alice"]["item_id"] == "🍺-1"
    assert rows["alice"]["rank"] == 1
    assert rows["alice"]["generated_at"] == _GENERATED_AT
    assert pd.isna(rows["bob"]["rank"])
    assert pd.isna(rows["bob"]["source"])
    assert store.read_history(since="2026-08-29T00:00:00+00:00")["user_id"].tolist() == ["alice"]


def test_history_without_a_rank_column_stores_null_on_every_backend(track_db_output) -> None:
    store = TrackStore(track_db_output)
    store.append_history(_RECS.drop(columns="rank"), generated_at=_GENERATED_AT)
    store.append_history(_RECS, generated_at="2026-08-29T03:00:00+00:00")
    ranks = store.read_history().sort_values("generated_at")["rank"].tolist()
    assert pd.isna(ranks[0])
    assert ranks[1] == 1


def test_history_too_long_for_text_writes_nothing_on_mysql(mysql_track_output) -> None:
    store = TrackStore(mysql_track_output)
    long_item = _RECS.assign(item_id=["x" * 65536])
    with pytest.raises(DataError):
        store.append_history(pd.concat([_RECS, long_item]), generated_at=_GENERATED_AT)
    assert store.read_history().empty


def test_persist_track_outputs_logs_a_history_too_long_for_mysql_and_keeps_eval(
    mysql_track_output, caplog
) -> None:
    store = TrackStore(mysql_track_output)
    persist_track_outputs(
        store,
        kind="db",
        eval_report={"ok": True},
        recommendations=_RECS.assign(item_id=["x" * 65536]),
        generated_at=_GENERATED_AT,
    )
    assert "Failed to append recommendation history" in caplog.text
    assert store.read_eval() == {"ok": True}
    assert store.read_history().empty


def test_persist_track_outputs_logs_a_report_too_large_for_mysql_and_still_writes_history(
    mysql_track_output, caplog
) -> None:
    store = TrackStore(mysql_track_output)
    store.write_eval({"run": 1})
    persist_track_outputs(
        store,
        kind="db",
        eval_report={"run": 2, "by_rank": "x" * 2**24},
        recommendations=_RECS,
        generated_at=_GENERATED_AT,
    )
    assert "Failed to write track eval" in caplog.text
    assert store.read_eval() == {"run": 1}
    assert len(store.read_history()) == 1


def test_by_source_uses_the_older_run_for_an_older_impression_on_every_backend(track_db_output) -> None:
    from cicerone.evaluation.context import concat_history, generated_ats_from_track, stamp_recommendations
    from cicerone.evaluation.tracking import evaluate_tracking

    older, current = "2026-08-27T03:00:00+00:00", _GENERATED_AT
    store = TrackStore(track_db_output)
    store.append_history(_RECS.assign(source="popular_fallback"), generated_at=older)
    store.append_accepted_rows(
        [
            _row(event_id="imp-old", generated_at=older),
            _row(event_id="clk-old", kind="click", occurred_at="2026-08-28T12:01:00Z", generated_at=older),
            _row(event_id="imp-new", user_id="bob", generated_at=current),
        ]
    )
    rows = store.read_rows()
    current_recs = pd.concat([_RECS, _RECS.assign(user_id="bob")], ignore_index=True)
    history = store.read_history(generated_ats=generated_ats_from_track(rows, current))
    report = evaluate_tracking(
        track_rows=rows,
        conversions=pd.DataFrame(),
        recommendations=concat_history(history, stamp_recommendations(current_recs, current)),
    )
    # Alice's current list says personalized; only stored history can say popular_fallback.
    assert report.by_source["popular_fallback"].n_impressions == 1
    assert report.by_source["popular_fallback"].n_clicks == 1
    assert report.by_source["personalized"].n_impressions == 1
    assert report.by_source["personalized"].n_clicks == 0


def test_history_new_table_stores_rank_as_bigint_when_the_first_frame_has_no_ranks(track_db_output) -> None:
    store = TrackStore(track_db_output)
    engine = store.backend.engine()
    store.append_history(_RECS.assign(rank=[float("nan")]), generated_at=_GENERATED_AT)
    assert stored_column_types(engine, track_db_output.options["history_table"]) == _HISTORY_COLUMNS


def test_history_on_an_existing_table_issues_no_ddl(tmp_path) -> None:
    # A role without schema CREATE can still append to a table someone else created.
    store = TrackStore(sqlite_output(tmp_path / "track.db"))
    store.append_history(_RECS, generated_at=_GENERATED_AT)
    statements: list[str] = []
    event.listen(store.backend.engine(), "before_cursor_execute", lambda *args: statements.append(args[2]))
    store.append_history(_RECS, generated_at="2026-08-29T03:00:00+00:00")
    assert len(store.read_history()) == 2
    assert not any("CREATE" in sql for sql in statements)


@pytest.mark.parametrize("write", ["eval", "history"])
def test_writer_that_lost_the_fence_creates_no_table_on_every_backend(track_db_output, write) -> None:
    from cicerone.locks import LockLostError

    # The first check is the lease; the second is the one before the DDL.
    store = TrackStore(track_db_output, fence=retrain_fence(None, FenceCheck(2)))
    with pytest.raises(LockLostError):
        if write == "eval":
            store.write_eval({"ok": True})
        else:
            store.append_history(_RECS, generated_at=_GENERATED_AT)
    assert not inspect(store.backend.engine()).has_table(track_db_output.options[f"{write}_table"])


def test_rank_less_history_keeps_the_null_parquet_type_on_a_dataset_output(tmp_path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    store = TrackStore(local_output(tmp_path))
    store.append_history(_RECS.drop(columns="rank"), generated_at=_GENERATED_AT)
    part = next((tmp_path / "recommendation_history").glob("*.parquet"))
    assert pq.read_schema(part).field("rank").type == pa.null()


def test_job_skips_eval_and_history_on_mariadb_with_one_warning(tmp_path, caplog) -> None:
    backend = TrackStore(sqlite_output(tmp_path / "track.db")).backend
    backend.engine = lambda: SimpleNamespace(dialect=SimpleNamespace(name="mariadb"))
    with caplog.at_level("WARNING", logger="cicerone.track.store_db"):
        backend.eval_writer({"ok": True})()
        backend.history_writer(_RECS, _GENERATED_AT)()
    warnings = [record for record in caplog.records if record.name == "cicerone.track.store_db"]
    assert len(warnings) == 1
    assert "aren't supported on MariaDB" in warnings[0].getMessage()


def test_normalize_track_surface_defaults_and_rejects_unknown() -> None:
    assert _row()["surface"] == "recommendations"
    assert _row(surface=None)["surface"] == "recommendations"
    assert _row(surface=" Popular ")["surface"] == "popular"
    for unknown in ("banner", "", " "):
        with pytest.raises(TrackNormalizeError, match=f"surface must be one of .* got '{unknown.strip()}'"):
            _row(surface=unknown)


def test_derived_event_id_separates_surfaces_and_keeps_older_ids() -> None:
    plain = _row(event_id=None)["event_id"]
    # Derived before rows had a surface.
    assert plain == "aa032d24-94bd-56ad-a355-ec720a3f3b74"
    assert _row(event_id=None, surface="recommendations")["event_id"] == plain
    assert len({plain, *(_row(event_id=None, surface=s)["event_id"] for s in ("popular", "latest"))}) == 3


def _create_track_table_without_surface(output) -> TrackStore:
    old = TrackStore(output)
    engine = old.backend.engine()
    current = old.backend._track_table
    before = store_table(
        current.name,
        *(
            Column(c.name, c.type, primary_key=c.primary_key, nullable=c.nullable)
            for c in list(current.c)[:-1]
        ),
    )
    seed = {key: value for key, value in _row(event_id="seed").items() if key != "surface"}
    with engine.begin() as conn:
        conn.execute(CreateTable(before))
        conn.execute(before.insert(), [seed])
    return old


def test_track_db_adds_the_surface_column_to_an_older_table(track_db_output) -> None:
    old = _create_track_table_without_surface(track_db_output)
    assert recommendation_rows(old.read_rows()) == old.read_rows()

    store = TrackStore(track_db_output)
    statements = _capture_statements(store)
    assert len(store.append_accepted_rows([_row(surface="popular")])) == 1
    assert len(store.append_accepted_rows([_row(event_id="imp-2")])) == 1
    assert sum("ALTER TABLE" in sql for sql in statements) == 1
    assert {row["event_id"]: row["surface"] for row in store.read_rows()} == {
        "seed": None,
        "imp-1": "popular",
        "imp-2": "recommendations",
    }
    assert {row["event_id"] for row in recommendation_rows(store.read_rows())} == {"seed", "imp-2"}


def test_track_db_concurrent_first_writes_survive_adding_the_column(track_db_output, monkeypatch) -> None:
    from cicerone.io import db_store

    _create_track_table_without_surface(track_db_output)
    both_saw_it_missing = threading.Barrier(2, timeout=10)
    real_inspect = db_store.inspect
    first_looks: list[int] = []

    class _Inspector:
        def __init__(self, inner) -> None:
            self.has_table = inner.has_table
            self._inner = inner

        def get_columns(self, table):
            columns = self._inner.get_columns(table)
            if threading.get_ident() not in first_looks:
                first_looks.append(threading.get_ident())
                both_saw_it_missing.wait()
            return columns

    monkeypatch.setattr(db_store, "inspect", lambda target: _Inspector(real_inspect(target)))
    rows = [_row(event_id=f"race-{index}", surface="popular") for index in range(2)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        written = list(
            pool.map(lambda row: len(TrackStore(track_db_output).append_accepted_rows([row])), rows)
        )
    assert written == [1, 1]
    assert len(first_looks) == 2
    surfaces = {row["event_id"]: row["surface"] for row in TrackStore(track_db_output).read_rows()}
    assert surfaces == {"seed": None, "race-0": "popular", "race-1": "popular"}
