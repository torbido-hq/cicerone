"""Shared test fakes."""

from __future__ import annotations

import importlib
import sys
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest

from cicerone.io.recommendation_reader_common import select_cold_start_fallback
from cicerone.io.recommendation_schema import filter_variant_rows

_LATEST_MANIFEST = {"generated_at": "2026-08-04T12:00:00+00:00"}


class RecordingConnection:
    """Records executed SQL; ``begin`` and ``begin_nested`` are no-op transactions."""

    def __init__(self, dialect: Any) -> None:
        self.dialect = dialect
        self.sql: list[str] = []

    @contextmanager
    def begin(self) -> Iterator[RecordingConnection]:
        yield self

    def begin_nested(self) -> RecordingConnection:
        return self

    def commit(self) -> None:
        pass

    def rollback(self) -> None:
        pass

    def execute(self, statement: Any) -> None:
        self.sql.append(str(statement))


class FakeInspector:
    """``sqlalchemy.inspect`` stand-in: every table exists or none does, with fixed column names."""

    def __init__(self, *, has_table: bool = True, columns: tuple[str, ...] = ()) -> None:
        self._has_table = has_table
        self._columns = columns

    def has_table(self, _table: str) -> bool:
        return self._has_table

    def get_columns(self, _table: str) -> list[dict[str, str]]:
        return [{"name": name} for name in self._columns]


class FakeS3Body:
    def __init__(self, payload: bytes, *, fail: bool = False) -> None:
        self._payload = payload
        self._fail = fail
        self.closed = False
        self.reads: list[int | None] = []

    def read(self, size: int | None = None) -> bytes:
        self.reads.append(size)
        if self._fail:
            raise RuntimeError("read failed")
        if size is None:
            return self._payload
        return self._payload[:size]

    def close(self) -> None:
        self.closed = True


class FakeS3Client:
    def __init__(self, body: FakeS3Body) -> None:
        self.body = body

    def get_object(self, **_kwargs: Any) -> dict[str, Any]:
        return {"Body": self.body}


def patch_parquet_reads(
    monkeypatch: Any, *, pushdown_error: BaseException | None = None
) -> list[dict[str, Any]]:
    """Record ``read_parquet`` calls; raise ``pushdown_error`` on reads with columns or filters."""
    from cicerone.io import options as io_options

    real = io_options.read_parquet
    calls: list[dict[str, Any]] = []

    def read(options: dict[str, Any], filename: str, *, columns: Any = None, filters: Any = None) -> Any:
        calls.append({"columns": columns, "filters": filters})
        if pushdown_error is not None and (columns is not None or filters is not None):
            raise pushdown_error
        return real(options, filename, columns=columns, filters=filters)

    monkeypatch.setattr(io_options, "read_parquet", read)
    return calls


def hide_module(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """Make ``import name`` fail as if its optional extra were not installed."""
    monkeypatch.setitem(sys.modules, name, None)


def patch_module_ref(monkeypatch: pytest.MonkeyPatch, target: str, **overrides: Any) -> None:
    """Replace ``target`` (``"pkg.mod.time"``) with a copy carrying ``overrides``; the real module stays."""
    owner, name = target.rsplit(".", 1)
    real = getattr(importlib.import_module(owner), name)
    monkeypatch.setattr(target, SimpleNamespace(**{**vars(real), **overrides}))


def fake_monotonic(monkeypatch: pytest.MonkeyPatch, target: str) -> SimpleNamespace:
    """Drive ``target`` (``"pkg.mod.time"``)'s ``monotonic`` from ``clock.now``; advance it to move time."""
    clock = SimpleNamespace(now=0.0)
    patch_module_ref(monkeypatch, target, monotonic=lambda: clock.now)
    return clock


def hold_threads(monkeypatch: pytest.MonkeyPatch, target: str) -> list[dict[str, Any]]:
    """Patch ``target`` (``"pkg.mod.threading"``) so started threads are recorded (their kwargs), not run."""
    started: list[dict[str, Any]] = []

    class _HeldThread(threading.Thread):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._held_kwargs = kwargs

        def start(self) -> None:
            started.append(self._held_kwargs)

    patch_module_ref(monkeypatch, target, Thread=_HeldThread)
    return started


class FakeSink:
    """Base for output sink fakes: no writer lock; subclasses add the writes a test needs."""

    def recommendations_write(self) -> AbstractContextManager[None]:
        return nullcontext()

    def ensure_writer_held(self) -> None:
        return None

    def applied_event_keys(self, keys: Sequence[str]) -> set[str]:
        return set()

    def model_artifact_fingerprint(self) -> str | None:
        return None

    def replace_model_artifact_if(self, payload: bytes, expected_fingerprint: str) -> bool:
        return False


class FakeReader:
    def __init__(self, recs: pd.DataFrame, items: pd.DataFrame | None = None):
        self._recs = recs
        self._items = items
        self._items_version = 0
        self.refresh_calls = 0
        self.get_items_calls = 0

    def refresh(self) -> None:
        self.refresh_calls += 1
        self._items_version += 1

    def get_recommendations(self, user_id: str, k: int, *, variant: str | None = None) -> pd.DataFrame:
        rows = self._recs[self._recs["user_id"] == user_id].sort_values("rank")
        rows = filter_variant_rows(rows, variant)
        return rows.head(k).reset_index(drop=True)

    def get_items(self) -> pd.DataFrame | None:
        self.get_items_calls += 1
        return self._items

    def items_version(self) -> int:
        return self._items_version

    def get_cold_start_fallback(self, k: int, *, variant: str | None = None) -> pd.DataFrame:
        rows = filter_variant_rows(self._recs, variant)
        return select_cold_start_fallback(rows, k)

    def present_variant_names(self) -> tuple[str, ...] | None:
        return None

    def configure_item_filters(
        self,
        *,
        category_column: str | None = None,
        availability_filters=(),
    ) -> None:
        del category_column, availability_filters
        self._items_version += 1


class FakeManifest:
    def __init__(
        self,
        latest: dict[str, Any] | None = _LATEST_MANIFEST,
        history: list[dict[str, Any]] | None = None,
    ) -> None:
        self._latest = dict(latest) if latest is _LATEST_MANIFEST else latest
        self._history = history if history is not None else ([self._latest] if self._latest else [])

    def read_latest(self) -> dict[str, Any] | None:
        return self._latest

    def read_recent(self, limit: int) -> list[dict[str, Any]]:
        return self._history[:limit]


class FakeGuard:
    def __init__(self, result: bool = True):
        self.result = result
        self.calls: list[str] = []

    def trigger(self, triggered_by: str) -> bool:
        self.calls.append(triggered_by)
        return self.result


class FakeLock:
    """LockBackend that records ``acquire`` / ``owned`` / ``release`` calls in ``events``.

    ``acquires`` and ``owned`` are fixed answers or callables.
    """

    def __init__(
        self, *, acquires: bool | Callable[[], bool] = True, owned: bool | Callable[[], bool] = True
    ) -> None:
        self.acquires = acquires
        self.is_owned = owned
        self.events: list[str] = []

    def acquire(self) -> bool:
        self.events.append("acquire")
        return self.acquires() if callable(self.acquires) else self.acquires

    def release(self) -> None:
        self.events.append("release")

    def owned(self) -> bool:
        self.events.append("owned")
        return self.is_owned() if callable(self.is_owned) else self.is_owned

    def is_locked(self) -> bool:
        return True


class FakePublisher:
    """Records publish attempts, published frames and ``close`` calls; a ``*_error`` makes that step raise."""

    def __init__(
        self,
        *,
        connect_error: BaseException | None = None,
        publish_error: BaseException | None = None,
        close_error: BaseException | None = None,
    ) -> None:
        self.connect_error = connect_error
        self.publish_error = publish_error
        self.close_error = close_error
        self.publish_attempts = 0
        self.published: list[pd.DataFrame] = []
        self.closes = 0

    def connect(self) -> None:
        if self.connect_error is not None:
            raise self.connect_error

    def publish(self, df: pd.DataFrame, *, user_ids: Sequence[str] | None = None) -> None:
        self.publish_attempts += 1
        if self.publish_error is not None:
            raise self.publish_error
        self.published.append(df.copy())

    def close(self) -> None:
        self.closes += 1
        if self.close_error is not None:
            raise self.close_error


class FenceCheck:
    """Fence check that passes for the first ``fail_at - 1`` calls, then fails."""

    def __init__(self, fail_at: int) -> None:
        self.fail_at = fail_at
        self.calls = 0

    def __call__(self) -> bool:
        self.calls += 1
        return self.calls < self.fail_at


class raising:
    """Callable that raises ``exc``; ``calls`` counts invocations so tests can prove the patch was reached."""

    def __init__(self, exc: BaseException) -> None:
        self.exc = exc
        self.calls = 0

    def __call__(self, *_args: Any, **_kwargs: Any) -> Any:
        self.calls += 1
        raise self.exc
