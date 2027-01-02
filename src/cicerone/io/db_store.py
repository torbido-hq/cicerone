"""Database input/output via SQLAlchemy.

Options: database_url (required); optional table names / raw SQL overrides
(events_query, users_query, items_query). Identifiers come from trusted
deploy-time config only.

NOTE: upgrading an existing recommendations table for optional ``reasons``
needs ``ALTER TABLE … ADD COLUMN reasons TEXT``; pandas to_sql(append) will
not add the column. Experiments similarly need ``ALTER TABLE … ADD COLUMN variant TEXT``.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

import pandas as pd
from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    Connection,
    DateTime,
    Double,
    Engine,
    Float,
    Index,
    LargeBinary,
    MetaData,
    String,
    Table,
    Text,
    bindparam,
    delete,
    insert,
    inspect,
    select,
    text,
)
from sqlalchemy.dialects.mysql import DATETIME, LONGBLOB
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.types import TypeEngine

from cicerone.config.constants import DEFAULT_MAX_ARTIFACT_BYTES, MYSQL_KEY_CHARS
from cicerone.io.applied_events import DEFAULT_APPLIED_EVENTS_TABLE, applied_cutoff, chunked
from cicerone.io.base import manifest_newer
from cicerone.io.db_errors import MISSING_TABLE_ERRORS, is_missing_column_error, is_missing_table_error
from cicerone.io.engines import (
    TEXT_KEY_TYPE,
    create_db_engine,
    is_mysql_family,
    quote_identifier,
    savepoint_safe_begin,
    sql_source,
    store_table,
)
from cicerone.io.options import (
    readonly_select,
    reject_oversize,
    require_option,
    sql_identifier,
    table_option,
)
from cicerone.io.recommendation_schema import (
    ITEM_COLUMN,
    RANK_COLUMN,
    REASONS_COLUMN,
    SCORE_COLUMN,
    SOURCE_COLUMN,
    VARIANT_COLUMN,
    recommendations_sql_names,
)
from cicerone.io.replace_users import RecommendationSchemaError, normalize_replace_user_ids
from cicerone.io.surfaces import NEIGHBOR_ITEM_COLUMN
from cicerone.io.user_lookup import (
    OCCURRED_AT_COLUMN,
    filter_rows_for_user,
    newest_events,
    newest_events_by_user,
)
from cicerone.item_scores import ITEM_SCORES_COLUMNS, normalize_item_scores
from cicerone.locks import WriteFence

logger = logging.getLogger(__name__)

_SQL_HISTORY_OVERFETCH = 8


DEFAULT_EVENTS_TABLE = "events"
DEFAULT_USERS_TABLE = "users"
DEFAULT_ITEMS_TABLE = "items"
DEFAULT_RECOMMENDATIONS_TABLE = "recommendations"
DEFAULT_MANIFEST_TABLE = "recommendation_runs"
DEFAULT_MODEL_ARTIFACT_TABLE = "model_artifacts"
# Separate from DEFAULT_ITEMS_TABLE so shared in/out DBs do not clobber source items.
DEFAULT_RECOMMENDATION_ITEMS_TABLE = "recommendation_items"
DEFAULT_EXPOSURES_TABLE = "recommendation_exposures"
DEFAULT_EXPERIMENT_STATE_TABLE = "experiment_state"
DEFAULT_TRACK_TABLE = "recommendation_track"
DEFAULT_EVAL_TABLE = "recommendation_eval"
DEFAULT_HISTORY_TABLE = "recommendation_history"
DEFAULT_ITEM_SCORES_TABLE = "item_scores"
DEFAULT_POPULAR_TABLE = "recommendation_popular"
DEFAULT_LATEST_TABLE = "recommendation_latest"
DEFAULT_NEIGHBORS_TABLE = "item_neighbors"


DEFAULT_DB_TABLES = frozenset(
    {
        DEFAULT_EVENTS_TABLE,
        DEFAULT_USERS_TABLE,
        DEFAULT_ITEMS_TABLE,
        DEFAULT_RECOMMENDATIONS_TABLE,
        DEFAULT_MANIFEST_TABLE,
        DEFAULT_MODEL_ARTIFACT_TABLE,
        DEFAULT_RECOMMENDATION_ITEMS_TABLE,
        DEFAULT_EXPOSURES_TABLE,
        DEFAULT_EXPERIMENT_STATE_TABLE,
        DEFAULT_TRACK_TABLE,
        DEFAULT_EVAL_TABLE,
        DEFAULT_HISTORY_TABLE,
        DEFAULT_ITEM_SCORES_TABLE,
        DEFAULT_POPULAR_TABLE,
        DEFAULT_LATEST_TABLE,
        DEFAULT_NEIGHBORS_TABLE,
        DEFAULT_APPLIED_EVENTS_TABLE,
    }
)


def _sql_stamp(value: Any) -> str:
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


def _db_manifest_newer(conn, table: str, started_at: str) -> bool:
    if not inspect(conn).has_table(table):
        return False
    runs = Table(table, MetaData(), autoload_with=conn)
    if "generated_at" not in runs.c:
        return False
    columns = [runs.c.generated_at]
    if "last_incremental_at" in runs.c:
        columns.append(runs.c.last_incremental_at)
    row = conn.execute(select(*columns).order_by(runs.c.generated_at.desc()).limit(1)).mappings().first()
    if not row:
        return False
    stamps = {key: _sql_stamp(value) for key, value in row.items() if value is not None}
    return manifest_newer(stamps, started_at)


def _add_missing_manifest_columns(engine: Any, table: str, manifest: dict) -> None:
    # The table takes its columns from the first manifest; an incremental one adds keys a job manifest lacks.
    add_missing_columns(
        engine, table, {key: _manifest_column_type(key, value) for key, value in manifest.items()}
    )


def add_missing_columns(engine: Any, table: str, columns: Mapping[str, TypeEngine[Any]]) -> None:
    """Add the nullable ``columns`` an existing table lacks; a missing table is left to its creator."""
    # Each ALTER runs in its own transaction, before the insert: DDL commits implicitly on MySQL.
    inspector = inspect(engine)
    if not inspector.has_table(table):
        return
    existing = {column["name"] for column in inspector.get_columns(table)}
    for key, kind in columns.items():
        if key in existing:
            continue
        column = sql_identifier(key, option="column name")
        column_type = kind.compile(dialect=engine.dialect)
        logger.info("Adding column %r to table %r", column, table)
        try:
            with engine.begin() as conn:
                conn.execute(
                    text(
                        f"ALTER TABLE {quote_identifier(engine, table)} "
                        f"ADD COLUMN {quote_identifier(engine, column)} {column_type}"
                    )
                )
        except MISSING_TABLE_ERRORS:
            # A concurrent writer may have added the same column first.
            if column not in {column_info["name"] for column_info in inspect(engine).get_columns(table)}:
                raise


# Typed by name, so a manifest holding None for one still creates a numeric column.
_MANIFEST_COLUMN_TYPES: dict[str, type[BigInteger | Float | Boolean]] = {
    "n_events": BigInteger,
    "n_target_users": BigInteger,
    "n_users_with_recommendations": BigInteger,
    "n_items": BigInteger,
    "n_item_scores": BigInteger,
    "top_k": BigInteger,
    "rrf_k": Float,
    "artifact_written": Boolean,
    "artifact_schema_version": BigInteger,
    "partial_outputs": Boolean,
    "automl_enabled": Boolean,
}


def _manifest_column_type(key: str, value: Any) -> Any:
    known = _MANIFEST_COLUMN_TYPES.get(key)
    if known is not None:
        return known()
    if isinstance(value, bool):
        return Boolean()
    if isinstance(value, int):
        return BigInteger()
    if isinstance(value, float):
        return Float()
    return Text()


def _clear_table_for_replace(conn: Connection, table: str) -> None:
    """Empty ``table`` before a full rewrite: TRUNCATE then DELETE, or DELETE only on MySQL/MariaDB.

    Some backends lack TRUNCATE (SQLite) or refuse it (Postgres foreign keys), so DELETE is tried next;
    rolling back only the TRUNCATE savepoint and then appending would duplicate rows.
    MySQL/MariaDB TRUNCATE commits implicitly, so a failed rewrite could not roll back.
    A missing table is left to ``to_sql`` to create; a DELETE error raises.
    """
    if not inspect(conn).has_table(table):
        return
    quoted = quote_identifier(conn, table)
    if not is_mysql_family(conn):
        savepoint = conn.begin_nested()
        try:
            conn.execute(text(f"TRUNCATE TABLE {quoted}"))
            savepoint.commit()
            return
        except SQLAlchemyError:
            savepoint.rollback()
    conn.execute(text(f"DELETE FROM {quoted}"))


def _ranked_table(name: str, score_type: type[BigInteger | Double]) -> Table:
    return store_table(
        name,
        Column(RANK_COLUMN, BigInteger, primary_key=True, autoincrement=False),
        Column(ITEM_COLUMN, Text),
        Column(SCORE_COLUMN, score_type),
        Column(SOURCE_COLUMN, Text),
    )


def _neighbors_table(name: str) -> Table:
    return store_table(
        name,
        Column(ITEM_COLUMN, TEXT_KEY_TYPE, primary_key=True),
        Column(RANK_COLUMN, BigInteger, primary_key=True),
        Column(NEIGHBOR_ITEM_COLUMN, Text),
        Column(SCORE_COLUMN, Double),
    )


def _drop_long_item_ids(neighbors: pd.DataFrame) -> pd.DataFrame:
    too_long = neighbors[ITEM_COLUMN].str.len() > MYSQL_KEY_CHARS
    if too_long.any():
        logger.warning(
            "Storing no neighbors for %d item(s): item id longer than %d characters, the limit on MySQL",
            neighbors.loc[too_long, ITEM_COLUMN].nunique(),
            MYSQL_KEY_CHARS,
        )
    return neighbors.loc[~too_long]


def _missing_columns(bind: Engine | Connection, table: str, columns: Iterable[str]) -> list[str]:
    inspector = inspect(bind)
    if not inspector.has_table(table):
        return []
    # Only Postgres tells quoted column names apart by case.
    fold = str if bind.dialect.name == "postgresql" else str.lower
    existing = {fold(column["name"]) for column in inspector.get_columns(table)}
    return [column for column in columns if fold(column) not in existing]


def _missing_optional_recommendation_columns(engine: Engine, table: str, frame: pd.DataFrame) -> list[str]:
    wanted = [column for column in (REASONS_COLUMN, VARIANT_COLUMN) if column in frame.columns]
    return _missing_columns(engine, table, wanted) if wanted else []


def _require_optional_recommendation_columns(engine: Engine, table: str, frame: pd.DataFrame) -> None:
    missing = _missing_optional_recommendation_columns(engine, table, frame)
    if not missing:
        return
    alters = "; ".join(f"ALTER TABLE … ADD COLUMN {column} TEXT" for column in missing)
    raise RecommendationSchemaError(
        f"Recommendations table {table!r} is missing column(s) {missing}; {alters}"
    )


class DatabaseInputSource:
    def __init__(self, options: dict[str, Any]):
        self._options = options
        self._engine = create_db_engine(require_option(options, "database_url", "db"), options=options)

    def _configured_query(self, key: str) -> str | None:
        query = self._options.get(key)
        if query is None:
            return None
        return readonly_select(query, option=f"input.options.{key}")

    def _read(self, query: str | None, table: str) -> pd.DataFrame:
        sql = query or f"SELECT * FROM {quote_identifier(self._engine, table)}"
        logger.info("Reading from database: %s", "configured query" if query else f'table "{table}"')
        return pd.read_sql(text(sql), self._engine)

    def read_events(self) -> pd.DataFrame:
        return self._read(
            self._configured_query("events_query"),
            table_option(self._options, "events_table", DEFAULT_EVENTS_TABLE),
        )

    def _read_optional(self, query: str | None, table: str, label: str) -> pd.DataFrame | None:
        if query is None and not inspect(self._engine).has_table(table):
            logger.warning(
                "Optional %s source (table %r) does not exist — continuing without %s features.",
                label,
                table,
                label,
            )
            return None
        try:
            return self._read(query, table)
        except MISSING_TABLE_ERRORS:
            logger.warning("Optional %s source unavailable — continuing without %s features.", label, label)
            return None

    def read_users(self) -> pd.DataFrame | None:
        return self._read_optional(
            self._configured_query("users_query"),
            table_option(self._options, "users_table", DEFAULT_USERS_TABLE),
            "users",
        )

    def read_items(self) -> pd.DataFrame | None:
        return self._read_optional(
            self._configured_query("items_query"),
            table_option(self._options, "items_table", DEFAULT_ITEMS_TABLE),
            "items",
        )

    def _select_user_rows(
        self,
        query: str | None,
        table: str,
        user_id: str,
        *,
        limit: int | None = None,
        order_occurred_at: bool = False,
    ) -> pd.DataFrame:
        source = sql_source(self._engine, query, table, "_cicerone_user_rows")
        sql = f"SELECT * FROM {source} WHERE {quote_identifier(self._engine, 'user_id')} = :user_id"
        params: dict[str, Any] = {"user_id": user_id}
        if order_occurred_at:
            sql += f" ORDER BY {quote_identifier(self._engine, OCCURRED_AT_COLUMN)} DESC NULLS LAST"
        if limit is not None:
            sql += " LIMIT :limit"
            params["limit"] = int(limit)
        logger.info(
            "Reading from database: user-filtered %s",
            "configured query" if query else f'table "{table}"',
        )
        return pd.read_sql(text(sql), self._engine, params=params)

    def get_events_for_user(self, user_id: str, limit: int) -> pd.DataFrame:
        table = table_option(self._options, "events_table", DEFAULT_EVENTS_TABLE)
        query = self._configured_query("events_query")
        sql_limit = max(int(limit) * _SQL_HISTORY_OVERFETCH, int(limit))
        try:
            frame = self._select_user_rows(query, table, user_id, limit=sql_limit, order_occurred_at=True)
        except MISSING_TABLE_ERRORS:
            try:
                frame = self._select_user_rows(query, table, user_id, limit=sql_limit)
            except MISSING_TABLE_ERRORS as exc:
                if is_missing_table_error(exc):
                    return pd.DataFrame()
                raise
        return newest_events(filter_rows_for_user(frame, user_id), limit)

    def get_events_for_users(self, user_ids: Sequence[str], limit: int) -> dict[str, pd.DataFrame]:
        ids = [str(user_id) for user_id in user_ids]
        if not ids:
            return {}
        if limit < 1:
            return {user_id: pd.DataFrame() for user_id in ids}
        query = self._configured_query("events_query")
        if query is not None:
            out: dict[str, pd.DataFrame] = {}
            for user_id in ids:
                try:
                    out[user_id] = self.get_events_for_user(user_id, limit)
                except MISSING_TABLE_ERRORS:
                    out[user_id] = pd.DataFrame()
            return out
        table = quote_identifier(
            self._engine, table_option(self._options, "events_table", DEFAULT_EVENTS_TABLE)
        )
        user = quote_identifier(self._engine, "user_id")
        occurred = quote_identifier(self._engine, OCCURRED_AT_COLUMN)
        rn = quote_identifier(self._engine, "_cicerone_rn")
        sql_limit = max(int(limit) * _SQL_HISTORY_OVERFETCH, int(limit))
        windowed = text(
            f"SELECT * FROM ("
            f"SELECT *, ROW_NUMBER() OVER (PARTITION BY {user} "
            f"ORDER BY CASE WHEN {occurred} IS NULL THEN 1 ELSE 0 END, {occurred} DESC) AS {rn} "
            f"FROM {table} WHERE {user} IN :user_ids"
            f") AS ranked WHERE {rn} <= :limit"
        ).bindparams(bindparam("user_ids", expanding=True))
        bounded = text(
            f"SELECT * FROM ("
            f"SELECT *, ROW_NUMBER() OVER (PARTITION BY {user}) AS {rn} "
            f"FROM {table} WHERE {user} IN :user_ids"
            f") AS ranked WHERE {rn} <= :limit"
        ).bindparams(bindparam("user_ids", expanding=True))
        try:
            frame = pd.read_sql(windowed, self._engine, params={"user_ids": ids, "limit": sql_limit})
        except MISSING_TABLE_ERRORS:
            try:
                frame = pd.read_sql(bounded, self._engine, params={"user_ids": ids, "limit": sql_limit})
            except MISSING_TABLE_ERRORS:
                return {user_id: pd.DataFrame() for user_id in ids}
        if "_cicerone_rn" in frame.columns:
            frame = frame.drop(columns=["_cicerone_rn"])
        return newest_events_by_user(frame, ids, limit)

    def get_user(self, user_id: str) -> dict[str, Any] | None:
        query = self._configured_query("users_query")
        table = table_option(self._options, "users_table", DEFAULT_USERS_TABLE)
        if query is None and not inspect(self._engine).has_table(table):
            return None
        try:
            frame = self._select_user_rows(query, table, user_id)
        except MISSING_TABLE_ERRORS:
            return None
        matched = filter_rows_for_user(frame, user_id)
        if matched.empty:
            return None
        return matched.iloc[0].to_dict()


def _artifact_fingerprint(written: datetime | None) -> str | None:
    return None if written is None else f"db:{written.isoformat()}"


class DatabaseOutputSink:
    def __init__(
        self,
        options: dict[str, Any],
        *,
        fence: WriteFence | None = None,
    ):
        self._options = options
        self._engine = create_db_engine(require_option(options, "database_url", "db"), options=options)
        self._fence = fence or WriteFence()
        self._applied_table_seen = False
        self._lower_case_table_names: int | None = None
        self._check_applied_events_table_name()

    @contextmanager
    def recommendations_write(self) -> Iterator[None]:
        with self._fence.lease():
            yield

    def ensure_writer_held(self) -> None:
        self._fence.ensure()

    def write_recommendations(self, df: pd.DataFrame) -> None:
        with self.recommendations_write():
            table, _columns, _user_col = recommendations_sql_names(
                self._options, default_table=DEFAULT_RECOMMENDATIONS_TABLE
            )
            logger.info("Writing %d rows to database table %r", len(df), table)
            _require_optional_recommendation_columns(self._engine, table, df)
            with self._engine.begin() as conn:
                self._fence.ensure()
                self._clear_applied_keys(conn, table)
                self._replace_frame(conn, table, df)

    def _drop_table_missing_columns(self, conn: Connection, table: str, columns: Iterable[str]) -> None:
        missing = _missing_columns(conn, table, columns)
        if missing:
            logger.warning("Recreating table %r: it is missing column(s) %s", table, missing)
            conn.execute(text(f"DROP TABLE {quote_identifier(conn, table)}"))

    def _swap_in_new_table(self, conn: Connection, table: str, df: pd.DataFrame, missing: list[str]) -> None:
        """Replace ``table`` on MySQL, where DROP and CREATE commit at once and readers would see them."""
        logger.warning("Recreating table %r: it is missing column(s) %s", table, missing)
        names = (table, f"{table}__new", f"{table}__old")
        current, new, old = (quote_identifier(conn, name) for name in names)
        conn.execute(text(f"DROP TABLE IF EXISTS {new}, {old}"))
        self._append_frame(conn, names[1], df)
        self._fence.ensure()
        conn.execute(text(f"RENAME TABLE {current} TO {old}, {new} TO {current}"))
        conn.execute(text(f"DROP TABLE {old}"))

    def _replace_frame(self, conn: Connection, table: str, df: pd.DataFrame) -> None:
        _clear_table_for_replace(conn, table)
        self._append_frame(conn, table, df)
        self._fence.ensure()

    def _append_frame(self, conn: Connection, table: str, df: pd.DataFrame) -> None:
        # Checks the fence before the write only; the caller checks again before committing.
        self._fence.ensure()
        df.to_sql(table, conn, if_exists="append", index=False, method="multi", chunksize=1000)

    def replace_recommendations_for_users(
        self, df: pd.DataFrame, *, user_ids: Sequence[str], applied_keys: Sequence[str] = ()
    ) -> int:
        ids = normalize_replace_user_ids(df, user_ids)
        if not ids:
            return 0
        with self.recommendations_write():
            return self._replace_recommendations_for_users_unlocked(df, ids, applied_keys)

    def _applied_events_table(self) -> Table:
        name = table_option(self._options, "applied_events_table", DEFAULT_APPLIED_EVENTS_TABLE)
        # Keys are scoped to the recommendations table (see _applied_scope), so outputs sharing a database
        # don't see each other's.
        return Table(
            name,
            MetaData(),
            # 64 chars: a SQL identifier and a sha256 hex key; the composite key fits a 767-byte index.
            Column("recommendations_table", String(64), primary_key=True),
            Column("event_key", String(64), primary_key=True),
            Column("applied_at", String(64), nullable=False),
            # Hashed so a long table name still gives an index name within MySQL's 64 characters.
            Index(f"ix_applied_at_{hashlib.sha256(name.encode()).hexdigest()[:16]}", "applied_at"),
        )

    def _create_table(self, table: Table) -> None:
        # CREATE TABLE commits implicitly on MySQL, so never inside the rows' transaction.
        try:
            with self._engine.begin() as ddl:
                table.create(ddl, checkfirst=True)
        except MISSING_TABLE_ERRORS:
            # Another output sharing the database may have created it first.
            if not inspect(self._engine).has_table(table.name):
                raise

    def _create_applied_events_table(self) -> None:
        self._create_table(self._applied_events_table())
        self._applied_table_seen = True

    def _check_applied_events_table_name(self) -> None:
        name = self._applied_events_table().name
        others = {
            str(value)
            for key, value in self._options.items()
            if key.endswith("_table") and key != "applied_events_table"
        }
        others |= DEFAULT_DB_TABLES - {DEFAULT_APPLIED_EVENTS_TABLE}
        if name.lower() in {other.lower() for other in others}:
            raise ValueError(f"applied_events_table {name!r} is already used by another output table")

    def _recommendations_table_name(self) -> str:
        table, _columns, _user_col = recommendations_sql_names(
            self._options, default_table=DEFAULT_RECOMMENDATIONS_TABLE
        )
        return table

    def _applied_scope(self, conn: Connection, recommendations_table: str) -> str:
        # Unquoted names ignore case on SQLite and Postgres; MySQL keeps it if lower_case_table_names=0.
        keeps_case = is_mysql_family(conn) and self._mysql_lower_case_table_names(conn) == 0
        name = recommendations_table if keeps_case else recommendations_table.lower()
        # Hashed so a case-insensitive collation cannot merge two case-distinct table names.
        return hashlib.sha256(name.encode()).hexdigest()

    def _mysql_lower_case_table_names(self, conn: Connection) -> int:
        if self._lower_case_table_names is None:
            self._lower_case_table_names = int(
                conn.execute(text("SELECT @@lower_case_table_names")).scalar_one()
            )
        return self._lower_case_table_names

    def applied_event_keys(self, keys: Sequence[str]) -> set[str]:
        wanted = sorted({str(key) for key in keys})
        table = self._applied_events_table()
        if not wanted:
            return set()
        cutoff = applied_cutoff(datetime.now(UTC))
        found: dict[str, str] = {}
        try:
            with self._engine.connect() as conn:
                if not self._applied_events_table_exists(conn):
                    return set()
                scope = self._applied_scope(conn, self._recommendations_table_name())
                for part in chunked(wanted):
                    query = select(table.c.event_key, table.c.applied_at).where(
                        table.c.recommendations_table == scope,
                        table.c.event_key.in_(part),
                        table.c.applied_at >= cutoff,
                    )
                    found.update((str(key), str(applied_at)) for key, applied_at in conn.execute(query))
        except MISSING_TABLE_ERRORS:
            # The table may have been dropped; check again on the next lookup.
            self._applied_table_seen = False
            raise
        if not found:
            return set()
        # A full write by a version without the key table leaves keys behind; its manifest supersedes them.
        # Checked only when keys match, which is rare (a redelivery), so most flushes skip the manifest query.
        full_write_at = self._latest_full_write_at()
        if full_write_at is None:
            return set(found)
        return {key for key, applied_at in found.items() if applied_at >= full_write_at}

    def _latest_full_write_at(self) -> str | None:
        table = table_option(self._options, "manifest_table", DEFAULT_MANIFEST_TABLE)
        generated_at = quote_identifier(self._engine, "generated_at")
        triggered_by = quote_identifier(self._engine, "triggered_by")
        query = text(
            f"SELECT MAX({generated_at}) FROM {quote_identifier(self._engine, table)} "
            f"WHERE {triggered_by} IS NULL OR {triggered_by} <> 'incremental'"
        )
        try:
            with self._engine.connect() as conn:
                value = conn.execute(query).scalar()
        except MISSING_TABLE_ERRORS:
            # No manifest table (or no such columns) yet: no full write to supersede the keys.
            return None
        return None if value is None else _sql_stamp(value)

    def _applied_events_table_exists(self, conn: Connection) -> bool:
        # Only "exists" is cached: another output sharing the database may create the table later.
        if not self._applied_table_seen:
            self._applied_table_seen = inspect(conn).has_table(self._applied_events_table().name)
        return self._applied_table_seen

    def _prune_applied_keys(self, conn: Any, now: datetime) -> None:
        table = self._applied_events_table()
        conn.execute(delete(table).where(table.c.applied_at < applied_cutoff(now)))

    def _record_applied_keys(self, conn: Any, keys: Sequence[str]) -> None:
        wanted = sorted({str(key) for key in keys})
        now = datetime.now(UTC)
        table = self._applied_events_table()
        scope = self._applied_scope(conn, self._recommendations_table_name())
        self._prune_applied_keys(conn, now)
        for part in chunked(wanted):
            conn.execute(
                delete(table).where(table.c.recommendations_table == scope, table.c.event_key.in_(part))
            )
        stamp = now.isoformat()
        # executemany: SQLAlchemy batches these within the dialect's parameter limit.
        conn.execute(
            insert(table),
            [{"recommendations_table": scope, "event_key": key, "applied_at": stamp} for key in wanted],
        )

    def _clear_applied_keys(self, conn: Any, recommendations_table: str) -> None:
        # A full write replaces every row, so earlier incremental keys no longer apply (as on dataset output).
        table = self._applied_events_table()
        if inspect(conn).has_table(table.name):
            scope = self._applied_scope(conn, recommendations_table)
            conn.execute(delete(table).where(table.c.recommendations_table == scope))

    def _replace_recommendations_for_users_unlocked(
        self, df: pd.DataFrame, ids: list[str], applied_keys: Sequence[str] = ()
    ) -> int:
        table, _columns, user_col = recommendations_sql_names(
            self._options, default_table=DEFAULT_RECOMMENDATIONS_TABLE
        )
        logger.info(
            "Replacing recommendations for %d user(s) (%d row(s)) in %r",
            len(ids),
            len(df),
            table,
        )
        _require_optional_recommendation_columns(self._engine, table, df)
        # Quoted like to_sql creates the table, so an uppercase name hits the same table.
        quoted_table = quote_identifier(self._engine, table)
        quoted_user = quote_identifier(self._engine, user_col)
        delete_sql = text(f"DELETE FROM {quoted_table} WHERE {quoted_user} IN :user_ids").bindparams(
            bindparam("user_ids", expanding=True)
        )
        count_sql = text(f"SELECT COUNT(DISTINCT {quoted_user}) FROM {quoted_table}")
        if applied_keys:
            self._create_applied_events_table()
        with self._engine.connect() as conn, savepoint_safe_begin(conn):
            self._fence.ensure()
            savepoint = conn.begin_nested()
            try:
                conn.execute(delete_sql, {"user_ids": ids})
                savepoint.commit()
            except MISSING_TABLE_ERRORS as exc:
                savepoint.rollback()
                logger.warning(
                    "Recommendations delete skipped for table %r (missing table or schema issue): %s",
                    table,
                    exc,
                )
                # Schema drift (e.g. missing user_id): do not append into a broken table.
                if is_missing_column_error(exc):
                    raise RecommendationSchemaError(
                        f"Recommendations schema mismatch for table {table!r}; refusing replace"
                    ) from exc
            if not df.empty:
                self._append_frame(conn, table, df)
            if applied_keys:
                # Same transaction as the rows: a replay after a crash finds the keys only if the rows landed.
                self._fence.ensure()
                self._record_applied_keys(conn, applied_keys)
            elif self._applied_events_table_exists(conn):
                # Batches without durable keys still prune, so expired rows never pile up.
                self._fence.ensure()
                prune = conn.begin_nested()
                try:
                    self._prune_applied_keys(conn, datetime.now(UTC))
                    prune.commit()
                except MISSING_TABLE_ERRORS:
                    # The table was dropped: skip pruning, never the rows write; check again later.
                    prune.rollback()
                    self._applied_table_seen = False
            count_savepoint = conn.begin_nested()
            try:
                value = conn.execute(count_sql).scalar()
                count_savepoint.commit()
            except MISSING_TABLE_ERRORS as exc:
                count_savepoint.rollback()
                logger.warning(
                    "Recommendations count skipped for table %r (missing table or schema issue): %s",
                    table,
                    exc,
                )
                value = 0
            # After the count, which can be slow: nothing but the commit follows.
            self._fence.ensure()
        return int(value or 0)

    def write_manifest(self, manifest: dict, *, skip_if_newer_than: str | None = None) -> bool:
        table = table_option(self._options, "manifest_table", DEFAULT_MANIFEST_TABLE)
        logger.info("Appending run manifest to database table %r", table)
        with self.recommendations_write():
            self._fence.ensure()
            _add_missing_manifest_columns(self._engine, table, manifest)
            with self._engine.begin() as conn:
                if skip_if_newer_than is not None and _db_manifest_newer(conn, table, skip_if_newer_than):
                    return False
                self._fence.ensure()
                pd.DataFrame([manifest]).to_sql(
                    table,
                    conn,
                    if_exists="append",
                    index=False,
                    dtype={key: known() for key, known in _MANIFEST_COLUMN_TYPES.items() if key in manifest},
                )
                self._fence.ensure()
        return True

    def write_model_artifact(self, payload: bytes) -> None:
        """Replace the single-row model_artifacts table with the latest blob."""
        artifacts = self._model_artifacts_table()
        logger.info("Writing model artifact (%d bytes) to database table %r", len(payload), artifacts.name)
        with self.recommendations_write(), self._engine.begin() as conn:
            self._fence.ensure()
            artifacts.create(conn, checkfirst=True)
            self._fence.ensure()
            conn.execute(artifacts.delete())
            self._insert_artifact(conn, artifacts, payload)

    def _insert_artifact(self, conn: Connection, artifacts: Table, payload: bytes) -> None:
        self._fence.ensure()
        # Typed bind, unlike replace_rows_fenced: replace_model_artifact_if matches written_at as stored here.
        conn.execute(insert(artifacts).values(payload=payload, written_at=datetime.now(UTC)))
        self._fence.ensure()

    def _model_artifacts_table(self) -> Table:
        return Table(
            table_option(self._options, "model_artifact_table", DEFAULT_MODEL_ARTIFACT_TABLE),
            MetaData(),
            # Plain LargeBinary is a 64 KB BLOB on MySQL and MariaDB.
            Column("payload", LargeBinary().with_variant(LONGBLOB(), "mysql", "mariadb"), nullable=False),
            # Plain DATETIME keeps whole seconds, too coarse for the compare-and-swap token.
            Column(
                "written_at",
                DateTime(timezone=True).with_variant(DATETIME(fsp=6), "mysql", "mariadb"),
                nullable=False,
            ),
        )

    def replace_model_artifact_if(self, payload: bytes, expected_fingerprint: str) -> bool:
        artifacts = self._model_artifacts_table()
        with self.recommendations_write(), self._engine.begin() as conn:
            self._fence.ensure()
            artifacts.create(conn, checkfirst=True)
            row = conn.execute(select(artifacts.c.written_at).limit(1).with_for_update()).first()
            if row is None or _artifact_fingerprint(row[0]) != expected_fingerprint:
                return False
            written = row[0]
            self._fence.ensure()
            deleted = conn.execute(artifacts.delete().where(artifacts.c.written_at == written))
            if deleted.rowcount < 1:
                return False
            self._insert_artifact(conn, artifacts, payload)
        return True

    def read_model_artifact(self) -> bytes | None:
        table_name = table_option(self._options, "model_artifact_table", DEFAULT_MODEL_ARTIFACT_TABLE)
        if not inspect(self._engine).has_table(table_name):
            return None
        quoted_table, payload = (
            quote_identifier(self._engine, table_name),
            quote_identifier(self._engine, "payload"),
        )
        if self._engine.dialect.name == "sqlite":
            sql = f"SELECT substr({payload}, 1, :cap), length({payload}) FROM {quoted_table} LIMIT 1"
        else:
            sql = (
                f"SELECT substring({payload} from 1 for :cap), octet_length({payload}) "
                f"FROM {quoted_table} LIMIT 1"
            )
        with self._engine.connect() as conn:
            row = conn.execute(text(sql), {"cap": DEFAULT_MAX_ARTIFACT_BYTES + 1}).first()
        if row is None or row[1] is None:
            return None
        reject_oversize(int(row[1]), DEFAULT_MAX_ARTIFACT_BYTES)
        if row[0] is None:
            return None
        return bytes(row[0])

    def model_artifact_fingerprint(self) -> str | None:
        artifacts = self._model_artifacts_table()
        if not inspect(self._engine).has_table(artifacts.name):
            return None
        with self._engine.connect() as conn:
            row = conn.execute(select(artifacts.c.written_at).limit(1)).first()
        return None if row is None else _artifact_fingerprint(row[0])

    def write_items_snapshot(self, df: pd.DataFrame) -> None:
        table = table_option(self._options, "recommendation_items_table", DEFAULT_RECOMMENDATION_ITEMS_TABLE)
        logger.info("Writing %d item snapshot rows to database table %r", len(df), table)
        with self.recommendations_write(), self._engine.connect() as conn, savepoint_safe_begin(conn):
            self._fence.ensure()
            if is_mysql_family(conn) and (missing := _missing_columns(conn, table, df.columns)):
                self._swap_in_new_table(conn, table, df, missing)
            else:
                self._drop_table_missing_columns(conn, table, df.columns)
                self._replace_frame(conn, table, df)

    def write_item_scores(self, df: pd.DataFrame) -> None:
        table = table_option(self._options, "item_scores_table", DEFAULT_ITEM_SCORES_TABLE)
        df = normalize_item_scores(df)
        logger.info("Writing %d item score rows to database table %r", len(df), table)
        with self.recommendations_write(), self._engine.connect() as conn, savepoint_safe_begin(conn):
            self._fence.ensure()
            self._drop_table_missing_columns(conn, table, ITEM_SCORES_COLUMNS)
            self._replace_frame(conn, table, df)

    def write_surfaces(
        self,
        *,
        popular: pd.DataFrame,
        latest: pd.DataFrame,
        neighbors: pd.DataFrame,
    ) -> None:
        if is_mysql_family(self._engine) and not neighbors.empty:
            neighbors = _drop_long_item_ids(neighbors)
        popular_table = table_option(self._options, "popular_table", DEFAULT_POPULAR_TABLE)
        latest_table = table_option(self._options, "latest_table", DEFAULT_LATEST_TABLE)
        neighbors_table = table_option(self._options, "neighbors_table", DEFAULT_NEIGHBORS_TABLE)
        surfaces = (
            (_ranked_table(popular_table, BigInteger), popular),
            (_ranked_table(latest_table, Double), latest),
            (_neighbors_table(neighbors_table), neighbors),
        )
        with self.recommendations_write():
            for table, frame in surfaces:
                if not frame.empty:
                    self._fence.ensure()
                    self._create_table(table)
            with self._engine.begin() as conn:
                for table, frame in surfaces:
                    logger.info("Writing %d surface rows to database table %r", len(frame), table.name)
                    self._fence.ensure()
                    _clear_table_for_replace(conn, table.name)
                    if not frame.empty:
                        self._append_frame(conn, table.name, frame)
                    self._fence.ensure()
