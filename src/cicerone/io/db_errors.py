"""Shared SQLAlchemy error classification for recommendation I/O."""

from __future__ import annotations

from pandas.errors import DatabaseError
from sqlalchemy.exc import OperationalError, ProgrammingError, SQLAlchemyError

SQL_READ_ERRORS: tuple[type[BaseException], ...] = (SQLAlchemyError, DatabaseError)
MISSING_TABLE_ERRORS: tuple[type[BaseException], ...] = (ProgrammingError, OperationalError)


def db_error_message(exc: BaseException) -> str:
    return str(getattr(exc, "orig", exc)).lower()


def is_missing_column_error(exc: BaseException) -> bool:
    message = db_error_message(exc)
    return (
        "no such column" in message
        or "no column named" in message
        or ("column" in message and "does not exist" in message)
    )


def is_missing_column_any_backend(exc: BaseException) -> bool:
    """Also matches MySQL's wording; callers of ``is_missing_column_error`` keep raising on MySQL."""
    return is_missing_column_error(exc) or "unknown column" in db_error_message(exc)


def is_missing_table_error(exc: BaseException) -> bool:
    if is_missing_column_error(exc):
        return False
    message = db_error_message(exc)
    return (
        "no such table" in message
        or "no table named" in message
        or ('relation "' in message and "does not exist" in message)
        or ("table" in message and "does not exist" in message)
        or ("table" in message and "doesn't exist" in message)
    )
