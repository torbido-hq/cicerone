"""Dates for fixtures that a wall-clock lookback window filters."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

RECENT_DAY = (datetime.now(UTC) - timedelta(days=7)).strftime("%Y-%m-%d")
