"""External user/item id helpers shared by dataset frames and recommend paths."""

from __future__ import annotations

from collections.abc import Hashable

import pandas as pd
from rectools import Columns

from cicerone.dataset import BuiltDataset


def require_items_id_column(items: pd.DataFrame) -> str:
    """The item id column, or a clear error: the items table is the user's own."""
    if Columns.Item not in items.columns:
        raise ValueError(f"items is missing the {Columns.Item!r} column, got columns {list(items.columns)}")
    return Columns.Item


def interacting_external_user_ids(built: BuiltDataset) -> set[Hashable]:
    """External user IDs with ≥1 interaction (same namespace as ``target_users``)."""
    interactions = built.interactions
    if interactions is None or interactions.empty:
        return set()
    return set(interactions[Columns.User].astype(str).unique())


def user_item_history(interactions: pd.DataFrame | None) -> dict[str, list[str]]:
    """Each user's item ids (as strings) in ``Columns.Datetime`` order when present."""
    if interactions is None or interactions.empty:
        return {}
    ordered = interactions
    if Columns.Datetime in ordered.columns:
        ordered = ordered.sort_values(Columns.Datetime, kind="mergesort")
    history: dict[str, list[str]] = {}
    for user_id, item_id in zip(
        ordered[Columns.User].astype(str).tolist(),
        ordered[Columns.Item].astype(str).tolist(),
        strict=True,
    ):
        history.setdefault(user_id, []).append(item_id)
    return history
