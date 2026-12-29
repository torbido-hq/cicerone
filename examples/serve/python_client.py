#!/usr/bin/env python3
"""Example: ServeClient against a live serve process."""

from __future__ import annotations

import os
import sys

from cicerone.serve_client import ServeClient, ServeClientError


def main() -> int:
    base_url = os.environ.get("CICERONE_SERVE_URL", "http://localhost:8000")
    token = os.environ.get("CICERONE_SERVE_TOKEN")
    user_id = os.environ.get("CICERONE_USER_ID", "alice")

    client = ServeClient(base_url, token=token)
    print("health:", client.health())
    try:
        body = client.recommendations(user_id, limit=5)
    except ServeClientError as exc:
        print(f"recommendations failed: {exc}", file=sys.stderr)
        return 1
    print(
        f"user={body.user_id} fallback={body.fallback} generated_at={body.generated_at} "
        f"experiment={body.experiment_id} variant={body.variant}"
    )
    for row in body.items:
        print(f"  #{row.rank} {row.item_id} score={row.score:.4f} source={row.source}")
    try:
        batch = client.recommendations_batch([user_id], limit=5)
    except ServeClientError as exc:
        print(f"recommendations_batch failed: {exc}", file=sys.stderr)
        return 1
    print(f"batch users={len(batch.users)}")
    try:
        scores = client.item_scores(limit=5)
    except ServeClientError as exc:
        print(f"item_scores failed: {exc}", file=sys.stderr)
        return 1
    print(f"item_scores n={len(scores.items)} next_cursor={scores.next_cursor}")
    for row in scores.items:
        print(f"  {row.item_id} popular={row.popular_score:.4f} latest={row.latest_score:.4f} n_users={row.n_users}")
    # Returned GET items, not a browser render. Same contract as serve.log_impressions.
    if os.environ.get("CICERONE_POST_TRACK") == "1" and body.items:
        from datetime import UTC, datetime

        payload = [
            {
                "kind": "impression",
                "user_id": user_id,
                "item_id": row.item_id,
                "rank": row.rank,
                "occurred_at": datetime.now(UTC).isoformat(),
                "variant": body.variant,
                "generated_at": body.generated_at,
            }
            for row in body.items
        ]
        try:
            tracked = client.track(payload, surface="recommendations")
        except ServeClientError as exc:
            print(f"track failed: {exc}", file=sys.stderr)
            return 1
        print(f"track accepted={tracked.accepted}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
