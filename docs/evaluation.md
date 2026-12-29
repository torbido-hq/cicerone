<img src="../src/cicerone/static/cicerone-logo.svg" alt="Cicerone" width="200">

# Evaluation

Cicerone cannot see the host UI. CTR and conversion of served recommendations
come from **impressions and clicks you send**, plus the purchase (or other
valued) events you already store as `[input]`.

These are two different HTTP contracts:

| Route | Contract | `202` means |
| --- | --- | --- |
| `POST /events` | Training / incremental interactions (`event_type`) | Queued in the webhook source. Output has **not** been updated. See [incremental-events.md](incremental-events.md) |
| `POST /track` | Quality (`kind` is `impression` or `click` only) | New rows were written to the track store (duplicates skipped) |

Track rows never enter `[event_weights]` or LightFM. A recommendation
**fetch** (`GET /recommendations`) is not an impression unless you
enable `[serve].log_impressions` or you `POST /track` yourself.

## Impressions and clicks

```toml
[track]
enabled = true
# attribution_window_hours = 24
# conversion_event_types = ["purchase"]
# min_impressions = 100
```

`POST /track` on the serve process (same Bearer as `GET /recommendations`):

```json
{
  "kind": "impression",
  "user_id": "alice",
  "item_id": "ipa-001",
  "rank": 1,
  "occurred_at": "2026-08-28T12:00:00Z"
}
```

`kind` is `impression` or `click` only. Send one row per item the host
**rendered** (or a list / `{"events":[...]}`) — not one row per GET.
Impressions require `rank >= 1`. Clicks may omit `rank`. Optional
`variant`, `experiment_id`, `generated_at`, `surface`, `event_id`
(idempotency).

`surface` names the list the item was on: `recommendations` (the default when
omitted), `popular`, `latest`, `similar` or `session`. Any other value,
blank included, is a 400. `GET /popular`, `/latest`, `/similar/{item_id}` and
`POST /session/recommendations` return their `surface` next to
`generated_at`; send both back with the impression and the click. A click
matches only impressions from the same surface.

On a MySQL output, an `event_id` over 255 characters or another text value
over 65,535 UTF-8 bytes returns 400.
Bodies larger than the configured limit return 413; the default is 1 MiB.
The endpoint shares the events request-body limit; override it, even in a
track-only deployment, with:

```toml
[events.options]
max_body_bytes = 2097152 # 2 MiB
```

Storage is next to `[output]`: local `track.jsonl`, or a
`recommendation_track` db table. Enabling `[track]` with object-store output
is rejected at config load because JSONL append is not atomic. `events.ha =
true` requires db output, unless `track.redis_url` holds the impression/click
log. History and eval stay on `[output]`.

SQL-join shops that never call GET still POST `/track` when the widget
renders.

From a Rails render path:

```ruby
require "net/http"
require "json"

uri = URI("#{ENV.fetch("CICERONE_SERVE_URL")}/track")
http = Net::HTTP.new(uri.host, uri.port)
http.use_ssl = uri.scheme == "https"
body = recs.map.with_index(1) do |item, rank|
  {
    kind: "impression",
    user_id: current_user.id,
    item_id: item.item_id,
    rank: rank,
    occurred_at: Time.now.utc.iso8601,
    variant: item.variant,
    generated_at: item.generated_at,
  }
end
request = Net::HTTP::Post.new(uri)
request["Authorization"] = "Bearer #{ENV.fetch("CICERONE_SERVE_TOKEN")}"
request["Content-Type"] = "application/json"
request.body = { events: body }.to_json
http.request(request)
```

Clicks use the same contract with `kind: "click"`. Invalid body → **400**.
Missing bearer → **401**. Writer lock busy or lost → **503**. Track store
unavailable or failing (any storage or database error) → **503**. Serve
`/metrics` counts outcomes in `cicerone_track_ingest_total{kind,status}`
(`impression` / `click` / `other`, `accepted` / `error`).

## Metrics

- **CTR** — `matched unique clicked impressions / impression rows`,
  capped at 1. Two clicks on the same impression count as one. The join
  is the latest earlier impression for the same `(user_id, item_id)`
  whose `occurred_at` is within `[track].attribution_window_hours`
  (**default 24 hours**, not an example). **`rank` is not the join key**
  — it only slices the Quality report.
- **Conversion** — `[input]` events whose type is
  `track.conversion_event_types` (default `purchase`, or
  `[experiment].primary_metric` when that is an event type), attributed to a
  prior impression (view-through) or click (click-through) with the same
  window and `(user_id, item_id)` match.
- **CVR** — distinct converted impressions / impressions: repeat
  conversions (or converting clicks) on one impression count once.
  Experiment `primary_metric = "conversion"` scores this **rate** per user,
  not a conversion count.
- Impressions, clicks and conversions with a future `occurred_at` are left
  out until that time has passed.

`min_impressions` (default **100**) gates experiment **Promote** /
Thompson volume when `primary_metric` is `ctr` or `conversion`. The
experiment's sequential test also stays undecided until each arm has at
least `min_impressions` **users** (any `primary_metric`). It does not
change the CTR formula and does not hide the Quality page.

The job writes a compact `track_eval` report (overall, by rank, by `source`,
by variant, by surface). The dashboard **Quality** page reads it.

**The headline covers `recommendations` only.** Overall CTR/CVR and the rank,
source and variant slices leave out the other surfaces, so they stay
comparable with 0.8. `by_surface` has impressions, clicks, CTR and CVR for
each surface, and Quality shows it when there is more than one. Surfaces are
attributed separately: one purchase can count once on each surface that showed
the item. Experiments, Thompson allocation and production replay also read
`recommendations` rows only. Jobs and dashboards older than 0.9 count every
row, and older serve replicas store any `surface` as a recommendation, so
upgrade all of them before sending or logging other surfaces.

## Auto-impressions

`[serve].log_impressions = true` requires `[track].enabled = true`
(config load fails otherwise). Default **off**.

On each `GET /recommendations/{user_id}` it writes one `kind=impression`
row per **item in the HTTP response** (after filters / `limit`). That is
a returned recommendation, not a browser render and not proof a shopper
saw the item. The batch route does the same for each user. `GET /popular`,
`/latest` and `/similar/{item_id}` log only when the request has `user_id`,
and `POST /session/recommendations` only when its body does (a user or session
id); without one nothing is logged. Each row gets a new `uuid4` `event_id`. Writes run on one
serve append thread, drained at shutdown: the **200 can return before the
track row exists**, and store errors are swallowed so GET still succeeds. When
1000 appends are already pending, a request's rows are dropped instead of
waiting; watch `cicerone_serve_appends_dropped_total{kind="impression"}` and
treat CTR as incomplete while it rises. Clicks are always host-reported via
`POST /track`.

Storage is the same track store (`track.jsonl` or
`recommendation_track`).

## Experiments

```toml
[experiment]
primary_metric = "ctr"       # or "conversion" (event_type / "weighted" need user or recommended)
attribution = "click"        # click | impression | user | recommended
```

`user` keeps 0.7.0 intention-to-treat on all events. `click` / `impression`
use the tracking store (`primary_metric` `ctr` / `conversion` require
`track.enabled` and attribution `click` or `impression`). `recommended` counts
only events whose `item_id` was on that user's list (no `/track` required).
Promote stays fail-closed; CTR and conversion also require
`track.min_impressions`. `allocation = "thompson"` uses the same CVR rate at
retrain time (see [experiments.md](experiments.md#thompson-at-retrain)).

## Production replay

```toml
[job.eval]
enabled = true
# event_types = ["purchase"]
# ks = [5, 10]
```

At the start of the next job, **served impression lists** (when `[track]`
has rows stamped to that job's `generated_at`) are scored against later
events. Undated impressions are ignored for that replay, and equivalent
UTC stamps (`Z` vs `+00:00`) match. If there are no matching impressions,
the previous recommendation table is used instead. Repeat `(user, item)`
pairs from before the list was written are dropped from truth so popular
cannot score on already-seen items. Metrics are `HitRate` / `MAP` /
`NDCG` / `Recall` / `MRR` / `Precision` @K, plus catalog coverage against
the item table and novelty when prior interactions exist, intra-list
diversity from configured `[[item_features]]` in `features.toml`
(availability columns such as `published` / `in_stock` are not features;
users with an out-of-catalog item in the cutoff are omitted), serendipity
when prior interactions exist, and hit rate by `source`. Intra-list
diversity is a list-only metric: it is still computed when the later-event
window is empty. This is not CTR. Recommendation snapshots
(`recommendation_history`) let the window span more than one job when
impressions are absent.
