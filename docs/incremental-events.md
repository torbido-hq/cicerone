<img src="../src/cicerone/static/cicerone-logo.svg" alt="Cicerone" width="200">

# Incremental events

Cicerone can fold new interaction events into recommendations **between**
full batch retrains. Enable `[events]` on the **serve** process
(`cicerone serve` or the serve container): sources normalize to the same
event contract, micro-batch, then write-through to the same `[output]`
store serve already reads.

This is not live ranking on `GET /recommendations`. Applied events are
recorded for serve-time hide (`[serve].exclude_consumed`) in a process-local
overlay (capped at `[serve].consumed_lookback` items per user). Hide across
replicas or after restart uses `[input]` history — point that store at the
live events. When `[input]` is a writable dataset or table-backed db (not
query-backed), successful applies also attempt to persist those events to the
catalog on a best-effort basis; catalog-write failures are logged and do not
fail the apply. LightFM / item-KNN /
content-fallback rows wait for the next `job.run()` **unless**
`[events.online]` is enabled: the serve events worker then continues LightFM
(`fit_partial`) on IDs already in the last model artifact and rewrites
personalized / item-KNN / content-fallback rows for affected users.
Sequential never runs `fit_partial`. The default runtime image is
torch-free. New user/item IDs still wait for a full retrain.

The incremental path injects recency boosts and may backfill popular / latest
slots for affected users. For any positive-weight event type, the boost puts
the user's most recent just-applied items at the top of their list, in up to
30% of `top_k` slots (at least one), so an item they just consumed (e.g.
`watched`) comes back at the top; it is not configurable. An item
already in the user's preserved rows (below) moves up the same way and keeps
its `source`, `reasons` and `score`; later flushes keep it ahead of the other
preserved rows until the next batch run. The newest items win: when more items
were just applied than there are slots, an older one gets no boost slot and may
not appear on the list unless a popular / latest backfill brings it in. Those
injects use the items-snapshot eligibility
allowlist (availability always; user-scoped rules from the serve-start
users snapshot — an empty users table still applies missing-user handling,
and serve takes that snapshot only when an applied recipe is user-scoped).
A list that filters to empty is deleted, and the publish sidecar
emits an empty-list message for each cleared user. With `features.toml`
present, an unknown or zero-weight flush keeps the prior list (including `incremental` rows)
instead of deleting it. Incremental publish
requires keyword `user_ids=`. Batch popular / latest
rows stay; a flush does not rebuild `__cold_start__`. An event whose `user_id`
is `__cold_start__` is acked and counted but gets no list of its own and never
reaches `[events.online]`; its item can still backfill other users in the same
flush. When `[experiment]` is
on, that popular/latest refresh runs only on the **assigned** (or promoted)
variant; other variants keep their last batch lists. AutoML challenger arms
use each configured variant's eligibility, including custom names. Online LightFM
rewrite is skipped while `[experiment]` is on so arms stay isolated.
[how-it-works.md](how-it-works.md) explains the split. Experiments:
[experiments.md](experiments.md).

Preserved personalized / `item_based` / `sequential` / `content_fallback`
/ `blended` rows keep their batch `reasons` unless `[events.online]` replaced
them. New popular, latest, and
`incremental` rows get a minimal `{sources:[{label}]}` payload — no
history-overlap `similar_items` on this path. A flush does not trim preserved
rows to reserve boost slots it won't use, and popular / latest backfill only
reaches a list with free slots. `incremental` rows from earlier flushes are not
preserved, so a later flush can still shorten a list.

Batch I/O and serve packages: [architecture.md](architecture.md).

## What it does not do

- Request-path LightFM / SASRec inference (`GET` stays a lookup)
- Growing LightFM embeddings for brand-new user/item IDs (those wait for `job.run()`)
- Sequential `fit_partial` (SASRec/BERT4Rec/HSTU stay batch)
- Impression/click tracking (`POST /track` — see [evaluation.md](evaluation.md))

## Event contract

Same columns as batch input:

| Column | Required | Notes |
| --- | --- | --- |
| `user_id` | yes | string |
| `item_id` | yes | string |
| `event_type` | yes | types missing from `features.toml` `[event_weights]` are accepted but carry no weight; if serve has no `features.toml`, every type counts as a signal and the size of `quantity` affects only the popular ranking, except online refresh, which uses the artifact's config |
| `quantity` | no | integer `>= 1`, default `1`. Webhook: a fractional, non-numeric or `< 1` value is a `400`. Other sources reject those too, but truncate a fractional number first (`1.5` applies as `1`, `0.5` is rejected) |
| `occurred_at` | yes | timezone-aware: ISO-8601 with `Z` or offset, or Unix epoch seconds (UTC) |

Optional transport fields:

- `event_id` — idempotency / ack key (generated if omitted); must be unique
  across every producer feeding one output
- `idempotency_key` — alias accepted by the webhook JSON body

## Enable the webhook

On the serve config (`config/cicerone.serve.toml` or your local copy):

```toml
[events]
enabled = true
ha = false
kind = "webhook"

[events.options]
# auth_token = "${EVENTS_AUTH_TOKEN}"  # optional; defaults to serve.auth_token
# max_pending = 10000                  # HTTP 429 when full; minimum 100

[events.incremental]
batch_size = 100
batch_window_seconds = 60
poll_interval_seconds = 1
```

### Online collaborative refresh

Optional `[events.online]` continues LightFM on the last model artifact and
rewrites personalized / item-KNN / content-fallback rows for **affected
users only**. While `[experiment]` is on, that rewrite is skipped so arms
stay isolated (popular/latest still refresh only the assigned variant).
`GET /recommendations` is still a lookup.

```toml
[output]
artifact_hmac_key = "${OUTPUT_ARTIFACT_HMAC_KEY}"  # 16+ bytes

[events.online]
enabled = true
fit_partial_epochs = 1          # 0 = frozen weights + history refresh only
fit_min_events = 100            # skip SGD until this many known-ID events
max_extra_interactions = 50000  # online-only rows on top of the last job artifact
```

Config load fails if `[output].artifact_hmac_key` is missing, if
`[output]` is S3 (needs `db` or a local dataset path), or if
`[model.collaborative].cls` is not `LightFMWrapperModel`. Startup fails if
the `[output]` store has no artifact — the batch job must set
`[job].save_model_artifact = true`. An event is trained only when both
its `user_id` and `item_id` already exist in that artifact (including a new
interaction between two known IDs). Unknown IDs still get popular / latest /
`incremental` boosts and wait for the next `job.run()`. After
`fit_partial`, item factors move globally but only the flush's users are
rewritten. Sequential never runs `fit_partial`. If the sequential extra is
missing, existing sequential rows are left as-is; if it is installed,
affected users are re-scored from the batch-fitted sequential model.

`POST /events` uses Bearer auth (`events.options.auth_token` or
`serve.auth_token`). Body: one event object, a JSON array, or
`{"events":[...]}`.

**`202 Accepted` means Cicerone accepted the event for incremental
processing. It does not mean the recommendation output has already been
updated.** `accepted` is the count of novel events pushed into the
webhook queue (`event_ids` lists those ids). Duplicates already pending
or in-flight are skipped.

| Status | Meaning |
| --- | --- |
| **202** | Queued in the webhook source. Not flushed, not written, not visible on GET |
| **400** | Invalid JSON or event contract |
| **401** | Missing or invalid bearer token |
| **413** | Body larger than `events.options.max_body_bytes` (default 1 MiB) |
| **429** | Backlog full (`max_pending`, default 10000, minimum 100) |
| **404** | Route absent (`[events]` off or `kind` is not `webhook`) |

```sh
curl -sS -X POST \
  -H "Authorization: Bearer $SERVE_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"user_id":"alice","item_id":"ipa-001","event_type":"purchase","quantity":1,"occurred_at":"2026-08-19T12:00:00Z"}' \
  http://localhost:8000/events
```

Visibility is a later pipeline:

```
POST /events → 202 / in-memory queue
    → worker poll (poll_interval_seconds, default 1)
    → flush when batch_size (default 100) is reached
      or batch_window_seconds (default 60) elapses
    → incremental update writes [output]
    → dataset: reader.refresh() on successful flush;
      periodic [serve].refresh_interval_seconds (default 60) is backup
    → db: the next GET /recommendations queries the table
    → GET sees the new rows (if the flush produced a ranking signal)
```

`GET /recommendations` never runs this worker. A flush with no ranking
signal increments apply counts but may leave the list unchanged.

OpenAPI documents the route when webhook events are enabled (`/docs`,
`/redoc`, checked-in `docs/openapi/serve.openapi.json`).

### Webhook pending events are not durable

`kind = "webhook"` keeps `_pending` and `_in_flight` **in process
memory**. A `202` is not a durable write. A hard restart drops accepted
events that have not flushed. Graceful stop tries to drain the buffer;
if the apply lock is busy or the fence is lost before the write, those
events are nacked back into memory and still die with the process. Once
their recommendations are written they are acked.

That is different from:

| State | Where |
| --- | --- |
| Pending / in-flight webhook events | This process only |
| `db` / `s3` / Redis Streams / Kafka / RabbitMQ sources | Durable backend + cursor / consumer group (see [Delivery semantics](#delivery-semantics)) |
| Flushed recommendation rows | `[output]` (parquet or db table) |

Do not treat webhook `202` like `POST /track` `202` (track persists
before it returns).

Full retrain remains `[job]` cron + `[job.trigger]`. Incremental updates
are a separate cheap path between those runs.

## Other sources

`kind` is one of the **shipped** backends: `webhook`, `db`, `s3`,
`redis_streams`, `kafka`, `rabbitmq`, or a
[custom one](#custom-event-sources). Annotated examples: `config/cicerone.toml`.

### `db`

Watermark poll over `events_table` / `events_query`. No `POST /events`.
Required: `events.options.database_url`. Optional durable `watermark_path`,
`initial_watermark` and `initial_watermark_event_id`. The watermark
advances only after a successful flush `ack`. When an `event_id` column exists, poll orders by
`(occurred_at, event_id)` so same-timestamp pages cannot skip rows, and
every row must have a non-blank `event_id` or `idempotency_key` (`0`
counts as blank, and ids are trimmed). A row
with neither is rejected like an invalid row below and never holds the
watermark. `event_id` and `idempotency_key` must be text or integer columns.
On Postgres, a JSON, JSONB, array, row or range column among those the source
reads (`event_id`, `idempotency_key`, `id`, `user_id`, `item_id`, `event_type`,
`quantity`, `occurred_at`) is a `ConfigError` when the source starts.
Without `event_id`, table sources use `id`, SQLite `rowid`, or Postgres
`ctid` so identical payloads at the same timestamp stay distinct.
Without `event_id`, poll pages by `occurred_at` only: if more than about
100 rows (plus events still in flight) share one `occurred_at`, the source
stops advancing at that timestamp. Add an `event_id` column to such tables.
`events_query`, when set, must be a single read-only `SELECT` from
**trusted deploy-time config** (same rule as `input.options.events_query`).
It has no table identity: project `event_id` or `id`; otherwise same-payload twins
share a cursor. An invalid row (e.g. no `user_id`, `quantity` below 1) is
delivered in cursor order as a rejected event: the worker does not apply it,
logs it once by its identity columns only, and acks it with its batch, so the
watermark moves past it like any other row. Fixing it in place later does not
replay it. A row whose own `occurred_at` can't be parsed can't be placed on the
cursor; it is logged each time it is fetched, and a fetch page made only of
such rows stalls the source until they are fixed or given an offset.

### `s3`

S3-compatible (R2-first): same `endpoint_url` + credentials shape as
dataset I/O. `mode` defaults to `"sqs"` when `queue_url` is set, else
`"list"` (list/marker under `prefix`; durable `marker_path`, optional
`initial_marker`). Objects are JSON event objects or arrays; missing
`event_id` uses `bucket/key|etag|index`. List mode is a **single consumer**
per bucket/prefix.

AWS-only `mode = "sqs"` (`queue_url`, optional `region_name`) is rejected
when `endpoint_url` is set. `nack` requeues locally and extends SQS
visibility so a lock-busy
replica can retry without waiting out the visibility timeout. An unreadable
object in a notification is logged and skipped: events from the notification's
other objects are delivered, and the message is deleted once they are acked,
or at once if the notification yields no events.

### `redis_streams`

Consumer group (`XREADGROUP` / `XACK` / `XAUTOCLAIM` for idle PEL
recovery). Required: `redis_url`, `stream`, `consumer_group`. Optional
`consumer_name` (default hostname), `group_start_id` (`0-0`), `block_ms`
(how long one read waits for new entries; unset does not wait, `0` waits
until an entry arrives and so holds buffered events on a quiet stream),
`claim_idle_ms`. Flat hash fields match the event contract; missing
`event_id` uses the stream entry id. Requires
`pip install 'cicerone-recommender[redis]'` or
`pip install -r requirements-redis.txt` (same extra as the Redis lock).
The worker retries a failed ack until it succeeds. An ack the source does
not confirm is not retried: Kafka commits it with a later offset, and
RabbitMQ requeues it when the channel closes. After a restart, unacked
Redis Streams entries come back through `XAUTOCLAIM` once idle
`claim_idle_ms`. The worker acks a redelivery through its applied-event
dedupe or replay key instead of applying it again.

Prefer Redis Streams when you already run Redis for the lock; Kafka and
RabbitMQ are extras for shops that already have those brokers.

### `kafka`

Consumer group, JSON objects matching the event contract. Required:
`bootstrap_servers`, `topic`, `group_id`. Optional `consumer_name`
(default hostname), `security_protocol`, `sasl_mechanism`,
`sasl_username`, `sasl_password`, `timeout_seconds` (default 10, min 10 ms,
max signed 32-bit milliseconds; sets librdkafka `socket.timeout.ms` /
`request.timeout.ms` and `list_topics`). Optional `max_poll_interval_ms`
and `session_timeout_ms` map to librdkafka `max.poll.interval.ms` /
`session.timeout.ms` (omit both to keep client defaults). An omitted value
is checked against the librdkafka default (`max.poll.interval.ms` 300000,
`session.timeout.ms` 45000): `max_poll_interval_ms` must be >= the effective
session. `session_timeout_ms` must be >= 2 and <= 3600000 (librdkafka
`session.timeout.ms`); `max_poll_interval_ms` must be <= 86400000.
Setting `session_timeout_ms` also sets `heartbeat.interval.ms` to one third
of the session so a short session is not paired with the 3s client default.
Missing `event_id`
uses `{partition}-{offset}`. Manual commits of the contiguous watermark per
partition (an out-of-order ack cannot skip an earlier offset). `nack`
returns the batch to a local deque without committing. Fetch uses
`consume()` (non-blocking). Librdkafka session heartbeats cover apply;
raise `max_poll_interval_ms` if a flush can exceed the librdkafka default
(~5 minutes). Requires `pip install 'cicerone-recommender[kafka]'`
or `pip install -r requirements-kafka.txt`.

### `rabbitmq`

JSON objects from one durable queue (`basic_get` / `basic_ack`). Required:
`amqp_url`, `queue`. Optional `prefetch` (default 100), `timeout_seconds`
(default 10, same millisecond ceiling as Kafka; socket / blocked / stack
timeouts and I/O-thread `reply.get`).
Missing `event_id` / `idempotency_key` gets a generated UUID; the adapter maps that
id to the delivery tag for ack. `nack` calls `basic_nack(requeue=True)` so
prefetch is released and the broker redelivers on this connection or after
reconnect. A generated `event_id` is new on each delivery; fingerprint
dedupe covers that. AMQP calls run on one I/O
thread; `heartbeat`
pumps `process_data_events` there so apply does not share the connection
with the worker thread. Poison messages are acked and dropped. Requires
`pip install 'cicerone-recommender[rabbitmq]'` or
`pip install -r requirements-rabbitmq.txt`.

## Publish sidecar

Optional `[publish]` emits one JSON message per `user_id` after the store
write (batch `write_recommendations` and incremental
`replace_recommendations_for_users`). Serve still reads `[output]`.
Independent of `[events]` — the batch job can publish with events off.

```toml
[publish]
enabled = true
kind = "kafka"   # kafka | rabbitmq

[publish.options]
bootstrap_servers = "${KAFKA_BOOTSTRAP_SERVERS}"
topic = "cicerone.recommendations"
```

Optional `timeout_seconds` (default 10; Kafka min 10 ms, max signed 32-bit
milliseconds) applies to Kafka connect/flush and RabbitMQ socket timeouts. RabbitMQ: `amqp_url` + `queue`, or `exchange` +
optional `routing_key` (empty is valid, e.g. fanout; omitted queue-mode
key is the queue name).
Payload: `{user_id, message_id, recommendations: [{user_id, item_id, rank, score,
source, …}]}`. `message_id` is a stable SHA-256 of `{user_id, recommendations}`
(also set on RabbitMQ properties). Kafka key is `user_id`. A publish that
fails partway raises, and a retry sends every affected user again with the
same `message_id`, so consumers should dedupe on it. Publish errors
(`PublishError`, `OSError`, `ValueError`) after a successful write are
logged and do not fail the job or incremental flush; any other publisher
error fails the job. A lost retrain fence after the write still fails the job. In an
incremental flush, any failure after the recommendations write (a manifest
error, a lost apply fence, a busy writer lock or unexpected error while
publishing, a failed heartbeat) is logged with
its traceback, counted in `cicerone_events_tick_errors_total` and as a
flush `error`, and the batch is acked so it is not applied twice; a lost
apply fence also drops leadership and the pending online fit. The cache
and serve reader are refreshed before those steps. The steps that failed
(reader refresh, manifest, sidecar publish, including a handled publish
error) are retried by the apply-lock holder on later ticks, at most every
30 seconds, until they succeed: the manifest is written unless a newer one
exists, and the sidecar gets the affected users' rows as storage holds
them then. These retries live in process memory and are lost on restart.
A redelivery after a crash or interrupt between the write and the ack is
not applied again (an id the source generated, e.g. RabbitMQ without `event_id`,
stays at-least-once): a hash of each event's id is saved in the same write as
the recommendations — the
`incremental_applied_events` table on db output
(`[output.options].applied_events_table`, a name no other output table uses; keyed
by recommendations table, so outputs sharing a database stay separate), the `recommendations.parquet`
metadata on dataset output — and an event already recorded is acked
instead of applied (`cicerone_events_replayed_total`). The key covers the id
and the payload, so a different event reusing a recorded id is applied. A key counts for 7 days; older ones are ignored and
pruned on the next write. Dataset output keeps at most the newest 100,000
keys (dropping unexpired ones logs a warning). A full write clears the keys
on both outputs; on db output a key older than the latest full-write manifest
is also ignored, so a full write by an older version supersedes it too. On db output the role needs `CREATE TABLE` for the first
incremental write, or create the table beforehand. This relies on one
writer: run several replicas with the apply lock described below. A
newer manifest `generated_at` skips publish so a stale snapshot cannot
land after a later write.
Requires the matching extra.

## High availability

Default is **one writer process**. Dataset output is whole-object
read-modify-write. Multi-replica serve is safe with a postgres or redis
`lock_backend` (apply / dataset-append lease). `in_process` remains
single-writer; `events.ha = true` with `in_process` fails at load.

A postgres or redis `job.trigger.lock_backend` is enough for serve to take
the apply lease (`{lock_key}:events:apply`) around write-through (not the
24h retrain TTL; Redis apply lease is 60s, refreshed while held). Set
`events.ha = true` as well when you claim multi-replica ingest — config
then requires db output for track and exposures. Fan-out sources poll
without the lease and acquire it when a micro-batch is ready to flush;
db / s3-list still take the lease to poll (single consumer). On lock busy
the flush nacks so lag stays honest. Redis `owned()` fences writes if the
lease expires mid-apply; Postgres `owned()` checks `pg_locks` for this
session. A dead Postgres lock probe **fails closed** (logged and
re-raised), not “lock free”. The same `owned()` callback is passed into
full `job.run()` (cron and `RunGuard` trigger) so a lost retrain lock skips
artifact and recommendation writes. Dataset `write_recommendations` and
`replace_recommendations_for_users` share `.recommendations.lock` on one
host and the `{lock_key}:dataset:append` lease when a distributed lock is
set.

Fan-out sources **heartbeat** in-flight messages for the duration of apply
(at the start of the flush, then every 15s).
S3 SQS `ReceiveMessage` sets visibility to 5 minutes (covering the
micro-batch window plus apply); heartbeat then extends the same window so
`fit_partial` cannot outrun it. Redis Streams `XCLAIM`s to the same consumer
with idle 0 so `XAUTOCLAIM` does not steal the PEL. A failed first heartbeat
nacks the batch. Online persist after `ack` retries,
then drops the pending fit if it still fails, the lease is lost, a full
retrain is in progress, or the batch job replaced the artifact — serving
rows from that flush stay written. Online extras on top of the last job
artifact are capped (`events.online.max_extra_interactions`).

| Source | Multi-replica |
| --- | --- |
| webhook | Single-ingress or sticky session; do not claim multi-replica ingest |
| db | Single poller (non-leader skips poll when the apply lease is configured) |
| s3 list | Single consumer; non-leader skips poll |
| s3 sqs | Delivery fan-out OK; apply still under the lease |
| redis_streams | Consumer groups + unique `consumer_name`; apply is leader-only |
| kafka | Consumer groups + unique `consumer_name`; apply is leader-only |
| rabbitmq | Competing consumers on one queue; apply is leader-only |

The retrain interlock engages when `lock_backend` is postgres or redis
(`start_events_runtime` builds the probe itself). Its optional
`busy_check` argument is left unset by the only caller in shipped code
(`serve.app`) — no batch path starts the events runtime at all. With
`lock_backend = "in_process"` a flush is never deferred while a full
retrain writes, and `cicerone_events_apply_busy_total{reason="retrain"}`
stays at zero unless you embed the worker yourself and pass a check.

## Ops

Loads and writes are **user-scoped** (affected users + `__cold_start__`):
`OutputSink.replace_recommendations_for_users` updates those users without
a full-table overwrite. The updater keeps an LRU cache of those rows
(default 2048 users) between micro-batches.

Serve `/metrics` (with `[serve].metrics_enabled` and `X-Metrics-Token`):

| Metric | Meaning |
| --- | --- |
| `cicerone_events_source_lag` | Source backlog (`-1` if unknown / events off). Webhook/S3-list: pending + in-flight. S3-SQS: that plus approximate visible queue depth. Redis Streams: `XPENDING` + group `lag`. DB: rows after watermark. |
| `cicerone_events_source_connected` | `1` when the source reports connected |
| `cicerone_events_flush_total{status=}` | `success` / `busy` / `error` (including failures after a committed write) |
| `cicerone_events_flush_events_total` | Events applied on successful flushes |
| `cicerone_events_last_success_timestamp_seconds` | Last successful flush (Unix seconds) |
| `cicerone_events_replayed_total` | Redelivered events already applied by an earlier write, acked without applying |
| `cicerone_events_tick_errors_total` | Unexpected exceptions outside handled flush paths, and flush failures after a committed write |
| `cicerone_events_lock_total{status=}` | Apply-lease `acquired` / `skip` |
| `cicerone_events_leader` | `1` while this replica owns the apply lock |
| `cicerone_events_apply_busy_total{reason=}` | Skip due to `lock` or `retrain` |

Lag/connected refresh each poll cycle (not on `/metrics` scrape). The
dashboard (when `[events]` is enabled) shows the latest incremental
**success** from recent manifests. With a dataset output, a later full
retrain overwrites `manifest.json`, so the panel may go empty until the
next flush (prefer a DB output for history).

## Delivery semantics

| Source | Typical delivery | Idempotency |
| --- | --- | --- |
| Webhook | At-least-once (client retries) | `event_id` / `idempotency_key`; short dedupe window |
| DB watermark | Near exactly-once | Advance watermark only after successful flush |
| S3 list (R2) / SQS | At-least-once | Object key + ETag dedupe |
| Redis Streams | At-least-once | `XACK` after successful flush; stream entry id fallback |
| Kafka | At-least-once | Commit offsets after successful flush; `{partition}-{offset}` fallback |
| RabbitMQ | At-least-once | `basic_ack` after successful flush; generated id when missing; fingerprint dedupe after reconnect |

Duplicate delivery can inflate weights for `quantity_scaled_events` on the
popular/latest path. Online LightFM persists the model artifact only after
the event source `ack`, so a nack/redelivery does not append the same
interactions twice. If that persist still fails after retries, the pending
fit is dropped (rows already written).

## Custom event sources

Write a class with the five `EventSource` methods from `cicerone.events.base`:

| Method | What it does |
| --- | --- |
| `connect()` | opens connections; called again on every poll while `health()` says it is not connected |
| `poll(max_events)` | returns up to `max_events` `NormalizedEvent`s |
| `ack(event_ids)` | confirms events and returns the ids it confirmed |
| `nack(events)` | puts events back and returns the ones it could not keep (the same objects, not copies) |
| `health()` | returns an `EventSourceHealth` |

It may also define:

- `close()`: called when the worker stops.
- `heartbeat(events)`: called when an apply starts and then from another thread
  until it ends, to keep unacked events from being redelivered.
- `ephemeral_event_ids = True`: for a source whose event ids change on
  redelivery. The worker then recognises repeats by their content, for events
  built with `generated_event_id=True`.

Raise `EventSourceError` for a failure the worker should retry. Any other
error stops the worker while serve keeps running, or stops serve if it happens
during startup.

Register it from your own entry point, before settings are loaded. The
`cicerone` command does not import your code, so start serve from that entry
point, with `CICERONE_CONFIG_PATH` set.

```python
import logging

from cicerone.events.registry import register_event_source
from cicerone.serve.app import main

logging.basicConfig(level=logging.INFO)
register_event_source("my_queue", MyQueueSource)  # called with events.options
main()
```

Then set `events.kind = "my_queue"` in the config serve reads. Give the
`cicerone` commands (`job`, `dashboard`) a config without it: they reject a
kind they don't know. With `events.ha = true`, a custom
source is polled only by the replica that holds the apply lock, like `db`.
