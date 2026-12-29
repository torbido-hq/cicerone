# Serve API client examples

Minimal examples for calling Cicerone serve mode. Point them at a live
serve process (`cicerone serve` or the serve container — see the README
Serve section and [docs/tutorial.md](../../docs/tutorial.md) step 12).

OpenAPI / ReDoc also embed language samples (`x-codeSamples`, including
Ruby) on `/health`, `/recommendations/{user_id}`, `POST /recommendations/batch`, `GET /item-scores`,
`POST /events` (when webhook events are enabled), and `POST /track` (when
`[track]` is enabled)
— open `http://localhost:8000/redoc` or the checked-in
[`docs/openapi/serve.openapi.json`](../../docs/openapi/serve.openapi.json).

```sh
export CICERONE_SERVE_URL=http://localhost:8000
export CICERONE_SERVE_TOKEN=tutorial-token   # matches [serve].auth_token
# optional: CICERONE_USER_ID=alice

python3 examples/serve/python_client.py  # needs cicerone-recommender; ServeClient → typed responses
node examples/serve/fetch.mjs            # Node 18+ / browser-style fetch
examples/serve/curl_examples.sh          # curl; needs python3 or python (json.tool / json.dumps)
```

Interactive docs while serve is up: `http://localhost:8000/docs` (Swagger)
and `http://localhost:8000/redoc` (code samples).

Prometheus process metrics (no bearer token): `GET /metrics`. Optional
`[serve].metrics_token` → send `X-Metrics-Token`. See the README Serve
section.

`POST /events` is present only when `[events]` webhook ingest is enabled
on that serve process. Tutorial step 13 walks through a local webhook;
see [docs/incremental-events.md](../../docs/incremental-events.md).
`POST /track` is present when `[track]` is enabled — impressions and clicks,
not training events; see [docs/evaluation.md](../../docs/evaluation.md).
`CICERONE_POST_TRACK=1` on the Python / fetch examples posts one
`kind=impression` row per **returned** GET item (same contract as
`serve.log_impressions`). That is not proof the host rendered the item.
For `/popular`, `/latest`, `/similar/{item_id}` and `/session/recommendations`,
send the response's `surface` with the impression and the click.
`POST /events` `202` means queued, not that recommendations changed.
Set `CICERONE_POST_TRACK=1` (and `CICERONE_POST_EVENTS=1` for `/events`)
before the curl script. The script JSON-encodes `CICERONE_USER_ID` with
`python3` (or `python`).
