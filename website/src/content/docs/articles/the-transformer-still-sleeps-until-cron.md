---
title: The transformer still sleeps until cron
description: How to train SASRec in Cicerone's nightly job and keep torch out of the process that answers requests.
date: 2026-11-06
lastUpdated: 2027-01-01
excerpt: A transformer can write the same nightly table as LightFM. This is the setup, what it learns from your orders, and what it can't do during the day.
authors:
  - nicholas
---

You have a nightly recommendations table and you want a transformer to rank it, so that the order in which people bought things counts. Cicerone can train one in the same nightly job and write the same table. Your homepage reads it exactly as before, and a click during the day has no effect on the model.

This builds on the [nightly table](/articles/a-nightly-table-next-to-your-orders/) walkthrough and replaces its LightFM half with the optional `sequential` strategy. The default model is [SASRec](https://arxiv.org/abs/1808.09781), which learns to predict the next product from the ones before it. BERT4Rec and HSTU are also available.

## When this is worth it

A sequence model needs customers with a history. If half of yours have bought fewer than five different products, stay with LightFM and bestsellers. Cicerone's own model search uses that as its default cut-off and leaves `sequential` out below it (`[job.sequential].min_median_interactions`). If you list the model yourself, as below, nothing checks this for you.

It also helps to know what the model sees. The job first combines your events into one row per customer and product, dated at the last purchase. Someone who bought A, then B, then A again becomes "B, then A". The model learns the order in which people last bought different products, and repeat purchases only add weight to a row. By default it looks at each customer's latest 50 products.

## Build an image with torch

The normal image leaves torch out, which is what you want for the process that serves requests. Build it from the root of a Cicerone checkout:

```sh
docker build -t cicerone -f docker/Dockerfile --target runtime .
```

`--target runtime` matters here. Without it Docker builds the last stage in the file, which is a test image.

Then add a second image for the nightly job. Save this as `Dockerfile.sequential` in the same folder:

```dockerfile
FROM cicerone
USER root
COPY requirements-sequential.txt /tmp/requirements-sequential.txt
RUN pip install --no-cache-dir -r /tmp/requirements-sequential.txt \
    && rm /tmp/requirements-sequential.txt
USER cicerone
```

```sh
docker build -t cicerone-sequential -f Dockerfile.sequential .
```

If you forget this step, the job stops with `strategy 'sequential' requires torch; install with: pip install 'cicerone-recommender[sequential]'`.

## Turn it on

Change these settings in the two files from the nightly walkthrough:

```toml
# features.toml — the nightly file sets enabled = true
[blending]
enabled = false
```

```toml
# cicerone.toml — same [input] / [output] as the nightly post
[job]
mode = "batch"
top_k = 20
models = ["sequential", "popular"]
cron_schedule = "0 3 * * *"
feature_config_path = "/app/config/features.toml"

[model.sequential]
architecture = "sasrec"
# epochs = 3
# session_max_len = 50
# train_min_user_interactions = 2

# [job.sequential]
# min_median_interactions = 5
```

Run the job from the new image, with the same mounts and environment variables as before:

```sh
docker run --rm \
  --network myapp_default \
  -e INPUT_DATABASE_URL \
  -e OUTPUT_DATABASE_URL \
  -v "$PWD/cicerone/cicerone.toml:/app/config/cicerone.toml:ro" \
  -v "$PWD/cicerone/features.toml:/app/config/features.toml:ro" \
  cicerone-sequential \
  job --config /app/config/cicerone.toml
```

In the table, rows the transformer chose have `source = 'sequential'`, and the bestsellers that fill the remaining places have `popular_fallback`. Products a customer already bought are left out of the `sequential` rows. Customers with no history get bestsellers only.

**With blending off, the job writes no `__cold_start__` list.** Use your own bestsellers query for guests. If you would rather keep the guest list, leave blending on; the transformer still contributes, but its rows are then labelled `personalized` or `blended`, so you can't tell them apart by `source`.

Cicerone's SASRec settings are smaller than the RecTools defaults, with 64 factors and 3 epochs. They are listed in `config/cicerone.toml`, and you can override any of them under `[model.sequential]`.

### The other two models

`architecture = "bert4rec"` learns by hiding products in a history and guessing them. It needs no other change.

`architecture = "hstu"` also needs `relative_time_attention = false`. With its default of `true`, the job trains and then fails with ``This model requires `context` to be provided for recommendations generation``, and the old table stays in place. That option uses the time between events, and after the grouping described above there is little of it left to learn from.

## Read the table

Your `SELECT … ORDER BY rank` from the nightly walkthrough works unchanged. If your app can't reach the database, run `cicerone serve` from the normal image and call it over HTTP. Cicerone's Python package includes a small client, and `pip install cicerone-recommender` doesn't bring in torch:

```python
import os
from fastapi import FastAPI, HTTPException
from cicerone.serve_client import ServeClient, ServeClientError

app = FastAPI()
client = ServeClient(
    os.environ.get("CICERONE_SERVE_URL", "http://localhost:8000"),
    token=os.environ["CICERONE_SERVE_TOKEN"],
)

@app.get("/for-you/{user_id}")
def for_you(user_id: str, limit: int = 8):
    try:
        body = client.recommendations(user_id, limit=limit)
    except ServeClientError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return {
        "user_id": body.user_id,
        "fallback": body.fallback,
        "items": [
            {"item_id": row.item_id, "rank": row.rank, "source": row.source}
            for row in body.items
        ],
    }
```

`CICERONE_SERVE_TOKEN` is the value of `[serve].auth_token` in the serve config. For a customer it has never seen, serve returns the guest list. With blending off there is none, so it returns another customer's list that contains bestsellers, with `fallback` set to true. Check that field if you would rather show your own bestsellers.

## Updating during the day

With `[events.online]`, the setup from the [checkout article](/articles/this-afternoons-checkout-can-move-the-row/), serve can rank a customer again after a purchase. For the transformer this means the new purchase is added to the customer's history and the model ranks with last night's weights. Training still happens only in the nightly job. Both the customer and the product must have been in that job's data.

Serve then has to load the saved model, which imports torch. Run it from `cicerone-sequential`, because on the normal image it fails at startup. If you leave `[events.online]` off, serve never opens the model and the normal image is enough.

## When this is the wrong tool

- The next product has to depend on the click that just happened. That needs a model running inside the request, which Cicerone doesn't do.
- Most customers have bought only a few different products. LightFM or plain bestsellers will do as well for less work.
- You want to learn from the exact timing of every view and click. The job keeps only the last date per product.

Start by running the job once and counting rows by `source`. If `sequential` rows look sensible for customers you know, put half your signed-in traffic on them and compare. [The same customer keeps the same list](/articles/the-same-customer-keeps-the-same-list/) shows how. The models and their settings are described in [how it works](/how-it-works/).
