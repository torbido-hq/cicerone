<img src="images/cicerone-logo.svg" alt="Cicerone" width="200">

# How Cicerone works

Cicerone is a **batch hybrid recommender**. It reads interaction events,
weighs them, fits one or more strategies, combines those rankings into a
per-user top-K table, and writes that table. Optional serve mode is a
**read API over those rows** — `GET /recommendations/{user_id}` never runs
LightFM or SASRec.

These are three separate flows:

```
BATCH
source data → job → model/ranking → materialized recommendations → output
    → GET /recommendations
```

```
INCREMENTAL
POST /events → accepted/buffered → flush/update → output changes
    → serving sees the change
```

```
QUALITY
recommendation returned or rendered → impression tracking → click tracking
    → attribution → Quality / CTR
```

Do not treat a GET, a `POST /events` `202`, and a Quality impression as
the same operation.

Packages and I/O live in [architecture.md](architecture.md). Config knobs
live in [configuration.md](configuration.md). This page is the product and
algorithm story: what each strategy is, how they differ, and which papers
or docs to read next.

## Pipeline

![Pipeline from events through weighting, fitting, combining, and boosts to a recommendations table, with optional incremental events writing through](images/pipeline.svg)

1. Load `events` (required) plus optional `users` / `items`.
2. Turn raw events into weighted `(user, item)` pairs (`features.toml` +
   `[job].half_life_days`).
3. Fit every name in `[job].models` (RecTools `model_from_config`, plus
   in-repo `content_fallback`).
4. Resolve eligibility into a per-cohort allowlist **before** scoring: each
   strategy fills top-K from allowed items only, and a cohort whose allowlist
   is empty produces no rows at all.
5. Combine with **one** of: priority order, weighted reciprocal rank fusion,
   or per-user blending.
6. Apply boosts (soft re-rank) to the combined list.
7. Write `recommendations` + a run `manifest` (and an items snapshot so
   serve can filter by category / availability). After boosts,
   `[job.explain]` (default on) persists a `reasons` JSON column — see
   [Why this item](#why-this-item).

Full `job.run()` is the drift backstop (cron or `POST /trigger/retrain`).
When `[job.trigger]` is enabled, the dashboard status page posts that same
webhook. The trigger token stays on the dashboard process.

## What `GET /recommendations` does

```
batch job (and optional incremental flush)
    → materialized recommendation rows
    → [output]
    → serve
    → GET /recommendations/{user_id}
    → POST /recommendations/batch
```

The handler loads rows (and filters `category` / availability). It does
**not** load a model artifact, fit, or recompute from raw interactions.
`[events.online]` LightFM `fit_partial` runs in the serve **events
worker**, then writes rows; GET still only reads.

- **Dataset output:** serve caches the parquet file in memory. A successful
  incremental flush calls `reader.refresh()`. The
  `[serve].refresh_interval_seconds` timer (default 60s) is the backup
  reload, and also picks up a batch job that rewrote the file.
- **DB output:** GET queries one user. `POST /recommendations/batch` loads
  those users in one `WHERE user_id IN (…)` read. The refresh timer only
  reloads the items snapshot used for filters.

Unknown `user_id`: `__cold_start__` when blending wrote it, else one
`popular_fallback` / `latest` user's top-K, else GET 404s and batch returns
`items: []`.

## Interaction weighting

This runs **before** any model. Unknown `event_type`s are dropped.
Purchases and views are [implicit feedback](https://yifanhu.net/PUB/cf.pdf)
(Hu, Koren & Volinsky, 2008) — a weak yes, not a star rating. The table
below is Cicerone's weight recipe, not that paper's ALS.

| Step | Config | Effect |
| --- | --- | --- |
| Type weight | `[event_weights]` | Base weight per `event_type` |
| Quantity | `quantity_scaled_events` | Those types also scale by `log1p(quantity)` |
| Caps | `[event_caps]` | Keep the **most recent** N events per `(user, item, event_type)` |
| Recency | `[job].half_life_days` (default 90) | Exponential decay on `occurred_at` |
| Aggregate | always | One weight per `(user, item)` before RecTools `Dataset.construct` |

Aggregation is why **sequential sequences are unique items ordered by last
interaction**, not raw session streams with repeats. Tune the weights in
`config/features.toml`; see [configuration.md](configuration.md#feature-config).

## Strategies

`[job].models` picks which of these to fit. Default is
`["collaborative", "item_based", "popular"]`. Personalized strategies run
for warm users; `popular` / `latest` backfill. Hyperparameters stay in
`[model.<name>]` / `config/cicerone.toml` — this page does not repeat them.

| Name | Idea | Who it scores | Extra deps |
| --- | --- | --- | --- |
| `collaborative` | Hybrid matrix factorization + metadata | Warm users (interactions **or** features) | none |
| `item_based` | Item–item KNN on interaction vectors | Users with interactions | none |
| `sequential` | Transformer next-item on ordered history | Users with interactions | `cicerone-recommender[sequential]` |
| `ease` | Dense item–item autoencoder (EASE) | Users with interactions | none |
| `als` | Implicit ALS, optional side features | Users with interactions | none |
| `content_fallback` | Cosine over item category features | Users with interactions; **cold catalog items** | none (in-repo) |
| `popular` | Global interaction counts | Everyone (non-personalized) | none |
| `popular_in_category` | Popularity mixed across item categories | Everyone (non-personalized) | none |
| `latest` | Popularity in a recency window | Everyone (non-personalized) | none |
| `random` | Uniform random items (sanity baseline) | Everyone (non-personalized) | none |

### `collaborative` — LightFM

RecTools [`LightFMWrapperModel`](https://rectools.readthedocs.io/en/stable/api/rectools.models.lightfm.LightFMWrapperModel.html)
(default WARP). LightFM embeds users, items, and **side features** in one
latent space, so a user with only profile columns (no purchases) can still
get personalized rows.

That is the difference vs `item_based` / `sequential` (those need
interaction history) and vs `popular` (no user vector at all). Cicerone
treats “warm” as *present in the dataset* — interactions **or** features.

WARP is the default LightFM loss. `[model.collaborative.model].loss` can be
`bpr`, `logistic`, or `warp-kos` without changing the strategy name. Do not
set `[model.collaborative].cls` to another RecTools model when
`[events.online]` is on — online refresh is LightFM `fit_partial`. Use
`ease` or `als` as their own `job.models` names instead.

Paper: [Kula, *Metadata Embeddings for User and Item Cold-start Recommendations*, 2015](https://arxiv.org/abs/1507.08439).
WARP loss: [Weston, Bengio & Usunier, IJCAI 2011](https://www.ijcai.org/Proceedings/11/Papers/460.pdf).

### `item_based` — item-item KNN

RecTools [`ImplicitItemKNNWrapperModel`](https://rectools.readthedocs.io/en/stable/api/rectools.models.implicit_knn.ImplicitItemKNNWrapperModel.html)
wrapping [`pm-implicit`](https://github.com/chezou/pm-implicit) `TFIDFRecommender`
(CUDA 12 fork of [`implicit`](https://github.com/benfred/implicit); import name is still `implicit`).
Each item is a vector of who interacted with it; neighbors are similar
items (`model.item_based.model.K`, default 20).

No latent factors, no time order, no item metadata. Independent of
`content_fallback` (that one ranks **unseen catalog** items by features).
Feature-only users skip this strategy.

Paper: [Sarwar et al., *Item-Based Collaborative Filtering Recommendation Algorithms*, WWW 2001](https://files.grouplens.org/papers/www10_sarwar.pdf).
Cicerone's neighbor model defaults to TF-IDF item-item kNN, not that paper's cosine
over raw co-purchase counts. `[model.item_based.model].cls` can be
`CosineRecommender` or `BM25Recommender` (same RecTools wrapper).

### `ease` — EASE

Opt-in. RecTools [`EASEModel`](https://rectools.readthedocs.io/en/stable/api/rectools.models.ease.EASEModel.html):
a dense item–item linear autoencoder. Strong implicit-feedback baseline;
memory grows with catalog size. Users need interaction history (no
feature-only cold start). Online LightFM refresh does not update this
model.

### `als` — implicit ALS

Opt-in. RecTools [`ImplicitALSWrapperModel`](https://rectools.readthedocs.io/en/stable/api/rectools.models.implicit_als.ImplicitALSWrapperModel.html)
over `pm-implicit` ALS. Cicerone default sets `fit_features_together = true`
so the user/item features already on the RecTools `Dataset` participate.
Still requires interactions at recommend time. Not used by `[events.online]`.

### `sequential` — SASRec, BERT4Rec, or HSTU

Opt-in (`job.models`); not in the default chain. RecTools
[`SASRecModel`](https://rectools.readthedocs.io/en/stable/api/rectools.models.nn.transformers.sasrec.SASRecModel.html)
(default), `BERT4RecModel`, or `HSTUModel` via `[model.sequential].architecture`.
Needs `pip install 'cicerone-recommender[sequential]'` or
`pip install -r requirements-sequential.txt`. The default Docker image does
**not** install torch; serve never imports it.

SASRec defaults follow RecTools eSASRec (`sampled_softmax` + LiGR layers).
Sequences are **distinct items sorted by last-touch time** after aggregation —
not a click stream with repeats — so HSTU relative-time bias is weak here.

| | SASRec | BERT4Rec | HSTU |
| --- | --- | --- | --- |
| Attention | Unidirectional (causal) | Bidirectional | Pointwise; optional relative time/position |
| Training | Shifted sequence: predict the next item | Cloze / item masking (MLM) | Shifted sequence (SASRec-style) |
| Typical use | Next-item from left context | Fill-in from both sides | Next-item; time bias needs raw event order |

Papers: [Kang & McAuley, SASRec, 2018](https://arxiv.org/abs/1808.09781);
[Sun et al., BERT4Rec, 2019](https://arxiv.org/abs/1904.06690);
[Zhai et al., HSTU, 2024](https://arxiv.org/abs/2402.17152). RecTools
walkthrough:
[transformer tutorial](https://rectools.readthedocs.io/en/stable/examples/tutorials/transformers_tutorial.html).

AutoML **drops** `sequential` (INFO log) when torch is missing or median
distinct items/user is below `[job.sequential].min_median_interactions`
(default 5). Sparse catalogs should leave it off.

### `content_fallback` — cold catalog items

In-repo cosine similarity: one-hot **categorical / list** `item_features`
vs the user’s recent history (capped). Recommends items with **zero
interactions** — new SKUs, not new users. Not text TF-IDF. Off unless
`[job.content_fallback].enabled = true` (then inserted before the first
non-personalized strategy if you did not list it in `models`).

### `popular` and `latest`

Both are RecTools
[`PopularModel`](https://rectools.readthedocs.io/en/stable/api/rectools.models.popular.PopularModel.html).
`popular` is global counts. `latest` restricts to a window (`period = { days = 14 }`
by default) — trending, not an embedding of recency.

**Two different “latest” ideas:** the `latest` **strategy** is windowed
popularity on interactions. Per-user **blending** can also rank by item
datetime columns (`published_at`, …). While blending is on, the `latest`
strategy is skipped so those two rankings do not fight, and `popular` is
added when missing. Incremental events
always refresh popular/latest **slices** of the written table. With
`[events.online]` (and experiments off), the serve events worker also
continues LightFM on IDs already in the last artifact and rewrites
personalized / item-KNN / content-fallback rows for affected users. `GET
/recommendations` still does not re-fit. See
[Incremental vs full retrain](#incremental-vs-full-retrain).

### `popular_in_category`

Opt-in RecTools
[`PopularInCategoryModel`](https://rectools.readthedocs.io/en/stable/api/rectools.models.popular_in_cat.PopularInCategoryModel.html).
Mixes per-category popularity (`mixing_strategy = "group"` by default) using
`[model.popular_in_category].category_feature` (default `category`, which
must exist on items). AutoML drops this candidate when the items frame is
missing that column.

### `random`

Opt-in RecTools `RandomModel`. Uniform catalog samples for experiment or
AutoML sanity checks. Do not ship it as the only production strategy.

## Combining strategies

Only one combiner is in charge.

**Priority** (default). Earlier `[job].models` fill top-K first; later
names only backfill. Duplicate `(user, item)` keeps the earlier source.

**Weighted RRF.** Set `[job.model_weights]`. Each strategy contributes
`weight / (rrf_k + rank)` (default `rrf_k = 60`); scores sum. Heterogeneous
raw scores never need aligning. `source` becomes a `+`-joined label in
`models` order (for example `popular_fallback+latest`). An empty
`[job.model_weights]` table still enables fusion at weight `1.0`. Classic
reciprocal rank fusion: [Cormack, Clarke, Buettcher, SIGIR 2009](https://dl.acm.org/doi/10.1145/1571941.1572114).

**Per-user blending.** `[blending]` in `features.toml`. Personalized weight
grows with the user’s distinct `(user, item)` count (linear or sigmoid);
the remainder splits between `popular` and date-based `latest`. Cold /
low-history users lean non-personalized without a hard cutoff. If both RRF
and blending are set, blending wins and the job logs a warning.

To compare two combiners (or two model lists) on live traffic, use
`[experiment]` — a sticky user hash onto whole recipes, not a post-hoc
source attribution chart. See [experiments.md](experiments.md).
CTR and conversion of what the host actually showed come from host-reported
impressions and clicks (`POST /track`), not `POST /events`. See
[evaluation.md](evaluation.md).

## Policies

Evaluated at **batch recommend time**. Serve does not re-run eligibility or
boosts (it can still filter the items snapshot with `?category=` and
`exclude_unavailable`).

- **Eligibility** — hard allowlist. Users with the same attributes share a
  cohort and one `items_to_recommend` set. Empty allowlist → that cohort is
  skipped (no silent fallback to the full catalog).
- **Boosts** — multiply scores after over-fetching
  (`boost_overfetch_factor` × `top_k`, default 3), re-rank, truncate.
  With the priority combine, items re-rank only within their strategy's
  block: raw scores from different models are not comparable.
  Commercial overlay; `source` stays a strategy name.

Recipes: `config/features.toml` and
[configuration.md](configuration.md#feature-config).

## Why this item

Serve cannot reconstruct a model-level explanation on the request path.
When `[job.explain]` is on (default), the batch job writes a `reasons`
JSON column: contributing sources (rank / weight / RRF term), boost rules
that changed the score, and similar history items plus shared catalog
attributes (Jaccard over the same item-feature tokens as content fallback).
`source` is unchanged. Disable with `[job.explain].enabled = false` (batch
job, online LightFM rewrite, and incremental popular/latest/incremental
reason dumps). Writing to an existing DB recommendation table without the
column fails until you run `ALTER TABLE … ADD COLUMN reasons TEXT`.

## AutoML

`[job.automl]` backtests candidate `models` / `weights` / `rrf_k` over
time folds of your events (`MAP` / `NDCG` / `Recall` / `HitRate` / `MRR` /
`Precision` via RecTools metrics)
and picks the winner for that run. Each fold drops train `(user, item)`
pairs from test truth **and** from the candidate lists so popular cannot
score or occupy slots with already-seen items. Set `[job.automl].debias = true` to pass
RecTools `DebiasConfig` into those metrics (default off). It is not a neural
architecture search.
Fitted models **and** per-strategy `recommend()` frames are reused across
candidates within a fold; only the combination step is recomputed. Sequential
skip rules above still apply.

## Incremental vs full retrain

`[events]` injects recency boosts and may backfill popular / latest for
affected users, filtered by the items snapshot. Existing `__cold_start__`
is kept. With `[events.online]`, the serve
events worker also continues LightFM (`fit_partial`) on IDs already in the
last model artifact and rewrites those users' personalized / item-KNN /
content-fallback rows — still write-through, not request-path inference.
That online rewrite is skipped while `[experiment]` is on. New catalog IDs
and sequential models wait for the next full `job.run()`.
`POST /events` `202` is acceptance into the source, not a completed
rewrite. Dataset serve reloads on a successful flush (`reader.refresh`)
and on the refresh timer; DB serve reads the table on the next GET.
Operator guide: [incremental-events.md](incremental-events.md).

## Cold-start

A user is truly cold only if they are **absent** from the dataset (no
interactions **and** no features). Feature-only users are warm for LightFM.
Serve / dashboard answer an unknown `user_id` with `fallback: true` rather
than a bare 404 — when there is something to fall back to. The job writes the
`__cold_start__` set whenever `popular` is in the run (popular-only under
priority or RRF; blending may also mix in `latest`). Incremental events keep
an existing sentinel and do not rebuild it from the flush. Without a sentinel
the reader substitutes one `popular_fallback` / `latest` user's top-K, and
404s if the table has neither.

## Erase one user

`cicerone forget-user USER_ID` drops that user's rows from the output store:
recommendations, track events, exposures, and recommendation-history
snapshots, including a legacy `recommendation_history.parquet`. It does not
delete the catalog user or their training events (`DELETE /users/{id}` does
that). The output must be `kind = "db"` or a local dataset path. Object-store
output is refused because a JSONL rewrite there is not atomic. Database
deletes commit in one transaction; on MySQL that all-or-nothing erase needs
InnoDB for every table it touches. Local files are staged first and swapped
in together; if a swap fails, the files already swapped are put back. A
crash during the swap can leave the originals as `.<file>.*.bak` next to
them. A history or recommendations file that has rows but no `user_id`, and
a track or exposure line that is not a user row, are refused before anything
is removed. Stored ids are matched after trimming whitespace, so on a
large database output each table is scanned once; erase during a quiet window.
Rows written for the user while the command runs may be kept: track events
and exposures from any replica, and recommendations and history from a job or
incremental update already under way. Pause that user's traffic and wait for a
running job or update to finish, or run the command again afterwards. With
`track.redis_url` and object-store output the command is refused like any
object-store output, before anything (Redis included) is erased.
Rewritten local files keep their permission bits but are owned by the user
running the command.

The erase is permanent. Once the transaction commits or the files are
swapped, cicerone keeps no copy, so back up the output store first if the
rows may be needed again.

When a distributed writer lock is configured, the command holds it for the
erase. Without one, run it while no job or incremental flush is writing:
such a write can put the user's recommendations back. The next job run also
rebuilds recommendations for a user still in the catalog. Serve keeps rows it
already cached until its next refresh (`serve.refresh_interval_seconds`).

With `track.redis_url`, Redis is checked first, so an unreachable Redis fails
before anything is erased. The Redis track log is then erased after the output
store; if that step fails, the output rows are already gone, so run the command
again to finish.
