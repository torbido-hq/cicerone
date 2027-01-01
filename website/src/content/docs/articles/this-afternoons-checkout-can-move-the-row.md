---
title: This afternoon's checkout can move the row
description: A Node webhook sends paid Stripe Checkouts to Cicerone, which updates that customer's recommendations within about a minute.
date: 2026-08-28
lastUpdated: 2027-01-01
excerpt: How to feed Stripe purchases into an existing recommendations table during the day, and which customers and products it works for.
authors:
  - nicholas
---

You already run Cicerone at night, and you want a purchase made this afternoon to change that customer's recommendations before tomorrow. A Stripe webhook can do it: your app sends the paid checkout to Cicerone, and about a minute later the rows in the table are updated.

[Cicerone](https://cicerone.dev) is the job from the [nightly table](/articles/a-nightly-table-next-to-your-orders/) walkthrough, which fits [LightFM](https://making.lyst.com/lightfm/docs/home.html) at 03:00 UTC and writes a ranked table. For most shops that is still enough. This article adds the optional `[events.online]` path, which arrived in 0.7. The example is a Next.js route in Node, and it talks to Cicerone over plain HTTP.

## What a purchase changes

Your route verifies the Stripe signature, turns each line item into an event, and posts the events to Cicerone's serve process. Serve answers 202 and keeps them in an in-memory queue. Every 60 seconds, or sooner if 100 events are waiting, it applies the queue to the recommendations table in one write:

1. It puts the product just bought at the top of that customer's list. Personalized rows follow, in their old order unless step 2 applies, and any free places are filled with other products from the same batch.
2. If last night's job knew both the customer and the product, it ranks that customer again with the new purchase included. The LightFM weights stay as the job left them.
3. Once 100 such events have arrived since the last time, it also runs LightFM's `fit_partial`, a short training step that updates the weights, before ranking.

Two effects are worth planning for. You probably don't want to recommend the beer someone bought a minute ago, so filter recent purchases out when you render the row. And the places a customer had filled with bestsellers are refilled from that batch alone, so someone whose list was all bestsellers can drop to a single product until the next nightly run. Top up short lists with your own bestsellers query.

Only customers in the batch get new rows. Everyone else keeps last night's list until they buy something or the job runs. `GET /recommendations/{user_id}` and your own `SELECT … ORDER BY rank` read the updated rows with no change on your side.

A few things still wait for the nightly job. New customers and new products enter LightFM only when it runs, sequential models are trained only then, and the shared guest list is rebuilt only then. The job also refits from your full order history, so whatever happened during the day is replaced by its result.

If you run an `[experiment]`, steps 2 and 3 are skipped, and step 1 applies only to the variant that customer is [assigned to](/articles/the-same-customer-keeps-the-same-list/). That keeps the variants comparable.

## Which Stripe events count as a purchase

`checkout.session.completed` means the customer finished Checkout. With a card the session is normally paid at that point. With SEPA debit, ACH and some bank redirects it can still be `unpaid`, and Stripe later sends `checkout.session.async_payment_succeeded` or `checkout.session.async_payment_failed`.

The handler below sends a purchase in two cases: a completed session with `payment_status === "paid"`, and an async success. Everything else gets a 200 and is ignored, so a bank debit that fails next week never counts as a sale.

## Map Stripe to Cicerone

| Cicerone | Stripe | Where you set it |
| --- | --- | --- |
| `user_id` | `client_reference_id` | When you create the Checkout Session |
| `item_id` | Product `metadata.item_id`, else Price `lookup_key` | On the product or price |
| `event_type` | `"purchase"` | In the handler; it must be in `[event_weights]` |
| `occurred_at` | `session.created`, or `event.created` for an async success | In the handler, as Unix seconds |
| `quantity` | Line item `quantity` | From `listLineItems` |
| `event_id` | `{event.id}:{item_id}` | In the handler, one per line |

**The ids must be the ones your nightly job reads from your orders.** If the job trained on `sku-42` and you send `prod_…`, Cicerone accepts the event without an error. The personalized ranks don't change, and `prod_…` can end up at the top of that customer's list, where your join on products finds nothing. Send integer keys as text, with `String(user.id)`.

The handler skips a session that has no `client_reference_id`, and a line that has no catalog id. Five bottles of the same beer are one event with `quantity: 5`, and Cicerone dampens the quantity with `log1p` for the types listed in `quantity_scaled_events`.

`occurred_at` is when the interaction happened, and it decides what counts as recent. The two timestamps in the table differ slightly: a card payment is stamped when the session opened, and an async one when Stripe confirmed the payment. If the exact order matters to you, send your own order timestamp in both cases.

## The webhook

Set the customer id when you create the session:

```js
await stripe.checkout.sessions.create({
  mode: "payment",
  client_reference_id: String(user.id),
  line_items: [
    { price: priceId, quantity: 1 },
  ],
  success_url: `${origin}/thanks`,
  cancel_url: `${origin}/cart`,
});
```

Then add the route. It needs Node 18 or later and `npm install stripe`. `CICERONE_SERVE_TOKEN` is the value of `[serve].auth_token`. If you use Express, give the route the raw body with `express.raw({ type: "application/json" })`, because the signature check fails on parsed JSON.

```js
// app/api/stripe/route.js
import Stripe from "stripe";

const stripe = new Stripe(process.env.STRIPE_SECRET_KEY);
const serveUrl = (process.env.CICERONE_SERVE_URL || "http://localhost:8000").replace(/\/$/, "");
const eventsToken = process.env.CICERONE_SERVE_TOKEN;
const webhookSecret = process.env.STRIPE_WEBHOOK_SECRET;

function catalogItemId(line) {
  const price = line.price;
  if (!price) return null;
  const product = price.product;
  if (product && typeof product === "object" && product.metadata?.item_id) {
    return String(product.metadata.item_id);
  }
  if (price.lookup_key) return String(price.lookup_key);
  return null;
}

function mapSessionToEvents(session, occurredAt, lineItems, stripeEventId) {
  const userId = session.client_reference_id;
  if (!userId) {
    console.warn("skip session %s: no client_reference_id", session.id);
    return [];
  }
  const events = [];
  for (const line of lineItems) {
    const itemId = catalogItemId(line);
    if (!itemId) {
      console.warn("skip line %s on %s: no catalog id", line.id, session.id);
      continue;
    }
    events.push({
      user_id: String(userId),
      item_id: itemId,
      event_type: "purchase",
      quantity: line.quantity ?? 1,
      occurred_at: occurredAt,
      event_id: `${stripeEventId}:${itemId}`,
    });
  }
  return events;
}

export async function POST(request) {
  const raw = await request.text();
  const signature = request.headers.get("stripe-signature");
  if (!webhookSecret) {
    return new Response("set STRIPE_WEBHOOK_SECRET", { status: 500 });
  }

  let event;
  try {
    event = stripe.webhooks.constructEvent(raw, signature, webhookSecret);
  } catch {
    return new Response("invalid payload or signature", { status: 400 });
  }

  const isSync = event.type === "checkout.session.completed";
  const isAsyncSuccess = event.type === "checkout.session.async_payment_succeeded";
  if (!isSync && !isAsyncSuccess) {
    return Response.json({ ok: true });
  }

  const session = event.data.object;
  if (isSync && session.payment_status !== "paid") {
    return Response.json({ ok: true });
  }

  const occurredAt = isSync ? session.created : event.created;

  if (!eventsToken) {
    return new Response("set CICERONE_SERVE_TOKEN", { status: 500 });
  }

  const lineItems = await stripe.checkout.sessions
    .listLineItems(session.id, { expand: ["data.price.product"] })
    .autoPagingToArray({ limit: 100 });

  const events = mapSessionToEvents(session, occurredAt, lineItems, event.id);
  if (events.length === 0) return Response.json({ ok: true });

  const response = await fetch(`${serveUrl}/events`, {
    method: "POST",
    headers: {
      Accept: "application/json",
      Authorization: `Bearer ${eventsToken}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ events }),
  });

  if (response.status === 429) {
    return new Response(await response.text(), { status: 429 });
  }
  if (!response.ok) {
    return new Response(await response.text(), { status: 502 });
  }
  return Response.json(await response.json(), { status: 202 });
}
```

Stripe returns line items in pages, and `autoPagingToArray` collects up to the `limit` you give it, so raise 100 if your carts can be larger.

Any answer outside the 2xx range makes Stripe try again later. That is why the handler turns every Cicerone error into a 502, including a 400 for a malformed event: a 2xx would tell Stripe the purchase was delivered when it was not.

### Persist Stripe `event.id`

Stripe can deliver the same webhook more than once. Cicerone recognises an event it has already applied, with the same `event_id` and contents, for 7 days or until the next full job clears the record. To cover the time after that, keep your own list of processed Stripe ids:

```sql
CREATE TABLE processed_stripe_events (
  event_id TEXT PRIMARY KEY
);
```

Claim the id after mapping the session and before calling Cicerone. This replaces the `fetch` and the lines after it in the handler:

```js
const claimed = await db.query(
  `INSERT INTO processed_stripe_events (event_id)
   VALUES ($1)
   ON CONFLICT (event_id) DO NOTHING
   RETURNING event_id`,
  [event.id],
);
if (claimed.rowCount === 0) {
  return Response.json({ ok: true });
}

// If fetch throws, keep the claim: Cicerone may have accepted the events.
const response = await fetch(/* same request as above */);

if (!response.ok) {
  await db.query(
    `DELETE FROM processed_stripe_events WHERE event_id = $1`,
    [event.id],
  );
  return new Response(await response.text(), {
    status: response.status === 429 ? 429 : 502,
  });
}
return Response.json(await response.json(), { status: 202 });
```

When Cicerone answers with an error, the claim is released and Stripe's retry goes through. When the connection drops before any answer, you can't tell whether the events arrived. Keeping the claim means you may miss one live update, and the nightly job still picks the order up from your database.

The same is true of a serve restart. Events waiting in the queue are lost, and Stripe has already been told they were delivered, so they count from the next nightly run.

## Turn it on in Cicerone

The job has to save its model, and serve has to be able to verify it. Both sides need the same `artifact_hmac_key`, at least 16 bytes long, which signs the saved model. On the job:

```toml
[job]
save_model_artifact = true

[output]
# keep your existing kind and options
artifact_hmac_key = "${OUTPUT_ARTIFACT_HMAC_KEY}"
```

On the serve process, next to your existing `[serve]` section:

```toml
[output]
# keep your existing kind and options
artifact_hmac_key = "${OUTPUT_ARTIFACT_HMAC_KEY}"

[events]
enabled = true
ha = false
kind = "webhook"

[events.options]
# omit auth_token to reuse serve.auth_token
# max_pending = 10000

[events.incremental]
batch_size = 100
batch_window_seconds = 60
poll_interval_seconds = 1

[events.online]
enabled = true
```

Run the job once with the new settings before you restart serve. Serve refuses to start with `[events.online]` on if the key is missing or if there is no saved model in `[output]`. That output can be a database or a local path, but S3 is not supported here. The webhook uses `serve.auth_token` unless you set a separate `events.options.auth_token`.

The remaining settings, including how many live events Cicerone keeps on top of the saved model, are in [incremental events](/incremental-events/).

## Check that it works

Forward Stripe's events to your machine:

```sh
stripe listen --forward-to localhost:3000/api/stripe \
  --events checkout.session.completed,checkout.session.async_payment_succeeded,checkout.session.async_payment_failed
```

Pay with a test card as a customer who has bought before, for a product last night's job already knew. The handler should return 202 with your ids in `event_ids`. A minute later, the newest run in the manifest should have a `generated_at` after the purchase, and that customer's rows should be rewritten. The order of the list can stay the same if the product was already on it.

One purchase won't trigger `fit_partial`, which waits for 100 events. To see it run, lower the threshold in a development config only:

```toml
# development serve config only — default is 100
[events.online]
enabled = true
fit_min_events = 1
```

When something looks wrong, start here:

| What you see | Likely cause |
| --- | --- |
| 400 from your route | The signature check failed: wrong secret, or the body was parsed first |
| 429 | Cicerone's queue is full (`max_pending`, 10,000 by default); Stripe retries |
| 502 | Cicerone rejected the request; its message is in the response body |
| 500 | `STRIPE_WEBHOOK_SECRET` or `CICERONE_SERVE_TOKEN` is unset |
| 200 and no events | Unpaid session, no `client_reference_id`, or no catalog id on any line |
| 202, but personalized ranks never move | The ids differ from the ones the job trained on (`online_events_dropped_unknown` in the manifest counts these), or `[experiment]` is on |
| 202, and the change shows up late on GET | With file output and several serve processes, the others reload every 60 seconds (`[serve].refresh_interval_seconds`) |

## When this is the wrong tool

- You need the new list inside the checkout response. The update takes up to a minute, so show something else on the thank-you page.
- The products that matter were added today. They reach LightFM with the next nightly job. Until then only customers in the same batch as a purchase of one can see it.
- You want to record what shoppers saw and clicked. That goes to `POST /track`, covered in [A fetch is not an impression](/articles/a-fetch-is-not-an-impression/).
