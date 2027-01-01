---
title: A fetch is not an impression
description: How to measure click-through on a recommendations widget by reporting what the page showed, with a Laravel example.
date: 2026-09-17
lastUpdated: 2027-01-01
excerpt: Counting API calls overstates how often shoppers saw a product. Report impressions and clicks from the page, and Cicerone works out the click-through rate.
authors:
  - nicholas
---

You want to know how often shoppers click the recommendations on your homepage. Counting calls to the recommendations API gives the wrong answer, because a cache warmer, a health check and a retry all fetch lists that no shopper sees. Your page has to report what it showed, and Cicerone can turn those reports into a click-through rate.

The example is Laravel, and the list can come from the SQL join in the [nightly table](/articles/a-nightly-table-next-to-your-orders/) walkthrough or from `GET /recommendations/{user_id}`.

## What to send

Your app sends two kinds of report to `POST /track`:

- an **impression** for each product the widget showed, with its position
- a **click** when the shopper taps one

Purchases need no extra call. Cicerone reads them from the same order data the nightly job uses.

`POST /events` is a different endpoint. It feeds purchases and other events into the recommendations, as in the [checkout article](/articles/this-afternoons-checkout-can-move-the-row/), and nothing sent there appears in the click-through rate. In the same way, clicks sent to `/track` never train the model.

Serve has a shortcut called `log_impressions`, which records an impression for every product it returns. It counts fetches, with all the problems above, so leave it off if you report impressions yourself.

## Turn tracking on

Add this to the config of the serve process, which receives the reports, and of the dashboard, which shows the result:

```toml
[track]
enabled = true
# attribution_window_hours = 24
# conversion_event_types = ["purchase"]
# min_impressions = 100
```

Add it to the nightly job too if you want the job to save a report with each run. The dashboard then shows that saved report until the next run; otherwise it calculates the numbers when you open the page.

You need a running serve process for `/track` even if your homepage reads the table with SQL. The reports are stored next to your `[output]`: in a table for a database, or in `track.jsonl` for a local folder. S3 is not supported.

## Report impressions

Send the impressions when the page renders, using the same rows the template prints:

```php
use Illuminate\Support\Facades\Http;

function postTrack(array $rows): void
{
    $url = rtrim(env('CICERONE_SERVE_URL'), '/').'/track';
    $response = Http::acceptJson()
        ->asJson()
        ->withToken(env('CICERONE_SERVE_TOKEN'))
        ->post($url, ['events' => $rows]);
    if (!$response->successful()) {
        report(new \RuntimeException('Cicerone /track '.$response->status()));
    }
}

function impressionRows(string $userId, iterable $painted, string $occurredAt): array
{
    $rows = [];
    $rank = 1;
    foreach ($painted as $row) {
        $rows[] = [
            'kind' => 'impression',
            'user_id' => $userId,
            'item_id' => (string) $row->item_id,
            'rank' => $rank,
            'occurred_at' => $occurredAt,
            'event_id' => 'imp:'.$userId.':'.$row->item_id.':'.$rank.':'.$occurredAt,
            'variant' => $row->variant ?? null,
        ];
        $rank++;
    }
    return $rows;
}

$occurredAt = now()->utc()->format('Y-m-d\TH:i:s\Z');
postTrack(impressionRows((string) $user->id, $painted, $occurredAt));
```

`$painted` holds only the products on the page, so if the query returned twenty and the widget shows eight, pass the eight.

Cicerone stores each `event_id` once. Here the id includes the render time, so sending the same array again after a timeout changes nothing, and the next page view counts as new. Create the timestamp once per render and reuse it for retries.

A failed report shouldn't break the homepage, so `postTrack` only logs it. To keep the page fast, call it from a queued job or after the response is sent.

## Report clicks

Create the id in the browser when the shopper taps, and send it to your own app, which keeps the serve token private:

```js
const eventId = crypto.randomUUID();
await fetch('/cicerone/click', {
  method: 'POST',
  headers: {'Content-Type': 'application/json'},
  body: JSON.stringify({ item_id, event_id: eventId }),
});
// retry this request with the same eventId
```

```php
public function click(Request $request)
{
    $data = $request->validate([
        'item_id' => ['required', 'string'],
        'event_id' => ['required', 'string'],
    ]);
    $occurredAt = now()->utc()->format('Y-m-d\TH:i:s\Z');
    postTrack([[
        'kind' => 'click',
        'user_id' => (string) $request->user()->id,
        'item_id' => $data['item_id'],
        'occurred_at' => $occurredAt,
        'event_id' => $data['event_id'],
    ]]);
    return response()->noContent();
}
```

If the browser retries, it must send the same `event_id`. A second tap gets a new one. Taking the customer from the session, as here, also stops a visitor from reporting clicks for someone else.

## How the rate is calculated

The Quality page in the dashboard shows the share of impressions that were clicked. A click counts when the same customer was shown the same product earlier, within 24 hours by default (`attribution_window_hours`). If there were several impressions, it is matched to the latest one before the click. Clicks without an earlier impression are stored and left out of the rate.

Two taps on the same impression count once, so the rate never goes above 100%.

The page also shows two conversion rates: purchases after a click, and purchases after an impression with or without a click. Both are divided by impressions, and each impression counts for at most one purchase.

These numbers tell you what shoppers did after seeing a product. To find out whether the recommendations caused it, compare two lists on separate groups of customers, as in [The same customer keeps the same list](/articles/the-same-customer-keeps-the-same-list/).

## If the numbers look wrong

| What you see | Likely cause |
| --- | --- |
| `/track` returns 404 | `[track]` is off in the serve config |
| `/track` returns 401 | The token differs from `[serve].auth_token` |
| `/track` returns 400, `impression requires rank >= 1` | An impression was sent without a position |
| 202 with `accepted` 0 | That `event_id` is already stored, which is normal for a retry |
| Far more impressions than page views | `log_impressions` is on, or each retry creates a new timestamp |
| Far fewer impressions than page views | The `event_id` has no render time, so repeat views collapse into one |
| Clicks are stored but the rate stays at zero | No earlier impression for the same customer and product, or the window has passed |
| New reports don't show up | The job saved a report; the page updates after its next run |

The full rules are in [evaluation](/evaluation/).

## When this is the wrong tool

- You want page analytics, funnels or session recordings. Use PostHog, Google Analytics or similar.
- You want clicks to change the recommendations. Send them to `POST /events` and give the event type a weight in `[event_weights]`.
