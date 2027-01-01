---
title: The same customer keeps the same list
description: How to A/B test two recommendation setups in Cicerone, with each customer staying in the same group on every visit.
date: 2026-09-08
lastUpdated: 2027-01-01
excerpt: Set up a test between two ranking recipes, keep each customer in one group, and read the result without fooling yourself.
authors:
  - nicholas
---

You have recommendations on the homepage and a second setup that might be better. To find out, you show each to half of your signed-in customers and compare what they buy. The comparison only works if a customer stays in the same half on every visit and every device, so a random choice per page load or a cookie won't do.

Cicerone can run this test for you. The nightly job writes a list for every customer under each setup, and the serve API decides which of the two a customer gets, based on a hash of their id.

If you only want to compare the [nightly table](/articles/a-nightly-table-next-to-your-orders/) with a plain bestsellers query, hash the `user_id` in your own app and you're done. Use what follows when you want to compare two Cicerone setups with each other.

## Prepare the table

Each setup in the test is called a variant, and the table gets a `variant` column that says which one a row belongs to. When both variants recommend the same product to the same customer, that pair appears twice, so the unique index from the nightly walkthrough has to change:

```ruby
class AddVariantToCiceroneRecommendations < ActiveRecord::Migration[7.1]
  def change
    add_column :cicerone_recommendations, :variant, :string
    remove_index :cicerone_recommendations, [:user_id, :item_id], unique: true
    add_index :cicerone_recommendations, [:user_id, :item_id, :variant], unique: true
  end
end
```

**Run this before you turn the experiment on.** Without the column, or with the old index, the job fails and leaves the previous table in place.

## Describe the two variants

```toml
[job]
models = ["als", "popular"]
top_k = 20

[experiment]
id = "homepage-v1"
enabled = true
primary_metric = "purchase"
attribution = "user"
log_exposures = true

[[experiment.variants]]
name = "control"
traffic = 0.5

[[experiment.variants]]
name = "blend"
traffic = 0.5
models = ["als", "collaborative", "popular"]
combiner = "blend"
```

A variant uses the `[job]` settings for anything it doesn't set, so `control` here is what you already run and `blend` adds LightFM. The job trains each model once and writes both lists. You can have one experiment at a time.

`traffic` is each variant's share of customers. If the shares add up to less than 1, the last variant gets the rest.

## Let serve choose the list

```http
GET /recommendations/alice
```

Send `[serve].auth_token` as a Bearer token. The response holds Alice's list for her variant, and names the variant and the experiment.

Your app has to call serve during the test. The SQL join from the nightly walkthrough would return the rows of both variants mixed together.

Serve combines the experiment's `id` with the customer's id, turns the result into a number between 0 and 1, and walks through the variants in the order you wrote them. The same inputs always give the same answer, on every server. Customers that Cicerone has never seen are split the same way and get the guest list of their variant.

The group stays the same while the list changes. Alice remains in `blend`, and each night's job gives her a new `blend` list.

## What you can change during a test

| You change | What happens |
| --- | --- |
| A variant's models or settings | Everyone stays in their group, and the lists change after the next job |
| `traffic`, or the order of the variants | Some customers switch groups |
| The experiment's `id` | Everyone is assigned again, which is how to start a new test |
| A variant's name | The group stays, but its list is missing until the next job, and serve uses another variant's list meanwhile |

If a purchase arrives during the day through [incremental events](/incremental-events/), only the customer's own variant is updated. Live LightFM updates are off while an experiment runs, so that both variants depend on the nightly job alone.

## Read the result

The Experiments page in the dashboard compares the variants. In this setup, `primary_metric = "purchase"` with `attribution = "user"` counts every purchase a customer makes, whether or not they looked at the recommendations. That is the outcome you care about, but it is noisy, so expect to wait for a clear answer. Three other settings look closer at the recommendations themselves:

| `attribution` | What counts |
| --- | --- |
| `recommended` | Purchases of products that were on the customer's list |
| `click` | Purchases after a click on a recommendation |
| `impression` | Purchases after the recommendation was shown |

The last two need your page to report what it showed, which is covered in [A fetch is not an impression](/articles/a-fetch-is-not-an-impression/).

Keep `log_exposures = true`. It records when each customer first got a list from the experiment, and the report then counts only what they did afterwards. Without it, the dashboard works out the groups from today's settings, so changing `traffic` halfway moves past purchases from one variant to the other. The log needs a database or a local output folder.

The dashboard shows a confidence interval for the difference between the variants. It is built to be checked every day, unlike an ordinary test that you may read only once. It is still an approximation, and a few customers with very large orders can mislead it.

## Ship the winner

When one variant is clearly better, click **Promote** and everyone gets its list. The button is refused while the result is undecided. It is also refused when the winning lists have a problem: too many fallback rows, one product taking too large a share, or too few different products. **Resume** brings the split back.

Promoting changes only what serve returns. To finish, copy the winning settings into `[job]` and turn the experiment off. Until the next job runs, serve then returns the `control` list.

With three or more variants, Cicerone can also test them two at a time and pick the next challenger itself, using Thompson sampling in the nightly run. That setup is described in [experiments](/experiments/), along with the limits for each check.

## When this is the wrong tool

- You want a different list for each request, for example by location or for visitors who aren't signed in.
- You need several overlapping tests, feature flags or holdout groups. Use GrowthBook, Statsig or similar.
- You have few orders. With a handful of purchases a day, a difference between two lists would take months to show.
