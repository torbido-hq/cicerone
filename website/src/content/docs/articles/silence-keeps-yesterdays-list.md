---
title: Silence keeps yesterday's list
description: A .NET worker that copies Cicerone's Kafka messages into SQL Server, for a storefront that can't reach Cicerone's database.
date: 2026-09-25
lastUpdated: 2027-01-01
excerpt: How to keep a recommendations table in SQL Server up to date from Kafka, and why a customer missing from tonight's messages keeps their old rows.
authors:
  - nicholas
---

You have a .NET storefront on SQL Server, and Cicerone's database is on another network. Cicerone can publish each customer's list to Kafka after it writes its own table, and a small worker can copy those lists into yours, so the homepage only ever runs a local `SELECT`.

If the shop can reach Cicerone's database, the [nightly table](/articles/a-nightly-table-next-to-your-orders/) setup is simpler: join the table and stop there. A copy has one trap that a join doesn't. The nightly job sends a message only for customers who have recommendations, so someone who dropped out tonight gets no message, and your copy still holds yesterday's list.

```text
job.run()
  │
  ├─ write the recommendations table
  └─ produce one Kafka message per user in that write
        │  key = user_id
        ▼
   .NET worker
        │  delete + insert that user, then commit the offset
        ▼
   SQL Server
        │
        └─ the page: SELECT … ORDER BY rank
```

## Turn publishing on

[Cicerone](https://cicerone.dev) publishes since 0.8. It needs the Kafka extra, `pip install 'cicerone-recommender[kafka]'`, and this section in the job's config:

```toml
[publish]
enabled = true
kind = "kafka"

[publish.options]
bootstrap_servers = "${KAFKA_BOOTSTRAP_SERVERS}"
topic = "cicerone.recommendations"
```

After a successful write, the job sends one message per customer. The Kafka key is the `user_id`, and the value looks like this:

```json
{
  "user_id": "alice",
  "message_id": "…",
  "recommendations": [
    {
      "user_id": "alice",
      "item_id": "sku-42",
      "rank": 1,
      "score": 0.91,
      "source": "popular"
    }
  ]
}
```

`message_id` is a hash of the user's list, so the same list gets the same id; store it and don't recompute it. The worker uses it to skip a message it has already applied.

`__cold_start__`, the shared list for guests, arrives as an ordinary message with that string as its `user_id`. Store it like the others.

## Which customers get a message

If you also run serve with [incremental events](/incremental-events/), it publishes too, and the two writers treat an empty list differently:

| Writer | Who gets a message | When `recommendations` is empty |
| --- | --- | --- |
| Nightly job | Every customer with rows in tonight's table | Never sent |
| Incremental events | Every customer whose rows were just replaced | Sent when the customer has no rows left, so delete theirs |

So an empty array means "delete this customer's rows", and no message means "nothing to say about this customer".

## The worker

The worker replaces one customer's rows in a transaction, records the `message_id` in the same transaction, and then commits the Kafka offset. If it crashes in between, Kafka delivers the message again, the id matches, and nothing is written twice.

Create both tables first. Two `nvarchar(128)` columns fit SQL Server's 900-byte limit for a clustered key, so check that limit before you widen them.

```sql
CREATE TABLE cicerone_recommendations (
    user_id nvarchar(128) NOT NULL,
    item_id nvarchar(128) NOT NULL,
    rank int NOT NULL,
    score float NOT NULL,
    source nvarchar(64) NOT NULL,
    CONSTRAINT pk_cicerone_recommendations PRIMARY KEY (user_id, item_id)
);

CREATE TABLE cicerone_recommendation_messages (
    user_id nvarchar(128) NOT NULL PRIMARY KEY,
    message_id char(64) NOT NULL
);
```

The code targets .NET 8 with the `Confluent.Kafka` and `Microsoft.Data.SqlClient` packages.

```csharp
using System.Text.Json;
using System.Text.Json.Serialization;
using Confluent.Kafka;
using Microsoft.Data.SqlClient;

var bootstrap = Environment.GetEnvironmentVariable("KAFKA_BOOTSTRAP_SERVERS")
    ?? throw new InvalidOperationException("KAFKA_BOOTSTRAP_SERVERS");
var topic = Environment.GetEnvironmentVariable("CICERONE_RECOMMENDATIONS_TOPIC")
    ?? "cicerone.recommendations";
var sql = Environment.GetEnvironmentVariable("STOREFRONT_SQL")
    ?? throw new InvalidOperationException("STOREFRONT_SQL");

using var consumer = new ConsumerBuilder<string, string>(new ConsumerConfig
{
    BootstrapServers = bootstrap,
    GroupId = "storefront-recommendations",
    AutoOffsetReset = AutoOffsetReset.Earliest,
    EnableAutoCommit = false,
}).Build();
consumer.Subscribe(topic);

using var cts = new CancellationTokenSource();
Console.CancelKeyPress += (_, e) => { e.Cancel = true; cts.Cancel(); };

while (!cts.IsCancellationRequested)
{
    try
    {
        var record = consumer.Consume(cts.Token);
        var problem = Validate(record.Message?.Value, out var message)
            ?? await ApplyAsync(sql, message!, cts.Token);
        if (problem is not null)
        {
            Console.Error.WriteLine($"park {record.TopicPartitionOffset}: {problem}");
        }
        consumer.Commit(record);
    }
    catch (OperationCanceledException)
    {
        break;
    }
}

consumer.Close();

// Returns why the message can't be applied, or null when it is fine.
static string? Validate(string? json, out RecommendationMessage? message)
{
    message = null;
    if (string.IsNullOrEmpty(json)) return "empty message";
    try
    {
        message = JsonSerializer.Deserialize<RecommendationMessage>(json);
    }
    catch (JsonException ex)
    {
        return ex.Message;
    }
    if (string.IsNullOrEmpty(message?.UserId) || string.IsNullOrEmpty(message.MessageId))
        return "missing user_id or message_id";
    if (message.Recommendations is null) return "missing recommendations";
    foreach (var row in message.Recommendations)
    {
        if (row is null || string.IsNullOrEmpty(row.ItemId) || string.IsNullOrEmpty(row.Source)
            || row.Rank is null || row.Score is null)
            return "incomplete recommendation row";
        if (row.Variant is not null) return "experiment rows need serve to pick a variant";
    }
    return null;
}

static async Task<string?> ApplyAsync(string sql, RecommendationMessage message, CancellationToken ct)
{
    await using var connection = new SqlConnection(sql);
    await connection.OpenAsync(ct);
    await using var tx = (SqlTransaction)await connection.BeginTransactionAsync(ct);
    try
    {
        await ApplyInTransactionAsync(connection, tx, message, ct);
        return null;
    }
    // Null, duplicate key or value too long: retrying can't help.
    catch (SqlException ex) when (ex.Number is 515 or 2601 or 2627 or 2628 or 8152)
    {
        await tx.RollbackAsync(ct);
        return $"{message.UserId}: SQL {ex.Number} {ex.Message}";
    }
}

static async Task ApplyInTransactionAsync(
    SqlConnection connection,
    SqlTransaction tx,
    RecommendationMessage message,
    CancellationToken ct)
{
    await using (var current = new SqlCommand(
        "SELECT message_id FROM cicerone_recommendation_messages WHERE user_id = @user_id",
        connection, tx))
    {
        current.Parameters.AddWithValue("@user_id", message.UserId);
        var applied = (string?)await current.ExecuteScalarAsync(ct);
        if (applied == message.MessageId)
        {
            await tx.CommitAsync(ct);
            return;
        }
    }

    await using (var delete = new SqlCommand(
        "DELETE FROM cicerone_recommendations WHERE user_id = @user_id",
        connection, tx))
    {
        delete.Parameters.AddWithValue("@user_id", message.UserId);
        await delete.ExecuteNonQueryAsync(ct);
    }

    foreach (var row in message.Recommendations)
    {
        await using var insert = new SqlCommand(
            """
            INSERT INTO cicerone_recommendations (user_id, item_id, rank, score, source)
            VALUES (@user_id, @item_id, @rank, @score, @source)
            """,
            connection, tx);
        insert.Parameters.AddWithValue("@user_id", message.UserId);
        insert.Parameters.AddWithValue("@item_id", row.ItemId);
        insert.Parameters.AddWithValue("@rank", row.Rank!.Value);
        insert.Parameters.AddWithValue("@score", row.Score!.Value);
        insert.Parameters.AddWithValue("@source", row.Source);
        await insert.ExecuteNonQueryAsync(ct);
    }

    await using (var mark = new SqlCommand(
        """
        MERGE cicerone_recommendation_messages AS t
        USING (SELECT @user_id AS user_id) AS s
        ON t.user_id = s.user_id
        WHEN MATCHED THEN UPDATE SET message_id = @message_id
        WHEN NOT MATCHED THEN INSERT (user_id, message_id) VALUES (@user_id, @message_id);
        """,
        connection, tx))
    {
        mark.Parameters.AddWithValue("@user_id", message.UserId);
        mark.Parameters.AddWithValue("@message_id", message.MessageId);
        await mark.ExecuteNonQueryAsync(ct);
    }

    await tx.CommitAsync(ct);
}

sealed record RecommendationMessage(
    [property: JsonPropertyName("user_id")] string UserId,
    [property: JsonPropertyName("message_id")] string MessageId,
    [property: JsonPropertyName("recommendations")] List<RecommendationRow> Recommendations);

sealed record RecommendationRow(
    [property: JsonPropertyName("user_id")] string UserId,
    [property: JsonPropertyName("item_id")] string ItemId,
    [property: JsonPropertyName("rank")] int? Rank,
    [property: JsonPropertyName("score")] double? Score,
    [property: JsonPropertyName("source")] string Source,
    [property: JsonPropertyName("variant")] string? Variant);
```

Messages that can never succeed are parked: the worker logs the reason, commits the offset and moves on. That covers malformed JSON, missing fields, values too long for a column and duplicate items. Any other SQL error, such as a deadlock or a lost connection, stops the process with the offset uncommitted, so run it under something that restarts it and it will read the same message again.

Use one consumer group for this table. Kafka keeps each customer on one partition, so the group sees that customer's messages in order.

### If you also run incremental events

The job and serve are then two producers, and by default neither can see the other's lock. An older nightly list could land after a newer live update and overwrite it. Give them a shared lock, in both configs:

```toml
[job.trigger]
lock_backend = "redis"
redis_url = "${CICERONE_LOCK_REDIS_URL}"
```

`lock_backend = "postgres"` works too. **Don't rewind the consumer group past messages it has already applied.** They carry no timestamp, so the worker would accept an old list as the newest one. The next nightly run repairs the customers it publishes.

## Read it from the page

```sql
SELECT m.message_id, r.item_id, r.rank, r.score, r.source
FROM cicerone_recommendation_messages AS m
LEFT JOIN cicerone_recommendations AS r ON r.user_id = m.user_id
WHERE m.user_id = @userId
ORDER BY r.rank;
```

The query reads the message id and the rows together, so the page never sees half an update:

- **No result:** no message ever arrived for this customer. Run the query again for `__cold_start__`.
- **One row with a null `item_id`:** the customer's list was cleared. Show nothing, or your own bestsellers.
- **Rows:** the last list that arrived. It may be older than last night's run if the customer has since dropped out.

Serve handles a customer without rows differently: it answers with the guest list, and if that is empty too, with another customer's list and `fallback: true`.

## When a publish fails

The table and the Kafka messages are written one after the other, so a broker problem can leave your copy behind Cicerone's table. The job still counts as successful and logs `Publish failed after successful write`. Alert on that line, because the job doesn't send those messages again; the next nightly run sends new ones. Incremental events log `Incremental publish failed after successful write` and retry about every 30 seconds for as long as the process runs.

Cicerone also skips publishing when a newer write has replaced the one it was about to send, and logs `Skipping publish: recommendations were superseded`. There is nothing to fix in that case.

## When this is the wrong tool

- The storefront can reach Cicerone's database. Join the table, and customers who drop out disappear in the same write.
- The storefront can call Cicerone over HTTP. `GET /recommendations/{user_id}` always reads the current table, and you have no copy to maintain.
- You run an `[experiment]`. Each message then holds the rows of every variant, and only [serve](/articles/the-same-customer-keeps-the-same-list/) knows which one a customer was assigned. The worker above parks those messages.
