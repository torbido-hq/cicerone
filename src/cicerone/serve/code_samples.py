"""OpenAPI ``x-codeSamples`` snippets for serve mode (ReDoc / exported schema)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

HEALTH_PATH = "/health"
RECOMMENDATIONS_PATH = "/recommendations/{user_id}"
RECOMMENDATIONS_BATCH_PATH = "/recommendations/batch"
ITEM_SCORES_PATH = "/item-scores"
RECOMMENDATIONS_PATH_PREFIX = RECOMMENDATIONS_PATH.rsplit("/", 1)[0] + "/"
EVENTS_PATH = "/events"
TRACK_PATH = "/track"

DEFAULT_SERVE_URL = "http://localhost:8000"
DEFAULT_USER_ID = "alice"
DEFAULT_LIMIT = 5
ENV_SERVE_URL = "CICERONE_SERVE_URL"
ENV_SERVE_TOKEN = "CICERONE_SERVE_TOKEN"
ENV_USER_ID = "CICERONE_USER_ID"

PYTHON_DETECT_PATH = Path(__file__).with_name("python_detect.sh")
PYTHON_DETECT = PYTHON_DETECT_PATH.read_text(encoding="utf-8")

_HEALTH_RUBY = f"""\
require "json"
require "net/http"
require "uri"

base = ENV.fetch("{ENV_SERVE_URL}", "{DEFAULT_SERVE_URL}").sub(%r{{/\\z}}, "")
uri = URI("#{{base}}{HEALTH_PATH}")
# {HEALTH_PATH} is unauthenticated (no {ENV_SERVE_TOKEN}).
response = Net::HTTP.get_response(uri)
abort("HTTP #{{response.code}}: #{{response.body}}") unless response.is_a?(Net::HTTPSuccess)
puts JSON.parse(response.body)
"""

_HEALTH_PYTHON = f"""\
import json
import os
from urllib.request import urlopen

base = os.environ.get("{ENV_SERVE_URL}", "{DEFAULT_SERVE_URL}").rstrip("/")
# {HEALTH_PATH} is unauthenticated (no {ENV_SERVE_TOKEN}).
print(json.load(urlopen(f"{{base}}{HEALTH_PATH}")))
"""

# Node 18+ (built-in fetch). Works in CommonJS and ESM.
_HEALTH_JAVASCRIPT = f"""\
const baseUrl = (process.env.{ENV_SERVE_URL} || "{DEFAULT_SERVE_URL}").replace(/\\/$/, "");

async function main() {{
  const response = await fetch(`${{baseUrl}}{HEALTH_PATH}`, {{
    headers: {{ Accept: "application/json" }},
  }});
  if (!response.ok) throw new Error(`${{response.status}} ${{await response.text()}}`);
  console.log(await response.json());
}}

main().catch((err) => {{
  console.error(err);
  process.exitCode = 1;
}});
"""

_HEALTH_SHELL = f"""\
# {HEALTH_PATH} is unauthenticated (no {ENV_SERVE_TOKEN}).
curl -fsS "${{{ENV_SERVE_URL}:-{DEFAULT_SERVE_URL}}}{HEALTH_PATH}" || exit 1
"""

_RECOMMENDATIONS_RUBY = f"""\
require "json"
require "net/http"
require "uri"

base = ENV.fetch("{ENV_SERVE_URL}", "{DEFAULT_SERVE_URL}").sub(%r{{/\\z}}, "")
token = ENV.fetch("{ENV_SERVE_TOKEN}")
user_id = ENV.fetch("{ENV_USER_ID}", "{DEFAULT_USER_ID}")

uri = URI("#{{base}}{RECOMMENDATIONS_PATH_PREFIX}#{{URI.encode_www_form_component(user_id)}}")
uri.query = URI.encode_www_form(limit: {DEFAULT_LIMIT})

req = Net::HTTP::Get.new(uri)
req["Accept"] = "application/json"
req["Authorization"] = "Bearer #{{token}}"

res = Net::HTTP.start(uri.hostname, uri.port, use_ssl: uri.scheme == "https") do |http|
  http.request(req)
end
abort("HTTP #{{res.code}}: #{{res.body}}") unless res.is_a?(Net::HTTPSuccess)

body = JSON.parse(res.body)
puts "user=#{{body['user_id']}} fallback=#{{body['fallback']}}"
body["items"].each {{ |row| puts "  ##{{row['rank']}} #{{row['item_id']}} score=#{{row['score']}}" }}
"""

_RECOMMENDATIONS_PYTHON = f"""\
import os
from cicerone.serve_client import ServeClient

client = ServeClient(
    os.environ.get("{ENV_SERVE_URL}", "{DEFAULT_SERVE_URL}"),
    token=os.environ["{ENV_SERVE_TOKEN}"],
)
body = client.recommendations(
    os.environ.get("{ENV_USER_ID}", "{DEFAULT_USER_ID}"),
    limit={DEFAULT_LIMIT},
)
print(body.user_id, body.fallback, body.generated_at, body.experiment_id, body.variant)
for row in body.items:
    print(f"  #{{row.rank}} {{row.item_id}} score={{row.score}}")
"""

# Node 18+ (built-in fetch). Works in CommonJS and ESM.
_RECOMMENDATIONS_JAVASCRIPT = f"""\
const baseUrl = (process.env.{ENV_SERVE_URL} || "{DEFAULT_SERVE_URL}").replace(/\\/$/, "");
const token = process.env.{ENV_SERVE_TOKEN};
if (!token) {{
  console.error("Set {ENV_SERVE_TOKEN} to a bearer token");
  process.exit(1);
}}
const userId = process.env.{ENV_USER_ID} || "{DEFAULT_USER_ID}";

async function main() {{
  const url = new URL(`${{baseUrl}}{RECOMMENDATIONS_PATH_PREFIX}${{encodeURIComponent(userId)}}`);
  url.searchParams.set("limit", "{DEFAULT_LIMIT}");

  const response = await fetch(url, {{
    headers: {{
      Accept: "application/json",
      Authorization: `Bearer ${{token}}`,
    }},
  }});
  if (!response.ok) throw new Error(`${{response.status}} ${{await response.text()}}`);
  const body = await response.json();
  console.log(body.user_id, body.fallback, body.generated_at, body.experiment_id, body.variant);
  for (const row of body.items) {{
    console.log(`  #${{row.rank}} ${{row.item_id}} score=${{row.score}}`);
  }}
}}

main().catch((err) => {{
  console.error(err);
  process.exitCode = 1;
}});
"""

_RECOMMENDATIONS_SHELL = f"""\
BASE_URL="${{{ENV_SERVE_URL}:-{DEFAULT_SERVE_URL}}}"
BASE_URL="${{BASE_URL%/}}"
TOKEN="${{{ENV_SERVE_TOKEN}:?set {ENV_SERVE_TOKEN}}}"
USER_ID="${{{ENV_USER_ID}:-{DEFAULT_USER_ID}}}"
{PYTHON_DETECT}if [ -z "$PYTHON" ]; then
  echo "python3 or python required to URL-encode USER_ID" >&2
  exit 1
fi
USER_ID_ENC="$(
  USER_ID="$USER_ID" "$PYTHON" -c \\
    'import os, urllib.parse; print(urllib.parse.quote(os.environ["USER_ID"], safe=""))'
)"
curl -fsS \\
  -H "Authorization: Bearer $TOKEN" \\
  "$BASE_URL{RECOMMENDATIONS_PATH_PREFIX}${{USER_ID_ENC}}?limit={DEFAULT_LIMIT}" || exit 1
"""

_EVENTS_RUBY = f"""\
require "json"
require "net/http"
require "uri"

base = ENV.fetch("{ENV_SERVE_URL}", "{DEFAULT_SERVE_URL}").sub(%r{{/\\z}}, "")
token = ENV.fetch("{ENV_SERVE_TOKEN}")
uri = URI("#{{base}}{EVENTS_PATH}")
body = {{
  "user_id" => ENV.fetch("{ENV_USER_ID}", "{DEFAULT_USER_ID}"),
  "item_id" => "ipa-001",
  "event_type" => "purchase",
  "quantity" => 1,
  "occurred_at" => "2026-08-19T12:00:00Z",
}}.to_json
req = Net::HTTP::Post.new(uri)
req["Authorization"] = "Bearer #{{token}}"
req["Content-Type"] = "application/json"
req["Accept"] = "application/json"
req.body = body
res = Net::HTTP.start(uri.hostname, uri.port, use_ssl: uri.scheme == "https") do |http|
  http.request(req)
end
abort("HTTP #{{res.code}}: #{{res.body}}") unless res.is_a?(Net::HTTPSuccess)
puts JSON.parse(res.body)
"""

_EVENTS_PYTHON = f"""\
import json
import os
from urllib.request import Request, urlopen

base = os.environ.get("{ENV_SERVE_URL}", "{DEFAULT_SERVE_URL}").rstrip("/")
token = os.environ["{ENV_SERVE_TOKEN}"]
payload = {{
    "user_id": os.environ.get("{ENV_USER_ID}", "{DEFAULT_USER_ID}"),
    "item_id": "ipa-001",
    "event_type": "purchase",
    "quantity": 1,
    "occurred_at": "2026-08-19T12:00:00Z",
}}
request = Request(
    f"{{base}}{EVENTS_PATH}",
    data=json.dumps(payload).encode(),
    headers={{
        "Authorization": f"Bearer {{token}}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }},
    method="POST",
)
print(json.load(urlopen(request)))
"""

_EVENTS_JAVASCRIPT = f"""\
const baseUrl = (process.env.{ENV_SERVE_URL} || "{DEFAULT_SERVE_URL}").replace(/\\/$/, "");
const token = process.env.{ENV_SERVE_TOKEN};
if (!token) {{
  console.error("Set {ENV_SERVE_TOKEN} to a bearer token");
  process.exit(1);
}}
const userId = process.env.{ENV_USER_ID} || "{DEFAULT_USER_ID}";

async function main() {{
  const response = await fetch(`${{baseUrl}}{EVENTS_PATH}`, {{
    method: "POST",
    headers: {{
      Accept: "application/json",
      Authorization: `Bearer ${{token}}`,
      "Content-Type": "application/json",
    }},
    body: JSON.stringify({{
      user_id: userId,
      item_id: "ipa-001",
      event_type: "purchase",
      quantity: 1,
      occurred_at: "2026-08-19T12:00:00Z",
    }}),
  }});
  if (!response.ok) throw new Error(`${{response.status}} ${{await response.text()}}`);
  console.log(await response.json());
}}

main().catch((err) => {{
  console.error(err);
  process.exitCode = 1;
}});
"""

_EVENTS_SHELL = f"""\
BASE_URL="${{{ENV_SERVE_URL}:-{DEFAULT_SERVE_URL}}}"
BASE_URL="${{BASE_URL%/}}"
TOKEN="${{{ENV_SERVE_TOKEN}:?set {ENV_SERVE_TOKEN}}}"
USER_ID="${{{ENV_USER_ID}:-{DEFAULT_USER_ID}}}"
{PYTHON_DETECT}if [ -n "$PYTHON" ]; then
  BODY="$(
    USER_ID="$USER_ID" "$PYTHON" -c \\
      'import json, os
print(json.dumps({{
    "user_id": os.environ["USER_ID"],
    "item_id": "ipa-001",
    "event_type": "purchase",
    "quantity": 1,
    "occurred_at": "2026-08-19T12:00:00Z",
}}))'
  )"
elif command -v jq >/dev/null 2>&1; then
  BODY="$(
    jq -n --arg user_id "$USER_ID" \\
      '{{user_id:$user_id,item_id:"ipa-001",event_type:"purchase",quantity:1,occurred_at:"2026-08-19T12:00:00Z"}}'
  )"
else
  echo "python3, python, or jq required to JSON-encode USER_ID" >&2
  exit 1
fi
curl -fsS -X POST \\
  -H "Authorization: Bearer $TOKEN" \\
  -H "Content-Type: application/json" \\
  -d "$BODY" \\
  "$BASE_URL{EVENTS_PATH}" || exit 1
"""

HEALTH_CODE_SAMPLES: list[dict[str, str]] = [
    {"lang": "Ruby", "label": "Net::HTTP", "source": _HEALTH_RUBY},
    {"lang": "Python", "label": "urllib", "source": _HEALTH_PYTHON},
    {"lang": "JavaScript", "label": "fetch", "source": _HEALTH_JAVASCRIPT},
    {"lang": "Shell", "label": "curl", "source": _HEALTH_SHELL},
]

RECOMMENDATIONS_CODE_SAMPLES: list[dict[str, str]] = [
    {"lang": "Ruby", "label": "Net::HTTP", "source": _RECOMMENDATIONS_RUBY},
    {"lang": "Python", "label": "ServeClient", "source": _RECOMMENDATIONS_PYTHON},
    {"lang": "JavaScript", "label": "fetch", "source": _RECOMMENDATIONS_JAVASCRIPT},
    {"lang": "Shell", "label": "curl", "source": _RECOMMENDATIONS_SHELL},
]

EVENTS_CODE_SAMPLES: list[dict[str, str]] = [
    {"lang": "Ruby", "label": "Net::HTTP", "source": _EVENTS_RUBY},
    {"lang": "Python", "label": "urllib", "source": _EVENTS_PYTHON},
    {"lang": "JavaScript", "label": "fetch", "source": _EVENTS_JAVASCRIPT},
    {"lang": "Shell", "label": "curl", "source": _EVENTS_SHELL},
]

_TRACK_RUBY = _EVENTS_RUBY.replace(EVENTS_PATH, TRACK_PATH).replace(
    '"event_type" => "purchase",\n  "quantity" => 1,',
    '"kind" => "impression",\n  "rank" => 1,\n  "surface" => "recommendations",',
)
_TRACK_PYTHON = _EVENTS_PYTHON.replace(EVENTS_PATH, TRACK_PATH).replace(
    '"event_type": "purchase",\n    "quantity": 1,',
    '"kind": "impression",\n    "rank": 1,\n    "surface": "recommendations",',
)
_TRACK_JAVASCRIPT = _EVENTS_JAVASCRIPT.replace(EVENTS_PATH, TRACK_PATH).replace(
    'event_type: "purchase",\n      quantity: 1,',
    'kind: "impression",\n      rank: 1,\n      surface: "recommendations",',
)
_TRACK_SHELL = (
    _EVENTS_SHELL.replace(EVENTS_PATH, TRACK_PATH)
    .replace(
        '"event_type": "purchase",\n    "quantity": 1,',
        '"kind": "impression", "rank": 1, "surface": "recommendations",',
    )
    .replace('event_type:"purchase",quantity:1', 'kind:"impression",rank:1,surface:"recommendations"')
)

_ITEM_SCORES_PYTHON = f"""\
import os
from cicerone.serve_client import ServeClient

client = ServeClient(
    os.environ.get("{ENV_SERVE_URL}", "{DEFAULT_SERVE_URL}"),
    token=os.environ["{ENV_SERVE_TOKEN}"],
)
body = client.item_scores(limit=100)
for row in body.items:
    print(row.item_id, row.popular_score, row.latest_score, row.n_users)
print("next_cursor", body.next_cursor)
"""

_ITEM_SCORES_SHELL = f"""\
curl -fsS -H "Authorization: Bearer ${{{ENV_SERVE_TOKEN}:?set {ENV_SERVE_TOKEN}}}" \\
  "${{{ENV_SERVE_URL}:-{DEFAULT_SERVE_URL}}}{ITEM_SCORES_PATH}?limit=100" || exit 1
"""

_RECOMMENDATIONS_BATCH_PYTHON = f"""\
import os
from cicerone.serve_client import ServeClient

client = ServeClient(
    os.environ.get("{ENV_SERVE_URL}", "{DEFAULT_SERVE_URL}"),
    token=os.environ["{ENV_SERVE_TOKEN}"],
)
body = client.recommendations_batch([os.environ.get("{ENV_USER_ID}", "{DEFAULT_USER_ID}")], limit=5)
for user in body.users:
    print(user.user_id, user.fallback, [row.item_id for row in user.items])
"""

_RECOMMENDATIONS_BATCH_SHELL = f"""\
BASE_URL="${{{ENV_SERVE_URL}:-{DEFAULT_SERVE_URL}}}"
BASE_URL="${{BASE_URL%/}}"
TOKEN="${{{ENV_SERVE_TOKEN}:?set {ENV_SERVE_TOKEN}}}"
USER_ID="${{{ENV_USER_ID}:-{DEFAULT_USER_ID}}}"
{PYTHON_DETECT}if [ -n "$PYTHON" ]; then
  BODY="$(
    USER_ID="$USER_ID" "$PYTHON" -c \\
      'import json, os
print(json.dumps({{
    "user_ids": [os.environ["USER_ID"]],
    "limit": 5,
}}))'
  )"
elif command -v jq >/dev/null 2>&1; then
  BODY="$(
    jq -n --arg user_id "$USER_ID" \\
      '{{user_ids:[$user_id],limit:5}}'
  )"
else
  echo "python3, python, or jq required to JSON-encode USER_ID" >&2
  exit 1
fi
curl -fsS -X POST \\
  -H "Authorization: Bearer $TOKEN" \\
  -H "Content-Type: application/json" \\
  -d "$BODY" \\
  "$BASE_URL{RECOMMENDATIONS_BATCH_PATH}" || exit 1
"""

RECOMMENDATIONS_BATCH_CODE_SAMPLES: list[dict[str, str]] = [
    {"lang": "Python", "label": "ServeClient", "source": _RECOMMENDATIONS_BATCH_PYTHON},
    {"lang": "Shell", "label": "curl", "source": _RECOMMENDATIONS_BATCH_SHELL},
]


ITEM_SCORES_CODE_SAMPLES: list[dict[str, str]] = [
    {"lang": "Python", "label": "ServeClient", "source": _ITEM_SCORES_PYTHON},
    {"lang": "Shell", "label": "curl", "source": _ITEM_SCORES_SHELL},
]


TRACK_CODE_SAMPLES: list[dict[str, str]] = [
    {"lang": "Ruby", "label": "Net::HTTP", "source": _TRACK_RUBY},
    {"lang": "Python", "label": "urllib", "source": _TRACK_PYTHON},
    {"lang": "JavaScript", "label": "fetch", "source": _TRACK_JAVASCRIPT},
    {"lang": "Shell", "label": "curl", "source": _TRACK_SHELL},
]


def _extend_code_samples(operation: dict[str, Any], samples: list[dict[str, str]]) -> None:
    existing = operation.get("x-codeSamples")
    if not isinstance(existing, list):
        existing = []
    operation["x-codeSamples"] = [*existing, *samples]


def attach_code_samples(schema: dict[str, Any]) -> None:
    """Attach ReDoc ``x-codeSamples`` to serve operations (mutates ``schema``)."""
    paths = schema.get("paths")
    if not isinstance(paths, dict):
        return
    health = paths.get(HEALTH_PATH, {}).get("get")
    if isinstance(health, dict):
        _extend_code_samples(health, HEALTH_CODE_SAMPLES)
    recommendations = paths.get(RECOMMENDATIONS_PATH, {}).get("get")
    if isinstance(recommendations, dict):
        _extend_code_samples(recommendations, RECOMMENDATIONS_CODE_SAMPLES)
    batch = paths.get(RECOMMENDATIONS_BATCH_PATH, {}).get("post")
    if isinstance(batch, dict):
        _extend_code_samples(batch, RECOMMENDATIONS_BATCH_CODE_SAMPLES)
    events = paths.get(EVENTS_PATH, {}).get("post")
    if isinstance(events, dict):
        _extend_code_samples(events, EVENTS_CODE_SAMPLES)
    track = paths.get(TRACK_PATH, {}).get("post")
    if isinstance(track, dict):
        _extend_code_samples(track, TRACK_CODE_SAMPLES)
    item_scores = paths.get(ITEM_SCORES_PATH, {}).get("get")
    if isinstance(item_scores, dict):
        _extend_code_samples(item_scores, ITEM_SCORES_CODE_SAMPLES)
