# API Reference

Interactive docs are served at `/docs` (Swagger) and `/redoc` while the gateway is
running. This page is the narrative version, including the things a schema can't tell you.

## Authentication

Two credentials, two audiences:

| Surface | Header | Credential |
|---|---|---|
| `/v1/*` — client routes | `Authorization: Bearer <api-key>`, or `x-api-key: <api-key>` | A key from `localgate keys create` |
| `/admin/*` — admin routes | `X-Admin-Key: <admin-key>` | `LOCALGATE_ADMIN_KEY` |

`/health`, `/health/live` and `/metrics` are deliberately open: a readiness probe that
required a key would be useless to a load balancer, and Prometheus has no good way to
hold a bearer token per target. None of them expose prompts or key material.

## Errors

Every error — including validation failures and rate limits — comes back in the OpenAI
envelope, so the OpenAI SDK can parse it. Only [`/v1/messages`](#post-v1messages) and
[`/v1/messages/count_tokens`](#post-v1messagescount_tokens) use Anthropic's:

```json
{
  "error": {
    "message": "Could not reach the inference backend at http://localhost:11434. Is Ollama running? Start it with `ollama serve`.",
    "type": "backend_error",
    "code": null
  }
}
```

| Status | `type` | Means |
|---|---|---|
| 400 | `invalid_request_error` | A malformed request the gateway could still parse |
| 401 | `authentication_error` | Missing, invalid, or revoked key |
| 403 | `permission_error` | The key may not use that model (`model_not_allowed`) or network (`network_not_allowed`) |
| 404 | `not_found_error` | The requested resource (model, conversation session, or API key) does not exist |
| 422 | `invalid_request_error` | The body failed schema validation (`validation_failed`) |
| 429 | `rate_limit_error` | The calling key exceeded its per-minute limit (`rate_limit_exceeded`) or token quota (`quota_exceeded`). Sends `Retry-After` |
| 501 | `not_implemented_error` | The feature is not installed on the server (for example, voice routes without `localgate[voice]`) |
| 502 | `backend_error` | The inference backend was unreachable or failed |
| 503 | `service_unavailable` | The inference queue is full (`queue_full`), waited past its timeout (`queue_timeout`), or the key hit its concurrency cap (`key_busy`). Sends `Retry-After`. `/health` also returns 503 when a hard dependency is down |

`Retry-After` is always a whole number of seconds, at least `1`.

---

## `POST /v1/chat/completions`

The main endpoint. OpenAI-compatible, streaming and non-streaming.

**Headers**

| Header | Required | Purpose |
|---|---|---|
| `Authorization: Bearer <key>` | yes | |
| `X-Session-ID: <id>` | no | Groups requests into one conversation for memory. **Generated per-request if omitted**, which means memory does nothing — an easy thing to trip over. |

**Body** — the OpenAI schema. `messages` is required and must be non-empty. **Fields
localgate doesn't know about are forwarded to the backend verbatim**, so backend-specific
sampling knobs (`top_k`, `repeat_penalty`, `min_p`, …) keep working: a gateway that
dropped them would quietly change your results.

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer lg_..." \
  -H "X-Session-ID: conversation-1" \
  -d '{"model":"llama3","messages":[{"role":"user","content":"Hello"}],"temperature":0.7}'
```

**Streaming** (`"stream": true`) returns Server-Sent Events, terminated by `data: [DONE]`.

A backend failure *mid-stream* cannot become a 502 — the 200 and its headers are already
on the wire. It is reported inside the stream instead, in the same error envelope, and
the stream still terminates with `[DONE]` so the client is never left hanging:

```
data: {"error": {"message": "Could not reach the inference backend...", "type": "backend_error"}}
data: [DONE]
```

**Token accounting.** Usage and quotas use the backend's own `usage` block, which was
counted with the model's real tokenizer over the full augmented prompt. For streams,
localgate asks an OpenAI-compatible backend for it (`stream_options.include_usage`). The
extra chunk with the counts only reaches clients that asked for it themselves.

If a backend reports no counts, or a stream is cut off before the end, localgate uses
tiktoken's `cl100k_base` approximation — consistent, but not byte-exact for a Llama or
Qwen tokenizer.

---

## `POST /v1/completions`

The legacy text-completion endpoint. Most local backends have dropped it, so localgate
implements it by translating the prompt into a single user message, forwarding it to the
chat route, and translating the answer back. That keeps older clients and LangChain's
non-chat `OpenAI` LLM working against any backend.

```bash
curl http://localhost:8000/v1/completions \
  -H "Authorization: Bearer lg_..." \
  -d '{"model": "llama3", "prompt": "Once upon a time"}'
```

With `"stream": true` it returns `text_completion` chunks as Server-Sent Events, terminated by
`data: [DONE]`. Backend failures and token accounting work as for a streamed chat.

`prompt` can also be a list of strings. Each prompt gets its own request to the backend and its
own entry in `choices`, whose `index` is the prompt's position in the list. `usage` is the total
of all prompts, and `max_tokens` applies to each reply. The prompts run one after another, so a
list never uses more than one of the key's simultaneous requests, and it takes as long as sending
them in turn. If one of them fails, the whole request fails, and the prompts that were finished
still count towards the key's usage. The list counts as one request for the rate limit.

`prompt` can also be token ids, as OpenAI's API takes them: a list of ids is one prompt, and a list of
lists is several prompts. As for embeddings, they are read as `cl100k_base` and decoded to text for
the backend. An id that doesn't exist in `cl100k_base` gives a 400. Ids from another tokenizer
decode to the wrong text without an error, so send plain text if your client uses one.

An empty list gives a 400, and so does `"stream": true` with more than one prompt.
If `n` or `best_of` exceeds 1, `echo` is true, `logprobs` is any number (including 0),
or `suffix` is a non-empty string, the endpoint returns HTTP 400 before calling the backend.
The error names the field and has code `unsupported_parameter`.

Clients can omit these fields or send `null` for any of them. The endpoint also accepts
`"n": 1`, `"echo": false`, `"best_of": 1`, and `"suffix": ""`. It strips these defaults
before forwarding the request.

---

## `POST /v1/responses`

OpenAI's Responses API, for tools that only speak that. localgate turns the request into a chat
request and the answer back, so the key's limits, failover, the cache, usage and memory
(`X-Session-ID`) work as for `POST /v1/chat/completions`.

```bash
curl http://localhost:8000/v1/responses \
  -H "Authorization: Bearer lg_..." \
  -H "Content-Type: application/json" \
  -d '{"model": "llama3", "instructions": "Answer in one sentence.", "input": "Why is the sky blue?"}'
```

| Field | Notes |
|---|---|
| `model` | As for chat, aliases included |
| `input` | Required. A string, or a list of messages with the role `user`, `assistant`, `system` or `developer`. The content of a message is a string or a list of `input_text` and `output_text` parts, so the `output` of an earlier reply can be sent back as it is |
| `instructions` | Sent as the first system message |
| `max_output_tokens` | The key's own `max_tokens` cap still applies |
| `temperature` | `0` to `2` |
| `top_p` | Greater than `0`, up to `1`, as for chat |
| `text` | Plain text format only: `{"format":{"type":"text"}}` |
| `stream` | `true` sends the reply as events while it is generated |

The reply is a `response` object. Its text is in `output[0].content[0].text`, which the OpenAI SDK
gives as `response.output_text`. If the token limit cut the text off, `status` is `incomplete` and
`incomplete_details.reason` is `max_output_tokens`.

With `"stream": true` the reply arrives as Server-Sent Events with the names OpenAI's API uses, such
as `response.created` and `response.output_text.delta`. The last event is `response.completed`,
`response.incomplete` or, when the backend fails midway, `response.failed`, and carries the whole
`response` object. There is no `data: [DONE]` after it.

Only text is supported so far. Any other field, such as `tools` or `previous_response_id`, gives a 400 with the code `unsupported_parameter` that names it, and so does
an image, a file or a tool call in `input`. Fields that are `null`, `false` or empty count as not
sent. Default values that change nothing are accepted too: `"truncation": "disabled"`,
`"tool_choice": "auto"` or `"none"`, `"parallel_tool_calls": true`, and `"service_tier": "auto"`.
`metadata`, `user`, `prompt_cache_key`, and `safety_identifier` are ignored (with `metadata` echoed
back in the response). Replies can't be fetched again later, so `"store": true` is refused too.

---

## `POST /v1/messages`

Anthropic's Messages API, for tools that only speak that. As on `/v1/responses`, the request is
answered as a chat, so the key's limits, failover, the cache, usage and memory (`X-Session-ID`) work
as for `POST /v1/chat/completions`.

```python
import anthropic

client = anthropic.Anthropic(base_url="http://localhost:8000", api_key="lg_...")  # without /v1
message = client.messages.create(
    model="llama3",
    max_tokens=200,
    system="Answer in one sentence.",
    messages=[{"role": "user", "content": "Why is the sky blue?"}],
)
print(message.content[0].text)
```

| Field | Notes |
|---|---|
| `model` | As for chat, aliases included |
| `messages` | Required. The roles are `user` and `assistant`. The content is a string or a list of `text` blocks, which are joined with an empty line between them, and of `tool_use` (assistant) and `tool_result` (user) blocks |
| `system` | A string or a list of `text` blocks, sent as the first system message |
| `max_tokens` | Optional here. The key's own `max_tokens` cap still applies |
| `temperature` | `0` to `2` |
| `top_p` | Above `0`, up to `1` |
| `top_k` | `1` or more |
| `stop_sequences` | List of strings where generation stops. An empty list counts as not sent, an empty string gives a `422` |
| `stream` | `true` sends the reply as events while it is generated |
| `tools` | Tools that the client runs, with `name`, `input_schema` and optionally `description` and `strict` |
| `tool_choice` | `auto`, `any`, `tool` or `none`, also with `disable_parallel_tool_use`. Whether the model then has to call a tool is up to the backend: Ollama ignores everything but `none` |

The reply is a `message` object. `stop_reason` is `max_tokens` if the token limit cut the reply off,
`tool_use` if the model called a tool, otherwise `end_turn` (including when a stop sequence ended
the text, because local backends don't say which one matched). `usage` has `input_tokens` and
`output_tokens`; the two counts for Anthropic's prompt cache are always `0`.

With `"stream": true` the reply arrives as Server-Sent Events with the names and the order of
Anthropic's API, from `message_start` to `message_stop`. The `input_tokens` in `message_start` are
localgate's own count; `message_delta`, near the end, has the backend's. When the backend fails
midway, the last event is `error`, and there is no `message_stop`.

A model can call a tool with arguments that aren't a JSON object. That is an `api_error` with the
status 502, or the last event of a stream. A call that the token limit cut off is left out of the
reply; a stream has already sent its beginning.

Any other field, such as `thinking`, gives a 400 that names it, and so does an image in
`messages` or a tool that Anthropic's servers run, such as `web_search_20250305`. Fields
that are `null`, `false`, empty or `{"type": "disabled"}` count as not sent. `metadata` and
`cache_control` are ignored.

Errors have the statuses of the [table above](#errors) and Anthropic's shape:

```json
{"type": "error", "error": {"type": "not_found_error", "message": "..."}}
```

`backend_error` is `api_error` here, and `service_unavailable` is `overloaded_error`. There is no `code`.

---

## `POST /v1/messages/count_tokens`

Counts the input tokens of a message without running the model, for example to check if a text still
fits. It takes the fields of [`POST /v1/messages`](#post-v1messages), and refuses the same ones.

```python
count = client.messages.count_tokens(
    model="llama3", messages=[{"role": "user", "content": "Hello"}]
)
print(count.input_tokens)
```

```json
{"input_tokens": 1}
```

The number is an estimate: it is localgate's own count, the same as in `message_start`, and each
model splits text a little differently. Leave some room when you compare it with a model's limit.
The tools and the calls in `messages` are in it. Text that memory would add with `X-Session-ID` is not in it.

The request counts towards the key's requests per minute, but adds no tokens to its usage. A key that
may not use the model, or has used up its token quota, is refused as on `/v1/messages`.

---

## `POST /v1/embeddings`

Embeds text with the configured embedding model. Billed against the calling key like any
other request — embeddings consume backend capacity, and leaving them out would let a
client embed without limit while the usage dashboard under-reported the load.

```bash
curl http://localhost:8000/v1/embeddings \
  -H "Authorization: Bearer lg_..." \
  -d '{"input": ["hello", "world"]}'
```

`input` can be a string, a list of strings, a list of token ids (one text), or a list of token
id lists (several texts). Clients such as LangChain's `OpenAIEmbeddings` send token ids by
default. They are read as `cl100k_base`, the tokenizer of OpenAI's embedding models, and decoded
to text for the backend. An id that doesn't exist in `cl100k_base` gives a 400. Ids from another
tokenizer decode to the wrong text without an error, so send plain text if your client uses one.

`dimensions` asks for shorter vectors. It is passed on to the backend. If the vectors come back in
another size, because the model or the backend can't provide the one asked for, the answer is a 400
that names the size the model returned. Shorter vectors are only useful with a model trained for
them, such as `nomic-embed-text` v1.5; Ollama may also shorten those of other models.

`encoding_format` is `float` (the default, a list of numbers) or `base64`. With `base64`, each
`embedding` is a base64 string of little-endian 32-bit floats, as in OpenAI's API.

---

## `POST /v1/audio/speech`

Synthesizes speech locally with Piper. Needs `pip install 'localgate[voice]'` (or a `piper`
executable on `PATH` with voice files in `LOCALGATE_VOICE_DIR`) and `LOCALGATE_VOICE_ENABLED=true`
(the default; see [Voice configuration](configuration.md#voice)). Without it, the route returns
`501` (`voice_not_installed` or `voice_disabled`). Everything runs locally and audio is never
stored.

```bash
curl http://localhost:8000/v1/audio/speech \
  -H "Authorization: Bearer lg_..." \
  -H "Content-Type: application/json" \
  -d '{"input": "Hello from localgate.", "voice": "en_US-lessac-medium"}' \
  --output hello.wav
```

| Field | Notes |
|---|---|
| `input` | Required. 1 to 5,000 characters |
| `voice` | Optional Piper voice name (for example `en_US-lessac-medium`). OpenAI voice names without a hyphen (such as `alloy`) fall back to `LOCALGATE_VOICE_TTS_VOICE` |
| `model` | Optional. Accepted for OpenAI SDK compatibility |
| `response_format` | Optional. Only `wav` is supported; any other value returns `400` (`unsupported_format`) |
| `speed` | Optional. Speech speed from `0.25` to `4.0` (default `1.0`, the voice's own speed); values outside that range return `422` |

Returns `audio/wav` bytes with `Cache-Control: no-store`. If the requested voice is not installed
and `LOCALGATE_VOICE_AUTO_DOWNLOAD=true`, Piper downloads it on first use.

## `POST /v1/audio/transcriptions`

Transcribes audio locally with faster-whisper. Needs `pip install 'localgate[voice]'` (which
includes `faster-whisper`, PyAV, and `python-multipart` for multipart uploads) and
`LOCALGATE_VOICE_ENABLED=true`. Returns `501` if speech recognition is not installed or voice is
disabled. Audio is decoded with PyAV (WAV, MP3, WebM/Opus, MP4/AAC, and other common formats) and
is never stored.

Send either a `multipart/form-data` upload or raw audio bytes as the request body (at most 25 MB;
larger uploads return `400` with `file_too_large`).

```bash
curl http://localhost:8000/v1/audio/transcriptions \
  -H "Authorization: Bearer lg_..." \
  -F "file=@hello.wav" \
  -F "language=en"
```

| Field / query parameter | Notes |
|---|---|
| `file` | Required in multipart uploads (omit when sending raw audio bytes in the body) |
| `language` | Optional ISO language code (multipart field, or `?language=` with a raw body) |
| `response_format` | Optional: `json` (default) or `text` (multipart field, or `?response_format=` with a raw body). Any other value returns `400` (`unsupported_format`) |

By default returns JSON:

```json
{
  "text": "Hello from localgate.",
  "language": "en",
  "duration": 1.84
}
```

With `response_format=text`, returns the transcript as `text/plain`.

## `GET /v1/audio/voices`

Reports the server's voice configuration, whether TTS and STT are available, and which Piper voices
are already installed locally. Requires a client API key (`Authorization: Bearer`) and takes no
parameters.

```bash
curl http://localhost:8000/v1/audio/voices \
  -H "Authorization: Bearer lg_..."
```

```json
{
  "enabled": true,
  "tts_engine": "python",
  "stt_available": true,
  "default_voice": "en_US-lessac-medium",
  "installed": ["en_US-lessac-medium"],
  "stt_model": "base"
}
```

`tts_engine` is `"python"` (the `piper-tts` package), `"executable"` (a `piper` binary on `PATH`),
or `null` when neither is available.

---

## `GET /v1/models`

Lists the backend's models **plus any configured aliases**, so a caller passing
`model: "fast"` can see that it's a name they're allowed to use.

## `GET /v1/models/{model}`

Returns the same model object as the list for an exact ID or alias, including
names with slashes such as `org/model`. Use the same API key as for the list.
An unknown model and one hidden from that key both return `404` with error code
`model_not_found`.

---

## `GET /v1/usage`

The calling key's own usage and limits — no admin key is needed. `localgate whoami` uses
this route. It takes no parameters and needs a client API key (`Authorization: Bearer`).

The response contains the key's totals from the usage records, its name and its limits
(the same fields an admin sees for the key), plus `tokens_this_period`: the tokens counted
since the start of the current quota period (`quota_period` is `day` or `month`).

```json
{
  "api_key_id": "ebb1d90c-d98c-4497-99a4-9b99b7f069e4",
  "request_count": 6,
  "prompt_tokens": 82,
  "completion_tokens": 29,
  "total_tokens": 111,
  "avg_latency_ms": 0.0,
  "name": "my-app",
  "limits": {
    "allowed_models": null,
    "max_tokens": null,
    "token_quota": null,
    "quota_period": "month",
    "expires_at": null,
    "max_concurrent": null,
    "store_conversations": true,
    "network_access": "both",
    "rate_limit_per_min": 60
  },
  "tokens_this_period": 111
}
```

An invalid or revoked key returns the usual `401` error (`authentication_error`).

---

## `GET /v1/conversations`

The calling key's sessions, most recently active first. Returns up to 50 sessions by
default. Set `?limit=` to a value from 1 to 500 to change the number of sessions;
use `?offset=` (a nonnegative integer, default 0) to skip earlier sessions. Tied
activity times are ordered by session ID.

## `GET /v1/conversations/{session_id}`

The newest 200 messages in the session by default, plus its rolling summary and
memory-chunk count. Use `?limit=` to request 1 to 1000 messages and `?offset=` (a
nonnegative integer, default 0) to skip the newest `offset` messages and read older
pages. The messages in each response are ordered oldest first, with message ID
breaking timestamp ties so pages never repeat or skip entries. An offset past the
last message returns an empty `messages` list.

```json
{
  "session_id": "conversation-1",
  "messages": [{"role": "user", "content": "...", "created_at": "..."}],
  "summary": "The user is Ana, prefers Postgres...",
  "memory_chunks": 14
}
```

A session belonging to a *different* key returns **404, not 403**. 403 would confirm the
session exists, letting a caller enumerate other keys' session ids by probing. Someone
else's session and a session that never existed look identical from the outside.

## `DELETE /v1/conversations/{session_id}`

Deletes one of the calling key's sessions for good: its messages, summaries and memory
chunks, all of them or none. Later chats with the same `X-Session-ID` start empty.

```json
{"session_id": "conversation-1", "deleted": true}
```

Usage records stay, because quotas are counted from them. Another key's session returns the
same `404` as one that doesn't exist. Wait for a running reply to finish before you delete:
a turn is stored right after its reply ends, so it would start the conversation again.

---

## `POST /admin/keys`

Creates a key. By default an encrypted copy is also stored so an admin can reveal it again
via `POST /admin/keys/{id}/reveal` or the dashboard while
`LOCALGATE_API_KEY_REVEAL_ENABLED=true` and the admin key is unchanged. When reveal is
disabled or the default admin key is still in use, only a hash is stored and it cannot be
shown again.

```bash
curl -X POST http://localhost:8000/admin/keys \
  -H "X-Admin-Key: $ADMIN_KEY" \
  -d '{"name": "my-app", "rate_limit_per_min": 120}'
```

```json
{
  "id": "04e42b62-...",
  "name": "my-app",
  "api_key": "lg_9f3a...",
  "key_prefix": "lg_9f3a2b1",
  "rate_limit_per_min": 120,
  "revoked": false
}
```

`key_prefix` is kept in plaintext so a key can be identified in a listing — without it
there is no way to tell which row corresponds to the key in your hand.

In addition to `name` (required) and `rate_limit_per_min` (defaults to the server's
configured default), `POST /admin/keys` accepts these optional limits (see
[Sharing your GPU](sharing.md) for how they behave):

| Field | Type | Default |
|---|---|---|
| `allowed_models` | `list[str] \| null` | `null` (any model; empty list treated as `null`) |
| `max_tokens` | `int \| null` (`>= 1`) | `null` (no cap) |
| `token_quota` | `int \| null` (`>= 1`) | `null` (no quota) |
| `quota_period` | `"day" \| "month" \| null` | `"month"` |
| `expires_at` | `datetime \| null` (must be in the future on create) | `null` (does not expire) |
| `max_concurrent` | `int \| null` (`>= 1`) | `null` (no per-key cap) |
| `store_conversations` | `bool \| null` | `true` |
| `network_access` | `"local" \| "internet" \| "both" \| null` | `"both"` |

## `GET /admin/keys` · `GET /admin/keys/{id}`

Lists keys. Never includes secret material.

## `PATCH /admin/keys/{id}`

Changes a key's `name` (1 to 100 characters), `rate_limit_per_min`, and any of the optional limit
fields listed under `POST /admin/keys` without reissuing it. Only the fields sent are updated.
Setting an optional field to `null` clears the limit (or resets `quota_period`,
`store_conversations`, and `network_access` to their defaults); `name` and `rate_limit_per_min`
cannot be `null`.

```bash
curl -X PATCH http://localhost:8000/admin/keys/04e42b62-... \
  -H "X-Admin-Key: $ADMIN_KEY" -d '{"name": "ci-runner", "rate_limit_per_min": 10}'
```

## `DELETE /admin/keys/{id}`

Revokes a key. This sets a flag — it does not delete the row, because usage records
reference it and deleting it would silently rewrite the history your dashboard reports.

---

## `GET /admin/usage`

Everything the dashboard needs in one round trip: totals, per-key, per-model, and daily
buckets. `?days=N` sets the window for the daily series (default 14).

Per-key breakdown uses an outer join, so **keys with zero requests still appear** — that
is exactly the key you're looking for when auditing.

## `GET /admin/usage/{api_key_id}`

Totals for one key: request count, prompt/completion tokens, average latency.

---

## `GET /admin/audit`

The latest admin actions, newest first: key creation, updates and revocation, sign-ins and
other operator changes. It needs an admin key (`X-Admin-Key`) or a signed-in dashboard
session.

| Query parameter | Default | Limits |
|---|---|---|
| `limit` | `100` | 1 to 500 entries |
| `offset` | `0` | 0 or more entries to skip |

Each entry has:

- `at` — when it happened, UTC;
- `actor` — `admin-key`, the signed-in account's email, or `cli`;
- `action` — for example `key.created`, `key.updated`, `key.revoked`, `key.revealed`;
- `target` — the affected object's id, when there is one;
- `details` — action-specific data, or `null`;
- `ip` — the caller's address, or `null` for actions from the terminal.

```json
[
  {
    "at": "2026-12-30T05:10:14.619175",
    "actor": "admin-key",
    "action": "key.created",
    "target": "acedc030-4c6b-4572-b874-4eb0d413852d",
    "details": {
      "name": "from-curl",
      "limits": {"name": "from-curl", "rate_limit_per_min": 120}
    },
    "ip": "127.0.0.1"
  }
]
```

The dashboard's audit page reads this route with `?limit=200`.

---

## `GET /admin/config` · `PUT /admin/config/database-url`

Reports the running configuration, with database credentials redacted. The `PUT` proves
a connection works *before* persisting it — see [Database Setup](database-setup.md).
The database is not swapped live; a restart is required, and the response says so.

---

## `GET /admin/export`

Every row localgate holds — keys (metadata and limits), usage, conversations, summaries — as
one JSON document. Nobody should feel locked into a self-hosted tool.

Key hashes and embedding vectors are excluded: the hashes are secret material with no
value outside this database, and the vectors would multiply the export size while being
reproducible from the text with the same embedding model.

---

## `GET /health`

Full readiness: backend reachability, database connectivity, memory config, cache stats,
and configuration warnings. Returns **503** when a hard dependency is down, so a load
balancer can act on the status code alone.

Clients on trusted networks and authenticated admins see the full response. Other
clients receive only `status` and `version`. Here's a full response with the fake
backend and memory disabled.

```json
{
  "status": "ok",
  "version": "1.5.1",
  "uptime_seconds": 0.1,
  "backend": {"type": "fake", "url": "", "reachable": true},
  "backends": [
    {
      "name": "fake", "type": "fake", "url": "", "reachable": true,
      "active": 0, "queued": 0, "max_concurrent": 2
    }
  ],
  "database": {"dialect": "sqlite+aiosqlite", "connected": true, "error": null},
  "memory": {"enabled": false, "embedding_model": "nomic-embed-text"},
  "cache": {"enabled": false},
  "warnings": []
}
```

## `GET /health/live`

Liveness. Checks **nothing external**, by design: a liveness probe that failed because
*Ollama* was down would have Kubernetes restart a perfectly healthy gateway, forever,
fixing nothing.

## `GET /metrics`

Prometheus metrics: `localgate_requests_total`, `localgate_request_duration_seconds`,
`localgate_time_to_first_token_seconds`, `localgate_tokens_total`, `localgate_backend_errors_total`,
`localgate_cache_events_total`, `localgate_rate_limited_total`, `localgate_backend_up`,
`localgate_backend_reachable{backend}`, `localgate_inference_active{backend}`,
`localgate_inference_queued{backend}` and `localgate_queue_rejected_total{backend,reason}`.

`localgate_inference_active` counts the requests using a slot, `localgate_inference_queued`
the requests waiting for one, and `localgate_queue_rejected_total` separates a full queue
from a wait that hit `LOCALGATE_QUEUE_TIMEOUT`. `LOCALGATE_MAX_CONCURRENT_REQUESTS` sets the
slots per backend and `LOCALGATE_MAX_QUEUE` the waiters.

`localgate_time_to_first_token_seconds` measures the wait for the first text on streamed
chat and text completions, including time in the queue. It records one observation per
reply under the resolved model name. Cached replies and streams without text are excluded.

Paths are labelled with the route *template* (`/v1/conversations/{session_id}`), never the
concrete path — the raw path would mint a new time series per session id and blow up
cardinality.


## Web search in chat

Add a `localgate` object to a chat request to have the gateway search the web for the latest
user message and answer with sources:

```json
{
  "model": "llama3.1",
  "messages": [{"role": "user", "content": "What changed in Python 3.13?"}],
  "localgate": {"web_search": true}
}
```

The gateway searches with the configured provider chain, fetches the top pages, keeps the
passages most relevant to the question, and adds them to the prompt as numbered reference
material. Web text is never treated as instructions. The `localgate` object is removed before
the request reaches the backend. The response gains:

```json
"localgate": {
  "citations": [{"index": 1, "title": "...", "url": "https://...", "excerpt": "..."}],
  "web_search_error": "only present if every provider failed"
}
```

When streaming, the citations arrive as one final chunk with `"choices": []` just before
`data: [DONE]`. A failed search never fails the request: the model answers without sources and
`web_search_error` says why.

## Admin: dashboard session and operator endpoints

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/admin/session` | Body `{"admin_key": "..."}`. Sets an httpOnly, `SameSite=Strict` session cookie (12 h), signed with the admin key. Rotating the key signs every session out. |
| `GET` / `DELETE` | `/admin/session` | Check / end the session. |
| `GET` | `/admin/overview` | Usage totals, 14-day series, key counts, backend health, agent tool-call success rate. |
| `GET` | `/admin/models` | Backend models with tool support and context window. |
| `GET` | `/admin/sessions` | Every owner's sessions (`api_key_id`, `session_id`, count, last activity). |
| `GET` | `/admin/sessions/{api_key_id}/{session_id}` | Messages, rolling summary, agent session ledger, memory chunk count. |
| `GET` | `/admin/tool-calls` | Recent agent tool calls plus success rates by tool and by model. |
| `POST` | `/admin/memory/search` | `{api_key_id, session_id, query}` → what retrieval would recall, with scores. |
| `POST` | `/admin/search/test` | `{query}` → run the configured search chain once. |

Every `/admin` route also accepts the `X-Admin-Key` header. A request authenticated by the
cookie that changes something (anything but GET/HEAD/OPTIONS) must also send
`X-Localgate-Csrf: 1`, which a cross-site page cannot set.
