# API Reference

Interactive docs are served at `/docs` (Swagger) and `/redoc` while the gateway is
running. This page is the narrative version, including the things a schema can't tell you.

## Authentication

Two credentials, two audiences:

| Surface | Header | Credential |
|---|---|---|
| `/v1/*` — client routes | `Authorization: Bearer <api-key>` | A key from `localgate keys create` |
| `/admin/*` — admin routes | `X-Admin-Key: <admin-key>` | `LOCALGATE_ADMIN_KEY` |

`/health`, `/health/live` and `/metrics` are deliberately open: a readiness probe that
required a key would be useless to a load balancer, and Prometheus has no good way to
hold a bearer token per target. None of them expose prompts or key material.

## Errors

Every error — including validation failures and rate limits — comes back in the OpenAI
envelope, so the OpenAI SDK can parse it:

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
| 401 | `authentication_error` | Missing, invalid, or revoked key |
| 400 | `invalid_request_error` | A malformed request the gateway could still parse |
| 422 | `invalid_request_error` | The body failed schema validation |
| 429 | `rate_limit_error` | The calling key exceeded its per-minute limit |
| 502 | `backend_error` | The inference backend was unreachable or failed |
| 503 | — | `/health` only: a hard dependency is down |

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

An empty list gives a 400, and so does `"stream": true` with more than one prompt.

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

---

## `GET /v1/models`

Lists the backend's models **plus any configured aliases**, so a caller passing
`model: "fast"` can see that it's a name they're allowed to use.

---

## Local audio

Install `localgate[voice]` on the gateway, enable `LOCALGATE_VOICE_ENABLED`,
and configure the Piper voice and faster-whisper model under
[Voice](configuration.md#voice). All three routes require an API key.

### `POST /v1/audio/speech`

Send JSON with `input` (1–5,000 characters) and optionally a Piper `voice`.
The gateway uses its default voice if none is supplied. It accepts `model`
for SDK compatibility. Omit `response_format` or set it to `wav`. The response
is a WAV file.

```sh
curl http://localhost:8000/v1/audio/speech \
  -H "Authorization: Bearer $LOCALGATE_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"input":"Hello from localgate","response_format":"wav"}' \
  -o speech.wav
```

### `POST /v1/audio/transcriptions`

Send `file` in a multipart form or pass raw audio as the request body.
The file can be at most 25 MiB. Set `language` as a form field for multipart
or as a query parameter for raw audio. The JSON response contains `text`,
`language` and `duration` in seconds.

```sh
curl http://localhost:8000/v1/audio/transcriptions \
  -H "Authorization: Bearer $LOCALGATE_API_KEY" \
  -F file=@speech.wav -F language=en
```

### `GET /v1/audio/voices`

No request body or parameters. The JSON response reports whether voice is
enabled, `tts_engine`, `stt_available`, `default_voice`, `installed` voices,
and `stt_model`.

```sh
curl http://localhost:8000/v1/audio/voices \
  -H "Authorization: Bearer $LOCALGATE_API_KEY"
```

## `GET /v1/conversations`

The calling key's sessions, most recently active first.

## `GET /v1/conversations/{session_id}`

Full history for one session, plus its rolling summary and memory-chunk count.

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

---

## `POST /admin/keys`

Creates a key. **This is the only response that ever contains the raw key** — only a
hash is stored, so it cannot be shown again.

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

## `GET /admin/keys` · `GET /admin/keys/{id}`

Lists keys. Never includes secret material.

## `PATCH /admin/keys/{id}`

Changes a key's rate limit without reissuing it.

```bash
curl -X PATCH http://localhost:8000/admin/keys/04e42b62-... \
  -H "X-Admin-Key: $ADMIN_KEY" -d '{"rate_limit_per_min": 10}'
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

```json
{
  "status": "ok",
  "version": "0.7.0",
  "backend": {"type": "ollama", "url": "http://localhost:11434", "reachable": true},
  "database": {"dialect": "sqlite+aiosqlite", "connected": true, "error": null},
  "memory": {"enabled": true, "embedding_model": "nomic-embed-text"},
  "warnings": []
}
```

## `GET /health/live`

Liveness. Checks **nothing external**, by design: a liveness probe that failed because
*Ollama* was down would have Kubernetes restart a perfectly healthy gateway, forever,
fixing nothing.

## `GET /metrics`

Prometheus metrics: `localgate_requests_total`, `localgate_request_duration_seconds`,
`localgate_tokens_total`, `localgate_backend_errors_total`, `localgate_cache_events_total`,
`localgate_rate_limited_total`, `localgate_backend_up`.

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
