# Examples

Each file below shows how to talk to a local `localgate serve` instance (default: `http://localhost:8000`).

First, create an API key if you do not already have one:

```bash
localgate keys create --name my-app
```

| File | What it shows | How to run |
| --- | --- | --- |
| `curl_examples.sh` | Calls the main localgate endpoints from the shell using `curl`. | `export LOCALGATE_API_KEY=lg_... && export LOCALGATE_ADMIN_KEY=... && ./examples/curl_examples.sh` |
| `openai_sdk_example.py` | Uses localgate with the official OpenAI Python SDK: chat, streaming, memory and tool calling. Tool calling needs a model that supports it, for example `qwen3:4b`. | `pip install openai && export LOCALGATE_API_KEY=lg_... && python examples/openai_sdk_example.py` |
| `openai_sdk_example.mjs` | Uses localgate with the official OpenAI Node.js SDK: chat, streaming, memory and tool calling. Tool calling needs a model that supports it, for example `qwen3:4b`. | `npm install openai && export LOCALGATE_API_KEY=lg_... && node examples/openai_sdk_example.mjs` |
| `langchain_example.py` | Uses localgate with LangChain's OpenAI-compatible chat and embedding APIs. | `pip install langchain-openai && export LOCALGATE_API_KEY=lg_... && python examples/langchain_example.py` |
| `docker-compose.postgres.yml` | Runs localgate with PostgreSQL pointing at Ollama on the host. | `docker compose -f examples/docker-compose.postgres.yml up` |

The Python, Node.js, and LangChain examples all read `LOCALGATE_URL` (default `http://localhost:8000/v1`), `LOCALGATE_API_KEY`, and `LOCALGATE_MODEL` (default `llama3`). `langchain_example.py` also reads `LOCALGATE_EMBEDDING_MODEL` (default `nomic-embed-text`).

When using `docker-compose.postgres.yml`, create the key inside the running container:

```bash
docker compose -f examples/docker-compose.postgres.yml exec localgate localgate keys create --name my-app
```
