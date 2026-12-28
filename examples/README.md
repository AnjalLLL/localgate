# Examples

Each file below shows how to talk to a local `localgate serve` instance (default: `http://localhost:8000`).

First, create an API key if you do not already have one:

```bash
localgate keys create --name my-app
```

| File | What it shows | How to run |
| --- | --- | --- |
| `curl_examples.sh` | Calls every localgate endpoint from the shell using `curl`. | `export LOCALGATE_API_KEY=lg_... && export LOCALGATE_ADMIN_KEY=... && ./examples/curl_examples.sh` |
| `openai_sdk_example.py` | Uses localgate with the official OpenAI Python SDK. | `pip install openai && export LOCALGATE_API_KEY=lg_... && python examples/openai_sdk_example.py` |
| `langchain_example.py` | Connects LangChain's `ChatOpenAI` to localgate's OpenAI-compatible endpoint. | `pip install langchain-openai && python examples/langchain_example.py` |
| `docker-compose.postgres.yml` | Runs localgate with PostgreSQL pointing at Ollama on the host. | `docker compose -f examples/docker-compose.postgres.yml up` |

For `langchain_example.py`, replace `lg_your_key_here` in the file with a real API key from `localgate keys create`.

When using `docker-compose.postgres.yml`, create the key inside the running container:

```bash
docker compose -f examples/docker-compose.postgres.yml exec localgate localgate keys create --name my-app
```
