# Glass-box RAG

A RAG chatbot built the way a production one is, and built to be taken apart. It uses no RAG
framework, so every step is code that you can read. Each answer shows its own timeline, cache
result, model choice, sources and safety checks.

**To learn from it, follow [LEARN.md](LEARN.md).** It takes one topic at a time and gives you
an experiment for each.

## Run it

You need [uv](https://docs.astral.sh/uv/getting-started/installation/), which also installs Python.

```bash
cp .env.example .env      # then put your OpenAI key in .env (optional at first)
uv sync
uv run rag serve          # http://localhost:8000
```

Without a key the app starts in **offline mode**: the whole pipeline runs, but with simple
stand-ins for the models. Embeddings match spelling and not meaning, and answers are sentences
copied from the documents. With a key it uses OpenAI, with no other change.

Full system with Qdrant, Redis, Jaeger, Prometheus and Grafana:

```bash
docker compose up --build
```

## Commands

| Command | What it does |
|---|---|
| `uv run rag ask "How do refunds work?"` | One answer in the terminal, with timings |
| `uv run rag eval` | Scores the golden set, and exits 1 if quality drops below the gates |
| `uv run rag compare` | Compares 4 chunking strategies with 4 search modes |
| `uv run rag calibrate-cache` | Shows which semantic cache threshold is safe |
| `uv run rag ingest` | Re-indexes changed documents (with a Qdrant server) |
| `make check` | Lint, types and tests |

## Use your own documents

Put `.md`, `.txt` or `.pdf` files in `data/corpus` and restart. Then change three things that
name the sample product: the first line of `config/prompts/answer.yaml`, `BLOCKED` in
`src/rag/pipeline.py`, and `cache.contrast_terms` in `config/base.yaml`. Write new cases in
`evals/golden.jsonl` too, because the old ones test the sample documents.

## Where things are

```
config/            settings in layers, and versioned prompts
data/corpus/       sample documents about Tessera, a made-up product
evals/             golden questions, and pairs for tuning the cache
src/rag/
  pipeline.py      the whole request path: start here
  container.py     builds every object and wires them together
  ingestion/       load, chunk, and index only what changed
  embeddings/      embedding with a cache
  retrieval/       Qdrant store, BM25, fusion, reranking
  cache/           exact and semantic answer cache
  routing/         model choice, fallback, circuit breaker
  guardrails/      input checks, PII, output checks
  generation/      prompts, conversation memory
  observability/   traces, metrics, logs
  evaluation/      scoring and comparisons
  providers/       OpenAI, and the offline stand-ins
  api/             FastAPI app and web page
deploy/            Prometheus and Grafana
```

## Going to production

`RAG_ENV=production` refuses to start without `OPENAI_API_KEY` and `RAG_API_KEYS`, turns the
labs off, refuses questions when moderation is down, and shows an answer only after it has
passed its checks.

What this project does not do, and a real deployment would need:

- **Per-user document permissions.** Everyone can see every document. If yours differ, filter by
  permission inside the vector search, and add the permission to the cache scope.
- **User accounts.** API keys identify a client, not a person. Anyone with the key can see
  `/metrics`-level totals, so keep that path off the public internet.
- **HTTPS and network-level protection.** Put it behind a proxy or load balancer.
- **Ingestion as a separate job.** Here the app indexes at start-up, which suits a small corpus.
- **Alerts.** The dashboard shows the numbers, but nothing wakes you up yet.
