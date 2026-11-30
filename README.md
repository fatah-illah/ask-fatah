# ask-fatah

"Ask my resume": a guarded RAG chat API that answers questions about Fatahillah, using only the content of his public portfolio.

> Work in progress. Full docs, an architecture diagram and API examples arrive in a later step.

## Local development

```bash
uv sync
cp .env.example .env   # then fill in values
PORT=8000 uv run python -m app          # production-equivalent entry point
curl http://127.0.0.1:8000/health
```

## Docker

```bash
docker build -t ask-fatah .
docker run --rm -p 10000:10000 --env-file .env ask-fatah
curl http://127.0.0.1:10000/health
```

## Checks

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy app tests scripts && uv run pytest
```
