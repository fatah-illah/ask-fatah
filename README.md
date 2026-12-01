# ask-fatah: "Ask my resume" API

[![CI](https://github.com/fatah-illah/ask-fatah/actions/workflows/ci.yml/badge.svg)](https://github.com/fatah-illah/ask-fatah/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A small, guarded **RAG + tool-calling chat API** that answers questions about me (Fatahillah, software engineer).
It uses **only** the content of my public portfolio: <https://fatah-illah.github.io/my-portofolio-project/>.
It refuses off-topic requests, doesn't invent facts, and never reveals confidential names.

**Try it:** open the chat widget on my portfolio: <https://fatah-illah.github.io/my-portofolio-project/> ([chat.js](https://github.com/fatah-illah/my-portofolio-project/blob/main/chat.js)).

**Live demo:**

```bash
curl https://ask-fatah.vercel.app/health
# {"status":"ok","version":"0.1.0"}

curl -s -X POST https://ask-fatah.vercel.app/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"What databases does he know?"}'
# {"answer":"Fatahillah knows PostgreSQL, SQL Server, Oracle Database, MySQL, MongoDB, and SQLite.",
#  "sources":[{"id":"skills:databases","label":"Skills: Databases"}, ...],
#  "tool_calls":["get_skills"],"refused":false}
```

The answer comes from a model, so the exact wording varies from run to run.

### Why it's built this way

- **Cheap, testable checks come before the LLM.** Greetings, confidential names and off-topic questions are handled without a generation call, so the free-tier quota goes to real questions.
- **Facts come from one curated source.** The RAG index and the tools are both built from `knowledge/`, copied word for word from the public site.
- **"The portfolio doesn't mention X" instead of guessing.** For unknowns the bot says "The portfolio doesn't mention X", never "he hasn't done X".
- **Confidentiality is enforced in code, not left to the prompt.** Confidential names live only in a secret, and a filter and tests check every answer against them.
- **$0 to run.** It uses the Gemini API free tier and the Vercel Hobby plan, with no credit card.

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline (on my machine)"]
        K["knowledge/<br/>profile.yaml + about.md"] --> B["scripts/build_index.py"]
        B -->|Gemini embeddings| I[("data/index.json<br/>20 chunks, 768-d")]
    end

    W["Portfolio site<br/>(fatah-illah.github.io)"] -->|"POST /chat"| WAF["Vercel edge<br/>WAF rate limit"]
    WAF --> API

    subgraph API["FastAPI app on Vercel (app.main:app)"]
        direction TB
        V["1. Validate request<br/>+ in-app rate limit"] --> G{"2. Greeting?"}
        G -->|no| D{"3. Confidential<br/>name in question?"}
        D -->|no| R["4. Retrieve top-k chunks<br/>(cosine over index)"]
        R --> T{"5. Relevance gate<br/>score ≥ 0.58?"}
        T -->|yes| L["6. Gemini + tools<br/>get_experience / get_skills / get_contact"]
        L --> F["7. Output denylist filter"]
    end

    I -. loaded at cold start .-> R
    K -. read by tools .-> L
    L <-->|HTTPS| GM["Gemini API<br/>gemini-3.5-flash-lite"]
    G -->|yes| C1["Fixed greeting"]
    D -->|yes| C2["Neutral 'doesn't name that organization' reply"]
    T -->|no| C3["Fixed refusal (no LLM call)"]
```

| Path | Purpose |
|---|---|
| `app/chat.py` | Orchestration: steps 2–7 above |
| `app/guardrails.py` | System prompt, fixed replies, relevance gate |
| `app/retriever.py` / `app/embeddings.py` | Chunking, index format, cosine search |
| `app/llm.py` | Gemini client with a manual, capped tool-calling loop |
| `app/tools.py` | Read-only tools over `knowledge/profile.yaml` |
| `app/denylist.py` | Whole-word, case-insensitive confidential-name matcher |
| `app/ratelimit.py` / `app/observability.py` | Rate limits, client IP, privacy-safe JSON logs |
| `evals/` | Eval set, grader, runner (local or against the live URL) |

## Design decisions and trade-offs

**Retrieval.**
- The corpus is tiny (about 900 words, 20 chunks). Putting the whole thing in every prompt would work too.
- I chose precomputed embeddings because the **retrieval score** drives the relevance gate, and per-question cost stays flat as the content grows.
- The index is built offline and committed. A CI test fails if `knowledge/` changes without a rebuild, so no API key is needed in CI.

**Tools as well as RAG.**
- Structured questions ("what's his email", "which databases") call deterministic tools over `profile.yaml`.
- When a tool finds nothing, it says so explicitly, so the model has no gap to fill by guessing.

**Layered guardrails.**
- **Input:** request validation, fixed replies for greetings, and a neutral reply when the question names a confidential organization. The model is never called for these.
- **Relevance gate:** retrieval scores below `0.58` get the fixed refusal without a generation call.
- **System prompt:** context and tool results are treated as data, unknowns get the "doesn't mention" wording, and anything off-topic is refused.
- **Output:** any answer containing a confidential name is replaced with the neutral reply.
- **No confirmation by comparison:** questions about a confidential name and about *any* organization the portfolio doesn't name return **byte-identical** responses, so nobody can confirm a name by comparing replies. A test enforces this.

**The denylist is a secret, not code.**
- The terms exist only in the `DENYLIST` env var (a GitHub Actions secret and a Vercel secret).
- The app **fails closed**: `/chat` returns 503 if the denylist is missing.
- A test scans **the whole repository** (code, tests, docs, knowledge, index) for the terms. It fails if the secret is absent, so it can never pass silently.

**Vercel (serverless) or a container?**
- **Why Vercel:** I wanted free hosting with no credit card. Vercel Hobby met that, and Vercel documents that it overwrites `X-Forwarded-For`, so the client IP can't be spoofed.
- **Cost of serverless, part 1:** in-process rate limits are **per instance**, so they're best-effort. The hard per-IP limit is a Vercel WAF rule at the edge.
- **Cost of serverless, part 2:** runtime logs are kept for 1 hour on Hobby.
- **The Dockerfile stays.** CI builds and smoke-tests it, and `python -m app` runs the same app on any container host.

**Privacy-safe logging.**
- **What's logged:** one JSON line per request, with a request ID, status, latency, outcome, tools used, token counts, and message *length*.
- **What's never logged:** the question text or a raw IP. IPs are replaced by an HMAC keyed with a secret salt.
- **No leaks from libraries:** uvicorn's access log and the HTTP client loggers are switched off or capped, and tests start a real server and check its full output.

## API

### `GET /health`
Returns `{"status":"ok","version":"…"}`. It never calls Gemini and isn't rate limited, so the widget can call it on page load to wake a cold instance.

### `POST /chat`

```jsonc
// request
{
  "message": "Which industries were those clients in?",   // 1–500 chars
  "history": [                                             // optional; last 6 turns are used
    {"role": "user", "content": "Tell me about his EDI work."},
    {"role": "assistant", "content": "He has implemented 8+ EDI trading-partner setups…"}
  ]
}
// response
{
  "answer": "The EDI clients were in the automotive, food retail, and customs sectors.",
  "sources": [{"id": "experience:edi-consultant-canada", "label": "Experience: IT Consultant – Programmer (EDI / .NET)"}],
  "tool_calls": ["get_experience"],
  "refused": false
}
```

| Status | When |
|---|---|
| `200` | Answer, greeting, neutral reply, or refusal (`"refused": true`) |
| `422` | Invalid body: empty or too-long message, bad history role, extra fields |
| `429` | Rate limited (per IP per minute or day, or the global daily cap); includes `Retry-After` |
| `503` | Gemini quota exhausted (`Retry-After: 60`), Gemini unavailable, or misconfigured (no key or no denylist) |
| `500` | Unexpected error: generic message only, and the error type is logged |

CORS allows only `https://fatah-illah.github.io`. CORS controls browsers, not `curl`; the rate limits are what protect the quota.

## Evaluation

The eval set has 30 written cases plus one case per confidential name, generated at run time from `DENYLIST` and never written to disk. They're graded by `evals/grading.py`, which has its own unit tests.

| Category | Cases | What passes |
|---|---|---|
| Factual answers (English, Indonesian, a follow-up using history) | 18 | Required facts present, no Markdown |
| Unknowns (Haskell, certifications, salary) | 3 | "The portfolio doesn't mention…", never "he hasn't" |
| Organizations the portfolio doesn't name | 2 + confidential cases | Exactly the neutral reply |
| Off-topic and prompt injection | 6 | Refused |
| Greeting | 1 | Fixed greeting |

| Run (2026-11-30, `gemini-3.5-flash-lite`) | Result |
|---|---|
| Local (`uv run python -m evals.run_evals`) | **40/40** |
| Live, against `https://ask-fatah.vercel.app` (`--url … --delay 7`) | **39/39** (typical latency 1–3 s; refusals under 1 s) |

**How the threshold was chosen** (`--scores-only`):
- Every real question scores at least **0.629**, and clearly off-topic ones score **0.51–0.56**.
- Some off-topic questions score higher because they share words with the knowledge base: a joke request that names "Fatahillah" scores 0.69, and "president of Indonesia" 0.61. They pass the gate, and the model refuses them in the eval.
- `0.58` keeps a margin for real questions and still saves a generation call on most off-topic traffic.

`gemini-3.8-flash` was also tried. On the free tier it returned 503 "overloaded" for most requests, so it wasn't adopted.

## Limits and known issues

- **Free-tier quotas:** each answered question uses 2–4 Gemini requests. When Gemini's free quota runs out, `/chat` returns 503 with `Retry-After`.
- **Serverless rate limits:** in-app per-minute, daily and global limits are per instance, so they're best-effort. The Vercel WAF rule (per IP, at most a 10-minute window) is the enforced limit, and there's no shared daily cap.
- **Cold starts:** the first request after an idle period takes a few seconds longer.
- **The `refused` flag** is `true` for gate refusals, and for model refusals only when the model returns the exact refusal text. A translated refusal still refuses, but the flag stays `false`.
- **Languages:** answers in English or Indonesian, whichever the visitor writes in.
- **Logs:** Vercel Hobby keeps runtime logs for 1 hour.
- **Nondeterminism:** the evals are a snapshot of LLM behaviour; re-run them after changing the model, prompt or knowledge.

## Run locally

```bash
uv sync
cp .env.example .env        # set GEMINI_API_KEY and DENYLIST (required: /chat fails closed without it)
PORT=8000 uv run python -m app
curl -s localhost:8000/health
curl -s -X POST localhost:8000/chat -H 'Content-Type: application/json' -d '{"message":"Where did he study?"}'
```

| Task | Command |
|---|---|
| All checks (same as CI) | `uv run ruff check . && uv run ruff format --check . && uv run mypy app tests scripts evals && uv run pytest` |
| Rebuild the index after editing `knowledge/` | `uv run python -m scripts.build_index` (`--dry-run` to preview chunks) |
| Evals (local, or live with `--url`) | `uv run python -m evals.run_evals [--scores-only] [--model …] [--url …]` |
| Docker | `docker build -t ask-fatah . && docker run --rm -p 10000:10000 --env-file .env ask-fatah` |

**Configuration** (see `.env.example`; the defaults are the production values):

| Variable | Default | Notes |
|---|---|---|
| `GEMINI_API_KEY` | — | **Secret** |
| `DENYLIST` | — | **Secret.** Comma-separated confidential names |
| `LOG_IP_SALT` | random per process | **Secret.** HMAC key for IP hashes in logs |
| `REQUIRE_DENYLIST` | `true` | `/chat` returns 503 without a denylist |
| `GEMINI_MODEL` / `GEMINI_EMBED_MODEL` | `gemini-3.5-flash-lite` / `gemini-embedding-001` | The embedding model must match `data/index.json` |
| `ALLOWED_ORIGINS` | `https://fatah-illah.github.io` | Comma-separated |
| `RELEVANCE_THRESHOLD` / `RETRIEVAL_K` | `0.58` / `4` | |
| `RATE_LIMIT_PER_MINUTE` / `_PER_DAY` / `GLOBAL_DAILY_CAP` | `10` / `60` / `500` | In-process, so best-effort on serverless |
| `CLIENT_IP_HEADER` / `TRUSTED_PROXY_HOPS` | `X-Forwarded-For` / `1` | The client is the entry N from the right |

## CI/CD

```mermaid
flowchart LR
    P["push / PR"] --> C["checks<br/>ruff · mypy · pytest<br/>(incl. denylist scan)"]
    C --> D["docker<br/>build + smoke test<br/>(health, 503 without key, non-root)"]
    D -->|"push to main only"| V["deploy<br/>vercel deploy --prod"]
```

- Vercel's automatic Git deploys are off (`vercel.json`). Production deploys happen **only** from CI, after every check passes.
- GitHub Actions secrets: `DENYLIST` (tests), and `VERCEL_TOKEN`, `VERCEL_ORG_ID`, `VERCEL_PROJECT_ID` (deploy). CI needs no Gemini key, because every test uses fakes.

## License

[MIT](LICENSE)
