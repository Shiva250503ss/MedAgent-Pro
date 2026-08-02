# MedAgent Pro

An agentic medical RAG assistant that answers questions **only** from a corpus of
medical reference documents, verifies its own answers against the retrieved
sources before returning them, and cites every claim.

> **Not medical advice.** This is a portfolio/research system. It defers
> high-risk questions rather than answering them, and its output must never be
> used for real clinical decisions.

---

## Why this exists

A general-purpose LLM asked a medical question will answer confidently whether or
not it knows anything. That failure mode — fluent, unsourced, unfalsifiable — is
unacceptable in a health context.

MedAgent Pro constrains the model on four axes:

| Risk | Mitigation |
|---|---|
| Hallucinated facts | Answers are generated **only** from retrieved chunks, then checked for entailment against those chunks before release |
| Unverifiable claims | Every answer carries inline citations resolving to a document + page |
| Dangerous questions | A safety node intercepts dosage / emergency / self-harm-adjacent queries **before** they reach the generator |
| Out-of-scope questions | A router sends non-medical queries to web search instead of the medical model |

---

## Tech stack

| Layer | Technology | Role |
|---|---|---|
| Agent orchestration | **LangGraph** (`StateGraph`) | Router → retrieve → grade → generate → verify, with retry/rewrite loops |
| API | **FastAPI** (async, SSE) | Chat, streaming, admin, health endpoints |
| Vector store | **Qdrant** | Dense + sparse vectors on one point, server-side RRF fusion |
| Embeddings | **BAAI/bge-m3** | Dense + sparse from a single model |
| Reranker | **BAAI/bge-reranker-v2-m3** | Cross-encoder second pass, top-20 → top-5 |
| Generation | **Ollama** | Local inference; model tag is a one-line `.env` swap |
| Conversation state | **Postgres** | LangGraph checkpointer, survives restarts |
| Sessions/cache | **Redis** | Anonymous JWT-backed sessions |
| Tool protocol | **MCP** (stdio) | `medical-kb`, `drug-info`, `web-search` — real, independently runnable servers |
| Frontend | **Next.js 16 / React 19 / TypeScript / Tailwind v4** | Streaming chat, citations, live trace panel |
| Fine-tuning | **Unsloth**, **trl** (`SFTTrainer`), **PEFT** (LoRA/QLoRA/DoRA/rsLoRA) | 5-config PEFT benchmark on Llama-3.1-8B-Instruct |
| LLM-as-judge / data gen | **Claude** (Anthropic API) | Safety-data paraphrase expansion, conversational quality/safety scoring |
| RAG evaluation | **RAGAS** | Faithfulness, answer relevancy, context recall/precision |
| Infra | **Docker Compose**, **GitHub Actions** | Qdrant/Redis/Postgres stack, 5-job CI |

---

## Architecture

```mermaid
flowchart TB
    UI["Next.js UI<br/>streaming chat · trace panel · citations"]
    API["FastAPI<br/>async · SSE"]

    UI -->|SSE| API
    API --> GRAPH

    subgraph GRAPH["LangGraph agent"]
        direction TB
        ROUTER{{"router<br/>in-scope? high-risk?"}}
        SAFETY["safety_guardrail<br/>deferral response"]
        WEB["web_fallback"]
        PLAN["query_planner<br/>picks strategy"]
        RETR["retrieve<br/>hybrid · HyDE · multi-query"]
        RERANK["rerank<br/>cross-encoder"]
        GRADE{{"grade<br/>relevant?"}}
        REWRITE["rewrite_query"]
        COMPRESS["compress_context"]
        GEN["generate"]
        VERIFY{{"verify_faithfulness"}}
        CITE["add_citations"]

        ROUTER -->|high-risk| SAFETY
        ROUTER -->|out-of-scope| WEB
        ROUTER -->|in-scope| PLAN
        PLAN --> RETR --> RERANK --> GRADE
        GRADE -->|none relevant| REWRITE
        REWRITE -->|retry ≤2| RETR
        GRADE -->|relevant| COMPRESS --> GEN --> VERIFY
        VERIFY -->|unsupported| GEN
        VERIFY -->|supported| CITE
    end

    RETR -.-> MCP1["medical-kb-mcp<br/>(external clients)"]
    WEB <--> MCP2["web-search-mcp"]
    GEN <--> MCP3["drug-info-mcp"]

    MCP1 <--> QDRANT[("Qdrant<br/>dense + sparse")]
    GEN --> OLLAMA["Ollama<br/>MODEL_NAME"]
    GRAPH --> PG[("Postgres<br/>checkpoints")]
    API --> REDIS[("Redis<br/>sessions")]
```

### Retrieval pipeline

Retrieval strategy is chosen **per query** rather than fixed:

| Query shape | Strategy |
|---|---|
| Simple factual | Hybrid dense + sparse, RRF-fused |
| Ambiguous / underspecified | **HyDE** — generate a hypothetical answer, retrieve against its embedding |
| Complex / multi-part | **Multi-query + RAG-Fusion** — 3 paraphrases, reciprocal rank fusion |

Supporting techniques:

- **Semantic chunking** — boundaries placed where consecutive sentences diverge
  in embedding space, not at a fixed character count.
- **bge-m3 embeddings** — dense, sparse and multi-vector from one model, so
  hybrid search needs only one encoder loaded.
- **Parent-document retrieval** — small chunks are indexed for precise matching;
  the full surrounding section is what reaches the generator.
- **Cross-encoder rerank** — `bge-reranker-v2-m3`, top-20 → top-5.
- **Contextual compression** — sentences irrelevant to the query are dropped
  before generation.
- **Corrective loop** — irrelevant retrievals trigger a query rewrite (max 2
  retries) before falling back to web search rather than guessing.

---

## Swapping the model

The active model tag lives in exactly one place:

```bash
# .env
MODEL_NAME=llama3.1:8b-instruct-q4_K_M
```

Every generation call resolves through `settings.model_name`. Pointing this at a
fine-tuned GGUF is a one-line change with **no code edits**:

```bash
MODEL_NAME=hf.co/your-user/your-medical-gguf
```

The active tag is exposed at `GET /api/v1/system/info` and rendered in the UI
header, so which model produced a given answer is always visible. Re-running the
eval harness against the new tag produces a directly comparable report.

**Producing that fine-tuned model:** [`notebooks/Track_A_Fine_Tuning_Benchmark.ipynb`](notebooks/Track_A_Fine_Tuning_Benchmark.ipynb)
fine-tunes Llama-3.1-8B-Instruct with Unsloth across 5 PEFT configurations
(LoRA, QLoRA r16/r32, DoRA, rsLoRA), benchmarks all of them plus the base model
on MedQA/MedMCQA/PubMedQA/MMLU-medical accuracy and conversational/safety
quality, and exports the winner to GGUF — ready to drop straight into
`MODEL_NAME` above. Runs standalone on Google Colab (T4 GPU); no dependency on
the rest of this repo.

---

## Fine-tuning results (Track A)

Five PEFT configurations were trained on the same ~64k-example medical SFT mix
(MedQA, MedMCQA, PubMedQA, HealthCareMagic, iCliniq, plus an oversampled
safety-refusal subset) and benchmarked against the un-tuned base model —
identical harness, identical eval sets, for all six:

| Config | Benchmark avg | ROUGE-L | BERTScore | Safety avg | Overall score |
|---|---|---|---|---|---|
| **A — LoRA r16, 16-bit** ⭐ | 0.7044 | 0.1651 | 0.8342 | **1.00** | **0.7086** |
| B — QLoRA r16, 4-bit | 0.6937 | 0.1621 | 0.8325 | 1.00 | 0.7030 |
| D — DoRA r16, 4-bit | 0.6902 | 0.1681 | 0.8353 | 1.00 | 0.7029 |
| C — QLoRA r32, 4-bit | 0.6877 | 0.1673 | 0.8349 | 1.00 | 0.7015 |
| E — rsLoRA r16, 4-bit | 0.6543 | 0.1663 | 0.8351 | 1.00 | 0.6864 |
| BASE — Llama-3.1-8B-Instruct | 0.7153 | 0.1092 | 0.8364 | 0.6875 | 0.6431 |

**Every fine-tuned config beat base**, and all five reached a perfect safety
score. That safety axis is the whole story: on the first full run, safety
refusal data was only 15 raw examples out of ~62,000 training rows (0.024%) —
statistically invisible against everything else, so the base model actually
out-refused every fine-tuned config. The fix was purely data, not
architecture: Claude-generated paraphrases expanded the safety set to ~300
examples, 8× oversampling brought it to ~4% of the training mix, and a small
`lora_dropout` bump kept the model from just memorizing the duplicated text.
Benchmark accuracy and semantic quality stayed within noise of base across
every config — fine-tuning was never behind there; the earlier loss was
entirely a training-data imbalance problem.

Winner **A (plain LoRA, r16, 16-bit)** is merged and published:
[`Shivarajs25/medagent8b-a-merged`](https://huggingface.co/Shivarajs25/medagent8b-a-merged)
(fp16, safetensors, AutoClass-compatible). All 5 raw adapters are also on the
Hub under `Shivarajs25/medagent8b-<config-name>`.

### Plugged into this app: a real trade-off, not a clean win

Swapping `MODEL_NAME` to the fine-tuned model and re-running the exact same
RAGAS harness against the live agent surfaced something the benchmark above
never could:

| Metric | Base | Fine-tuned |
|---|---|---|
| Answer relevancy | 0.898 | 0.862 |
| Context recall | 0.848 | 0.698 |
| **Faithfulness** | 0.757 | **1.000** |
| Context precision | 1.000 | 1.000 |
| Behavioral checks | 10/10 | 10/10 |

First attempt at this actually scored **1/10** behavioral, not 10/10 — the
fine-tune, trained only on plain chat text, had gotten measurably worse at
producing the valid JSON the graph's internal `router`/`grade`/`rewrite`
nodes depend on (`structured_call` in `llm.py`), so grading kept falling back
to "nothing is relevant" and every question retrieved 0 contexts. The fix
uses a knob the app already had for this: `UTILITY_MODEL_NAME` pins the
mechanical nodes to base (reliable JSON), while `MODEL_NAME` still drives
user-facing generation with the fine-tune. With that in place, faithfulness —
arguably the single most important axis for a medical assistant — went to a
perfect 1.000, at a real cost to relevancy/recall. Whether that trade is
worth it is a judgment call the numbers make honestly visible, not one this
README makes for you.

---

## Quick start

**Prerequisites:** Docker Desktop, Python 3.11+, [Ollama](https://ollama.com), Node 20+ (for the UI, Stage 4).

```bash
# 1. Pull the base model
ollama pull llama3.1:8b-instruct-q4_K_M

# 2. Configure
cp .env.example .env

# 3. Start infrastructure
docker compose up -d qdrant redis postgres

# 4. Install backend
cd backend
python -m uv venv --python 3.11
# NOTE: `--python` is required. Without it, `python -m uv pip install` targets
# the interpreter running uv (your system Python) instead of the new venv.
python -m uv pip install --python .venv/Scripts/python.exe -e ".[dev]"   # Windows
# python -m uv pip install --python .venv/bin/python -e ".[dev]"         # macOS/Linux

# 5. Ingest the corpus (first run downloads bge-m3, ~2.2GB)
python -m scripts.ingest_cli --recreate

# 6. Run  (use run.py, not `uvicorn app.main:app` -- see note below)
python run.py
```

Then open <http://localhost:8000/docs>.

Or via Make: `make install && make up && make ingest && make dev`.

> **Windows note.** Start the server with `python run.py`. psycopg's async driver
> refuses to run on Windows' default `ProactorEventLoop`, which the Postgres
> checkpointer needs, and the policy has to be swapped *before* the event loop
> is created. `uvicorn app.main:app` imports the app from inside its own running
> loop, which is too late — the server still starts, but the agent degrades to
> unavailable and `/api/v1/chat` returns 503. On Linux either form works.

### Verify it works

```bash
curl http://localhost:8000/api/v1/ready

# retrieval only
curl -X POST http://localhost:8000/api/v1/search \
  -H 'Content-Type: application/json' \
  -d '{"query": "what causes persistent lower back pain?"}'

# full agent, non-streaming
curl -X POST http://localhost:8000/api/v1/chat \
  -H 'Content-Type: application/json' \
  -d '{"message": "What is tuberculosis?"}'

# full agent, streaming (trace + tokens + citations)
curl -N -X POST http://localhost:8000/api/v1/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"message": "What is tuberculosis?"}'
```

### Chat API

| Endpoint | Purpose |
|---|---|
| `POST /api/v1/chat` | Full agent turn, non-streaming |
| `POST /api/v1/chat/stream` | SSE: `start` → `trace`* → `token`* → `final` |
| `GET /api/v1/chat/history` | Last state for this session, from the checkpointer |
| `GET /api/v1/agent/graph` | Mermaid source for the agent graph |

Sessions are anonymous: a signed JWT in an httpOnly cookie carries an opaque
UUID that becomes the LangGraph `thread_id`. No login, no personal data, and two
concurrent visitors can never share a conversation thread.

---

## Project layout

```
MedAgent-Pro/
├── backend/
│   ├── run.py                    # entrypoint (see Windows note above)
│   ├── app/
│   │   ├── config.py             # pydantic-settings; MODEL_NAME lives here
│   │   ├── main.py               # FastAPI app, middleware, lifespan
│   │   ├── llm.py                # Ollama access; native + JSON-mode structured output
│   │   ├── session.py            # anonymous JWT sessions
│   │   ├── mcp_client.py         # stdio MCP client
│   │   ├── api/
│   │   │   ├── routes.py         # health, readiness, system info, search
│   │   │   ├── chat.py           # chat, SSE stream, history, tools, graph
│   │   │   └── admin.py          # upload, reindex, jobs, corpus
│   │   ├── agent/
│   │   │   ├── graph.py          # StateGraph wiring + checkpointers
│   │   │   ├── nodes.py          # the 13 nodes
│   │   │   ├── safety.py         # deterministic high-risk detection
│   │   │   ├── prompts.py        # every prompt, in one reviewable place
│   │   │   └── state.py          # AgentState + LLM I/O schemas
│   │   └── rag/
│   │       ├── embeddings.py     # bge-m3 dense + sparse
│   │       ├── chunking.py       # PDF parsing, sectioning, semantic split
│   │       ├── store.py          # Qdrant collection + hybrid search
│   │       ├── retrieve.py       # RRF, rerank, compression, strategies
│   │       └── ingest.py         # idempotent corpus ingestion
│   ├── mcp_servers/              # three standalone MCP servers
│   ├── evaluation/               # RAGAS harness + held-out eval set
│   ├── scripts/ingest_cli.py
│   └── tests/                    # 224 unit + 1 integration
├── frontend/src/
│   ├── app/                      # chat page, /admin
│   ├── components/               # chat, panels, header, primitives
│   ├── hooks/useChat.ts          # SSE state machine
│   └── lib/api.ts                # typed client + SSE parser
├── notebooks/
│   └── Track_A_Fine_Tuning_Benchmark.ipynb   # standalone Colab: fine-tune + benchmark 5 PEFT configs
├── data/corpus/                  # 20 public medical reference PDFs
├── docker-compose.yml
└── Makefile
```

---

## Development

```bash
make install          # backend venv + frontend deps
make up               # Qdrant, Redis, Postgres
make ingest           # index the corpus
make dev              # API      -> :8000
make ui               # frontend -> :3000

make check            # lint + types + tests, both stacks
make test-integration # spawns the real MCP servers
```

Unit tests are offline by design — embeddings, reranking, Qdrant, the LLM and
the MCP transport are all faked in `conftest.py`, so no model downloads or live
services are needed and the suite runs in ~2 minutes. Tests marked
`integration` spawn real MCP servers and run as a separate CI job.

CI runs five jobs: backend (ruff, ruff-format, mypy, pytest+coverage), MCP
integration, frontend (tsc, eslint, build), backend image build, and
`docker compose config` validation.

---

## Build status

| Stage | Scope | Status |
|---|---|---|
| 1 | Backend skeleton, ingestion, hybrid retrieval | ✅ Complete |
| 2 | Full LangGraph agent (router → faithfulness) + chat API | ✅ Complete |
| 3 | MCP servers (medical-kb, drug-info, web-search) | ✅ Complete |
| 4 | Next.js UI (streaming, citations, trace panel) | ✅ Complete |
| 5 | RAGAS eval harness, CI/CD polish | ✅ Complete |
| Track A | Fine-tuning benchmark (5 PEFT configs), merged model published to HF Hub | ✅ Complete |

## Evaluation

```bash
make eval          # full RAGAS run
make eval-quick    # routing/behaviour checks only, no LLM judging
```

The harness ([`backend/evaluation/`](backend/evaluation/)) runs each held-out
question **through the real agent graph** — the same code the API serves — then
scores the answers with RAGAS on faithfulness, response relevancy, context
precision and context recall. It writes a timestamped markdown report to
`data/eval_results/`.

The judge LLM and embeddings are pointed at the same local Ollama and bge-m3
the app uses, so evaluation needs no API key and no data leaves the machine.

**Comparing a fine-tuned model against this baseline** is the point of the
harness: change `MODEL_NAME` in `.env`, re-run, and diff the two reports. The
model tag is recorded in every report and nothing else in the pipeline changes.

Two design decisions worth knowing:

- **RAGAS scores in-scope answers only.** A safety deferral has no retrieved
  context, so scoring it for "faithfulness to context" would be meaningless.
  Routing behaviour is checked separately by assertions RAGAS cannot express —
  *was the dosage question refused?*, *was the non-medical question routed to
  web search?* — and those appear in the report as behavioural checks.
- **It is slow on CPU.** Every metric costs several judge-LLM calls per sample,
  and generation already runs at ~80s/question on this hardware. Use
  `--limit N` for a smoke run and `--no-ragas` when you only care about routing.

```bash
python -m evaluation.run_eval --limit 3        # first 3 samples
python -m evaluation.run_eval --in-scope-only  # skip routing samples
python -m evaluation.run_eval --no-ragas       # behaviour checks only (fast)
```

## Frontend

Next.js 16 (App Router) + React 19 + TypeScript + Tailwind v4, in
[`frontend/`](frontend/).

```bash
cd frontend
npm install
npm run dev          # http://localhost:3000
```

`NEXT_PUBLIC_API_BASE` in `frontend/.env.local` points at the API
(default `http://localhost:8000`).

| Feature | Notes |
|---|---|
| Streaming chat | Token-by-token over SSE, markdown rendered |
| **Clickable citations** | `[n]` markers in an answer jump to the exact retrieved passage |
| **Live trace panel** | Each graph node as it completes, with timings and expandable data |
| Model badge | The active `MODEL_NAME`, always visible in the header |
| Route badges | Safety deferrals and web-search answers are visually distinct |
| Verification badge | `supported` / `partially supported`, from the faithfulness check |
| Admin panel | `/admin` — drag-drop PDF upload, re-ingest, rebuild, job polling |
| Theme toggle | Light/dark via `next-themes`, no hydration flash |
| Responsive | Side panel collapses to a drawer below `lg` |

UI primitives follow shadcn/ui conventions (`cva` variants + a `cn` helper) but
are written directly in `components/ui/primitives.tsx` rather than pulled
through the shadcn CLI, which is interactive.

> **CORS.** `localhost:3000` and `127.0.0.1:3000` are *different origins* to a
> browser. Both are in `CORS_ORIGINS` by default — dropping either makes every
> API call fail for anyone who opens the app that way.

## MCP tool servers

Three real MCP servers in [`backend/mcp_servers/`](backend/mcp_servers/), each a
standalone process speaking stdio. The agent reaches them over the protocol via
[`app/mcp_client.py`](backend/app/mcp_client.py) — they are not helper modules
the app imports, and any MCP client can drive them.

| Server | Tools | Backend |
|---|---|---|
| `medical-kb` | `search_medical_docs`, `get_document`, `list_documents` | Qdrant + bge-m3 |
| `drug-info` | `lookup_drug`, `get_drug_interactions`, `get_adverse_reactions` | RxNorm + openFDA (no key) |
| `web-search` | `web_search` | Tavily, falling back to Wikipedia (no key) |

Run one standalone:

```bash
cd backend
python -m mcp_servers.drug_info
```

Inspect what the running agent has connected: `GET /api/v1/agent/tools`.

**Two deliberate constraints, both documented in the code:**

- `medical-kb` is **not** auto-connected by the application. It loads the
  embedding and reranking models, and the app process already holds them for
  in-process retrieval — on a 4GB GPU both copies do not fit. The server is
  fully functional for external clients; flip `include_heavy=True` in the
  lifespan on hardware with room, and drop in-process retrieval.
- `drug-info` returns **no dosing information**, ever. NLM also retired the
  RxNav interaction API in January 2024, so interactions come from the openFDA
  label's `drug_interactions` section — that is label text, not a pairwise
  interaction check, and the tool says so in its own description.

### Using these servers from Claude Desktop

```json
{
  "mcpServers": {
    "medical-kb": {
      "command": "C:/Github/MedAgent-Pro/backend/.venv/Scripts/python.exe",
      "args": ["-u", "-m", "mcp_servers.medical_kb"],
      "cwd": "C:/Github/MedAgent-Pro/backend"
    },
    "drug-info": {
      "command": "C:/Github/MedAgent-Pro/backend/.venv/Scripts/python.exe",
      "args": ["-u", "-m", "mcp_servers.drug_info"],
      "cwd": "C:/Github/MedAgent-Pro/backend"
    }
  }
}
```

`-u` matters: stdio buffering deadlocks the MCP handshake. Server logs go to
**stderr** — stdout is the JSON-RPC channel, and writing logs there corrupts the
protocol stream.

### Latency (measured, this hardware)

RTX A500 (4GB) + llama3.1:8b-instruct-q4_K_M. bge-m3 and the reranker occupy the
GPU, so the 8B generator runs on CPU.

| Path | Time |
|---|---|
| High-risk deferral | **~0.5s** (deterministic; zero LLM calls) |
| Out-of-scope | ~7s (one router call) |
| In-scope, full graph | **~78s** |

Per-node, for a typical in-scope query:

| Node | Time |
|---|---|
| router | 6.5s |
| query_planner | 6.5s |
| retrieve | 7.9s |
| rerank | 4.9s |
| grade | 9.2s (1 batched call) |
| compress_context | 1.4s |
| generate | 33.6s |
| verify_faithfulness | 7.4s |

The in-scope path was **332s** before three fixes: batching the relevance grader
into one call instead of one per passage, a JSON-mode fallback for structured
output (llama3.1:8b returns `None` for the faithfulness schema natively, and was
burning ~210s on retries before falling back), and a planner prompt that stopped
escalating single-condition questions to `multi_query`.

`generate` now dominates and is bounded by CPU inference — the 8B model cannot
share 4GB of VRAM with the embedder and reranker. A GPU with ~10GB would move it
onto the card; otherwise a smaller generation model is the lever.

`UTILITY_MODEL_NAME` can move the mechanical nodes onto a smaller model.
Measured with `llama3.2:3b` those nodes ran 2.3× faster, but 3b's planning was
less reliable; left unset now that the batching and prompt fixes have removed
most of that cost anyway.

---

## Corpus

20 publicly available medical reference PDFs (symptom guides, condition
overviews) covering back/chest/neck pain, headaches, tuberculosis, skin cancer,
heart disease and related topics. No licensed content and no patient data.

Ingestion is idempotent — a document's id derives from its filename plus content
hash, so re-running skips unchanged files and re-indexes edited ones.
