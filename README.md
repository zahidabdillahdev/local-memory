<p align="center">
  <strong>English</strong> | <a href="README.zh-CN.md">简体中文</a>
</p>
<p align="center">
  <img src="assets/icon.svg" alt="local-memory icon" width="104" />
</p>
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg" />
    <img src="assets/banner-light.svg" alt="local-memory wordmark with a neural memory network" width="620" />
  </picture>
</p>
<p align="center">
  Local-first persistent memory for Hermes Agent · One SQLite file, local-first storage, optional LLM features
</p>
<p align="center">
  <img src="https://img.shields.io/badge/RELEASE-V1.5.0-fabd2f?style=for-the-badge&labelColor=282828" alt="Release v1.5.0" />
  <img src="https://img.shields.io/badge/PYTHON-3.10%2B-d5c4a1?style=for-the-badge&labelColor=282828" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/STORAGE-SQLITE-504945?style=for-the-badge&labelColor=282828" alt="SQLite" />
  <img src="https://img.shields.io/badge/LICENSE-MIT-d5c4a1?style=for-the-badge&labelColor=282828" alt="MIT License" />
</p>

<p align="center">
  <a href="#quick-install-hermes-users">Quick Start</a> ·
  <a href="#choose-your-mode-in-10-seconds">Modes</a> ·
  <a href="#recall-controls">Recall</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#operations">Operations</a> ·
  <a href="#privacy-security--disclosure">Security</a> ·
  <a href="#documentation">Docs</a>
</p>

**Free and open source (MIT), with no cloud lock-in, quotas, or telemetry.**

`local-memory` gives Hermes Agent persistent memory in one SQLite file. It stores durable facts, redacted conversation turns, session summaries, graph links, optional embeddings, and retrieval feedback. Recall runs in process and makes no LLM calls on the hot path, and the default mode needs no cloud account, vector database, daemon, or model download. Optional LLM features call the configured Hermes model provider only when you enable them (see [Privacy, Security & Disclosure](#privacy-security--disclosure)).

## Why use it

| | |
|---|---|
| **7 default agent tools** | Search, add, update, forget, outcomes, sessions, and events. |
| **Small default install** | Base dependencies are `textual`, `rich`, and `numpy`. PyTorch, Transformers, and Sentence-Transformers stay behind the optional `local-embeddings` extra. |
| **Explainable recall** | Evidence tiers, abstention reasons, provenance, ranking signals, token budgets, `trace`, `preview`, `quality`, and the 7-tab TUI. |
| **Time and lineage aware** | Query intent, supersession history, temporal scoring, and bounded graph traversal over `fact_links`. |
| **Measured** | A repeatable evaluation harness covers recall, ranking, negatives, stale results, duplicates, evidence coverage, tokens, latency, and memory. |
| **One file you own** | SQLite with WAL and `0600` permissions. Export to JSONL or Markdown for Git and dotfiles sync. |

In recent measurements, a fresh-process recall took about 88 ms and `doctor` took about 61 ms. NumPy loads only when vector scoring runs.

## Using an AI Agent?

If an AI agent is setting up local-memory for you, point it at the machine-readable onboarding file. It covers mode selection, non-interactive commands, verification, troubleshooting, and safety rules.

> Read https://raw.githubusercontent.com/zahidabdillahdev/local-memory/main/llms.txt and follow it to install, configure, and verify local-memory for my Hermes Agent. Prefer the zero-download FTS5 mode unless I explicitly ask for semantic recall.

- [llms.txt](llms.txt): agent onboarding, commands, verification, troubleshooting, and safety.
- [CONTRIBUTING.md](CONTRIBUTING.md): repository invariants and required checks.
- [docs/RECIPES.md](docs/RECIPES.md): copy-paste recipes for offline FTS5, Ollama, BYOK cloud, subagent isolation, Git sync, and evaluation.

## Quick Install (Hermes Users)

Requirements: Hermes Agent `>=0.21.6`. The plugin runs on Python 3.10 or newer, and Hermes manages the Python runtime it uses.

```bash
# 1. Install the plugin
hermes plugins install https://github.com/zahidabdillahdev/local-memory

# 2. Start in the zero-download default: FTS5 + temporal + graph
hermes local-memory setup --embedding=fts-only --yes

# 3. Verify: fresh installs report 0 fail
hermes local-memory doctor --json
hermes local-memory stats --json
hermes local-memory status --json
```

`doctor --json` should report `status: ok`. On a brand-new home before the first database exists, or when a configured local embedding cache has no importable backend, it can report `warn` or `degraded`, but it should still show **0 failures**. Switching modes keeps existing facts, and only new embeddings use the new backend.

The default install stays light. Local Hugging Face embeddings are optional and are not downloaded unless you opt in.

## Choose Your Mode in 10 Seconds

| Mode | Downloads | API key | Offline | Best for |
|---|---|---|---|---|
| **Zero-Download**<br/>FTS5 + temporal + graph | 0 MB | None | Yes | Default. Fast lexical and graph recall with zero setup. |
| **BYOK OpenAI-compatible**<br/>`/v1/embeddings` | 0 MB | Provider key | No | Semantic recall with OpenRouter, OpenAI, Gemini, Voyage, Cohere, Jina, Mistral, Together, Fireworks, or a local Ollama/LM Studio server. |
| **Local embeddings**<br/>optional Hugging Face model | Extra packages + model | None | Yes | Fully offline semantic search when lexical recall is not enough. |

`--embedding=none` and `fts-only` both mean FTS5 only, so no embedding endpoint is called. You can switch modes at any time with `hermes local-memory setup`; facts and history stay preserved.

## Optional semantic recall

### BYOK with your own key

BYOK works with any OpenAI-compatible `/v1/embeddings` endpoint. A preset fills the base URL, a suggested model, and the name of the key variable. Hermes resolves the key through its profile-aware secret scope (`agent.secret_scope.get_secret`), and the plugin never stores the key in config or reads `.env` files for credentials.

```bash
export OPENROUTER_API_KEY="..."
hermes local-memory setup --embedding=openai-compatible --preset=openrouter --yes
hermes local-memory doctor --json
```

Available presets include `openrouter`, `openai`, `gemini`, `voyage`, `cohere`, `jina`, `mistral`, `together`, `fireworks`, `ollama`, `lmstudio`, and `custom`. Any OpenAI-compatible endpoint also works with `--base-url`. See [docs/configuration.md](docs/configuration.md#embeddings) for the full list and config shapes.

If an endpoint fails or has no key, recall falls back to FTS5 + temporal + graph, and `trace` and `quality` show the reason. Model dimensions are fingerprinted. After changing the model or dimensions, run `hermes local-memory reindex --force`; facts, history, and links stay preserved.

### Local Hugging Face embeddings

Local embeddings use the optional `local-embeddings` extra. Install it in the Python environment that runs the plugin before selecting this mode:

```bash
python -m pip install -e ".[local-embeddings]"
hermes local-memory setup --embedding=huggingface \
  --model=BAAI/bge-small-en-v1.5 --dimensions=384 --dtype=float32 --yes
hermes local-memory reindex --force
```

The tested model matrix, prompt behavior, dtype rules, and gated-model notes live in [docs/configuration.md](docs/configuration.md#local-hugging-face-embeddings). Use `reindex --force --all-models` to clear vectors from previous models.

## Recall controls

`local_memory_search` and `hermes local-memory search` accept a small set of optional controls. Default output stays compact.

| Control | Where | Effect |
|---|---|---|
| `diagnostics` | search tool, CLI `--diagnostics` | Adds `signals` and `evidence` metadata to each result. |
| `memory_kind` | search tool, CLI `--memory-kind` | Filters by `identity`, `knowledge`, `context`, or `instruction`. |
| `token_budget` | search tool, CLI `--token-budget N` | Caps the estimated token count of returned rows after deduplication. |
| `related_limit` | search tool, CLI `--related N` | Attaches 0 to 5 linked facts per hit. Default 0. |
| `historical` | search tool, CLI `--historical` | Includes superseded facts for past-state questions. |
| `as_of`, `belief_as_of` | search tool, CLI flags | Reads facts or beliefs as they stood at a given time. |
| `temporal_arm_weight` | config | Opt-in temporal boost for matching facts and sessions. Default `0.0`. |
| `adaptive_weights` | store option, CLI `--adaptive-weights` | Opt-in query-profile RRF weights for experiments. |

### Evidence and diagnostics

The `local_memory_search` tool adds four evidence fields at the top level of its JSON response, alongside `ok`, `mode`, `count`, `results`, and `untrusted_notice`:

- `evidence_tier`: `supported`, `related`, `none`, or `unjudged`.
- `abstention_reason`: `no_candidates`, `gate_dropped`, `relative_margin`, or `evidence_floor`. It is `null` when results survive.
- `candidate_count`: number of candidates considered.
- `top_signal`: highest fused signal, or `null` when no result has a score. It is a ranking heuristic without probability calibration.

CLI `search` output omits these top-level evidence fields. Use the tool or `trace` when you need that decision layer.

With `diagnostics=true`, each result row also includes:

- `signals`: semantic rank, keyword rank, graph rank, temporal match, vector/BM25/RRF/anchor/graph/temporal scores, and match score.
- `evidence`: source, source kind (`user`, `agent`, or `other`), validity flags (`valid`, `superseded`, `expired`, `flagged_stale`, `quarantined`, `pinned`), validity dates, provenance ids, `memory_kind`, `provenance_kind`, `source_span_start`, and `source_span_end`.

Duplicates are removed after ranking. Distinct facts, negation differences, and pinned human rules are preserved.

### Memory kinds and lifecycle

Every fact carries a `memory_kind` (`identity`, `knowledge`, `context`, `instruction`) and a `provenance_kind` (`turn`, `document`, `upsert`, `reflect`, `elaboration`, `consolidation`). Prefetch adds `Instructions:` and `Open questions:` sections under the untrusted-memory header, and `local_memory_profile` returns structured `sections`. Active `context` facts older than `context_ttl_days` (default 7) are soft-expired; opt-in decay (`lifecycle_decay_enabled`, default false) multiplies importance per kind. Cross-provenance conflicts never overwrite another source's fact while `reconciliation_cross_source_policy` is `uncertainty`. Use `hermes local-memory lifecycle --status` to inspect, and `--expire --yes` or `--decay --yes` to apply.

### Temporal and change queries

Search classifies each query as `general`, `historical`, `change`, or `date_range`. Temporal scoring uses `occurred_at`, `learned_at`, `valid_from`, and related dates. Invalid or out-of-range date expressions are ignored so they never stop a search.

When a change query runs with `historical=true` or `include_superseded=true`, `search_hybrid` adds superseded predecessors through `superseded_by` and marks them with `supersession_of`. The usual scope, trust, quarantine, and harmful-feedback checks still apply.

## Evaluation

The repository ships a deterministic evaluation harness and fixture. Run it against a temporary database, never the live Hermes profile.

```bash
python3 evals/recall_fixture.py --db ./local-memory-eval.db
python3 -m core.eval_recall --db ./local-memory-eval.db \
  --cases evals/recall_cases.json --warm-latency --json
```

The report covers recall@1/3/5/10, MRR, nDCG@10, negative pass rate, stale hit rate, duplicate rate, evidence coverage, tokens per recall, cold and warm latency, database size, and peak RAM. Cases include exact identifiers, semantic queries, temporal questions, updates, multi-hop links, conflicts, abstention, forgetting, scope isolation, and cross-session recall. See [docs/RECIPES.md](docs/RECIPES.md#7-run-the-recall-evaluation-baseline) for a walkthrough.

## Architecture

<p align="center">
  <img src="assets/architecture.svg" alt="local-memory architecture: one SQLite file, scoped memory, local-first storage, optional LLM features" width="900" />
</p>

<p align="center">
  <img src="assets/pipeline.svg" alt="local-memory retrieval pipeline: FTS5, optional vectors, graph, evidence gate" width="900" />
</p>

One SQLite file holds scoped facts, archived turns, summaries, optional vectors, graph links, and feedback. Hooks call the provider in process, and bounded maintenance jobs run on an in-process worker, so there is no separate daemon or scheduler. The schema is at v24. Full internals and option tables live in [docs/configuration.md](docs/configuration.md) and [docs/OPERATIONS.md](docs/OPERATIONS.md).

### Architecture flowchart

```mermaid
flowchart TD
    H[Hermes Agent<br/>Hooks + 7 default tools]:::entry --> P[local-memory provider<br/>In-process]:::core
    P --> C[Capture turns and facts<br/>Redact and resolve scope]:::read
    P --> R[Recall and search<br/>FTS5 + optional vectors + graph]:::read
    P -.-> W[Background worker<br/>Evolution, dream, consolidation, retention]:::opt
    P -. optional .-> E[Embedding endpoint<br/>BYOK or local model]:::opt
    P -. opt-in cold path .-> L[Hermes model provider<br/>session_summary_llm and llm_extraction]:::opt
    C & R & W --> D[(Single SQLite file<br/>schema v24 · WAL · 0600)]:::core
    R --> G[Evidence gate and diagnostics<br/>evidence_tier · abstention_reason · signals and evidence]:::result
    R --> B[Token budget and dedupe<br/>Pinned rules preserved]:::result
    G & B --> O[Results or prompt context]:::result
    T[Evaluation harness<br/>evals/recall_fixture.py + core.eval_recall]:::opt
    T -. temporary DB .-> D

    classDef entry fill:#fabd2f,stroke:#282828,color:#282828,font-weight:bold
    classDef core fill:#282828,stroke:#fabd2f,color:#fabd2f,stroke-width:2px
    classDef read fill:#3c3836,stroke:#83a598,color:#ebdbb2,stroke-width:2px
    classDef opt fill:#282828,stroke:#d3869b,color:#d3869b,stroke-width:2px
    classDef result fill:#b8bb26,stroke:#282828,color:#282828,font-weight:bold
    linkStyle default stroke:#a89984,stroke-width:2px
```

### Retrieval pipeline flowchart

```mermaid
flowchart TD
    Q[Incoming prompt or search]:::entry --> M{Entry point}:::core
    M -->|Prompt prefetch| T{{Trivial or empty?}}:::core
    T -->|Yes| Z[Skip prefetch]:::opt
    T -->|No| S[Resolve scope and history<br/>Classify temporal intent]:::core
    M -->|Explicit search| S2[Resolve scope<br/>Classify temporal intent]:::core
    S --> L[Lexical · FTS5 + LIKE fallback]:::read
    S --> V[Hybrid · FTS5 + vector candidates]:::opt
    S2 --> L
    S2 --> V
    L & V --> R[Rank with RRF and anchors<br/>Adaptive weights opt-in]:::core
    R --> A[Associative graph expansion<br/>Bounded fact_links hops]:::opt
    A --> B[Temporal boost<br/>temporal_arm_weight opt-in]:::opt
    B --> C[Select facts<br/>Scope, trust, quarantine, feedback]:::read
    C -->|Prompt prefetch| SS[Add session summaries and profile<br/>Prefetch only]:::read
    C -->|Explicit search| H{Change query}
    SS --> H
    H -->|include_superseded| P[Add superseded predecessors<br/>supersession_of]:::read
    H -->|Current state| F[Continue]:::read
    P --> F
    F --> E[Evidence gate and diagnostics<br/>evidence_tier · abstention_reason]:::core
    E --> D[Deduplicate and token budget<br/>Preserve distinct facts and pinned rules]:::read
    D -->|Nothing fits| N[Return no context]:::opt
    D -->|Content fits| O[Prefetch: inject context<br/>Search: return fact rows]:::result

    classDef entry fill:#fabd2f,stroke:#282828,color:#282828,font-weight:bold
    classDef core fill:#282828,stroke:#fabd2f,color:#fabd2f,stroke-width:2px
    classDef read fill:#3c3836,stroke:#83a598,color:#ebdbb2,stroke-width:2px
    classDef opt fill:#282828,stroke:#d3869b,color:#d3869b,stroke-width:2px
    classDef result fill:#b8bb26,stroke:#282828,color:#282828,font-weight:bold
    linkStyle default stroke:#a89984,stroke-width:2px
```

Prompt prefetch adds session summaries and the peer profile when they are relevant. Explicit search skips prefetch-only steps and returns fact rows plus the top-level evidence metadata.

## Schema v24

Schema v24 adds `memory_kind`, `provenance_kind`, `source_span_start`, `source_span_end`, and `derived_from` to `facts`, plus `memory_kind` to `observations`. Existing facts get a deterministic backfill: `user_pref` becomes `instruction`, `builtin-memory` and `builtin-import` become `document`, direct CLI writes (`cli`, `review-merge`, `restore`, `backfill`, `user`) become `upsert`, and everything else defaults to `knowledge` / `turn`. The diagram shows the core tables and a subset of their columns; `meta`, `schema_migrations`, `jobs`, `recall_metrics`, `scopes`, `session_scopes`, `workspaces`, `consolidation_runs`, and `pipeline_runs` also exist.

```mermaid
erDiagram
    SESSION_SUMMARIES ||--o{ EVENTS : "session_id"
    EVENTS ||--o{ OBSERVATIONS : "event_id"
    EVENTS ||--o{ FACTS : "source_event_id"
    FACTS ||--o{ FACT_LINKS : "source_fact_id"
    FACTS ||--o{ FACT_LINKS : "target_fact_id"
    FACTS ||--o| FACT_OUTCOMES : "fact_id"
    FACTS ||--o{ FACT_HISTORY : "fact_id"
    FACTS ||--o{ RETRIEVAL_FEEDBACK : "fact_id"
    FACTS ||--o{ EMBEDDINGS : "owner_id"

    SESSION_SUMMARIES {
        int id PK
        text session_id UK
        text title
        text summary
        int message_count
    }
    EVENTS {
        int id PK
        text session_id FK
        text turn_id
        text role
        text content_hash
        text scope_id
    }
    OBSERVATIONS {
        int id PK
        text session_id
        int event_id FK
        text text
        text type
        text status
        text valid_to
        text memory_kind
        int resolved_fact_id
    }
    FACTS {
        int id PK
        text text
        text category
        real importance
        real trust
        text valid_from
        text valid_to
        int superseded_by
        text trust_tier
        text memory_kind
        text provenance_kind
        int source_span_start
        int source_span_end
        text derived_from
    }
    FACT_LINKS {
        int id PK
        int source_fact_id FK
        int target_fact_id FK
        text relation
        real weight
        text valid_to
    }
    FACT_OUTCOMES {
        int fact_id PK
        text outcome_status
        text verified_by
    }
    FACT_HISTORY {
        int id PK
        int fact_id FK
        text action
        text new_text
    }
    RETRIEVAL_FEEDBACK {
        int id PK
        int fact_id FK
        text query
        text signal
    }
    EMBEDDINGS {
        text owner_type PK
        text owner_id PK
        text model PK
        int dim
        blob vector
    }
```

## Scopes and isolation

| Scope | Use |
|---|---|
| `global` | Durable facts visible to every project and session. |
| `project:<slug>` | Project-specific decisions and context. |
| `agent:<name>` | Subagent-private memory. |
| `task:<id>` | Cron or task-private memory. |

Reads include Global, the parent project, and the active agent or task scope. Writes stay isolated by default. Promote a scoped fact with `hermes local-memory promote-scope <fact-id> --to global`; provenance stays in `fact_history`.

## Inspectable by Design

<p align="center">
  <img src="assets/tui-preview.svg" alt="local-memory TUI Review Center: conflict, pending observations, feedback, and stale facts with resolution keys" width="900" />
</p>

<p align="center">
  <img src="assets/trace-preview.svg" alt="local-memory trace output with channels and scores" width="900" />
</p>

Use `trace`, `preview`, `quality`, `stats`, `health`, `review`, and the 7-tab TUI to inspect channels, scores, gates, conflicts, budgets, and health. `preview` shows the exact next-turn block with section budgets and exclusions.

## Operations

```bash
hermes local-memory search "query" --diagnostics --token-budget 400 --json
hermes local-memory trace "query" --json
hermes local-memory preview "query"
hermes local-memory review --limit 60 --json
hermes local-memory maintain --stale --dry-run
hermes local-memory doctor --json
hermes local-memory tui
```

The full command reference, TUI keys, review queue, stale lifecycle, evolution jobs, session removal, and health invariants live in [docs/OPERATIONS.md](docs/OPERATIONS.md). Configuration keys, embedding profiles, maintenance triggers, retention, and backups live in [docs/configuration.md](docs/configuration.md).

## Privacy, Security & Disclosure

- Memory data stays in `~/.hermes/local_memory.db` unless you export it or configure an embedding or LLM endpoint.
- Secrets are detected and replaced before storage. API keys are stored only as variable names, never as values.
- Optional embedding calls send only the text you query or store to the endpoint you configure.
- **Optional LLM features:** `session_summary_llm` defaults to `true`, so a redacted and capped session transcript is sent to the configured Hermes model provider when a session ends. `llm_extraction` defaults to `false`; when enabled, redacted and capped turn text is sent for structured observation extraction. Set either flag to `false` to avoid those calls.
- **Event retention:** `event_retention_days` and `max_events` both default to `0`, which keeps events forever. Recommended starting values are `90` days and `50000` events. `doctor` prints an advisory when both are unbounded.
- The database uses `0600` permissions, WAL, `PRAGMA secure_delete=ON`, and redaction before persistence. There is no telemetry and no remote configuration.
- Recall makes no LLM calls and no network calls beyond an explicitly configured embedding endpoint.
- The default tool surface stays at 7 tools. Opt-in `expose_operator_tools` adds read-only `local_memory_explain`, `local_memory_health`, and `local_memory_review`, plus `local_memory_feedback` (writes stored feedback) and `local_memory_improve` (can write because `dry_run` defaults to `false`).
- Report vulnerabilities privately per [SECURITY.md](SECURITY.md). The threat model is in [docs/THREAT_MODEL.md](docs/THREAT_MODEL.md).

## Checkout Development Setup

Use an isolated checkout and virtual environment. Never point tests at a live `~/.hermes` profile.

```bash
git clone https://github.com/zahidabdillahdev/local-memory.git
cd local-memory
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
ruff check .
python -m unittest discover -s tests
pytest -c tests/pytest.ini tests/
python tui.py --smoke-test
```

## Documentation

| Document | Contents |
|---|---|
| [llms.txt](llms.txt) | Agent onboarding and safety rules. |
| [docs/OPERATIONS.md](docs/OPERATIONS.md) | CLI and TUI reference, maintenance, review queue, stale facts, evolution, session removal, health checks. |
| [docs/configuration.md](docs/configuration.md) | Config keys, retrieval, embeddings, extraction, retention, backups. |
| [docs/RECIPES.md](docs/RECIPES.md) | Offline FTS5, Ollama, BYOK, isolation, Git sync, evaluation. |
| [docs/COMPATIBILITY.md](docs/COMPATIBILITY.md) | Hermes, Python, Textual, schema, and platform support. |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Repository invariants, required commands, testing rules. |
| [CHANGELOG.md](CHANGELOG.md) | Release history. |
| [MANIFESTO.md](MANIFESTO.md) | Design commitments. |

## Contributing

1. Read [CONTRIBUTING.md](CONTRIBUTING.md).
2. Work in a temporary checkout and virtual environment.
3. Run `ruff check .`, `python -m unittest discover -s tests`, `pytest -c tests/pytest.ini tests/`, and `python tui.py --smoke-test`.
4. Update [CHANGELOG.md](CHANGELOG.md), [llms.txt](llms.txt), and relevant docs for user-facing changes.

## License

MIT. See [LICENSE](LICENSE). `local-memory` is free and open source, with no account, quota, or mandatory cloud dependency.
