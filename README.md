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
  <img src="https://img.shields.io/badge/RELEASE-V1.3.0-fabd2f?style=for-the-badge&labelColor=282828" alt="Release v1.3.0" />
  <img src="https://img.shields.io/badge/PYTHON-3.10%2B-d5c4a1?style=for-the-badge&labelColor=282828" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/STORAGE-SQLITE-504945?style=for-the-badge&labelColor=282828" alt="SQLite" />
  <img src="https://img.shields.io/badge/LICENSE-MIT-d5c4a1?style=for-the-badge&labelColor=282828" alt="MIT License" />
</p>

<p align="center">
  <a href="#quick-install-hermes-users">Quick Install</a> ·
  <a href="#checkout-development-setup">Development Setup</a> ·
  <a href="#choose-your-mode-in-10-seconds">Modes</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#pipeline">Pipeline</a> ·
  <a href="#bounded-recall-and-maintenance">Bounded Recall</a> ·
  <a href="#cli--tui-reference">CLI &amp; TUI</a> ·
  <a href="#removing-a-session">Session Removal</a> ·
  <a href="#privacy-security--disclosure">Security</a>
</p>

**Free and open source (MIT). No cloud lock-in, quotas, or telemetry.**

`local-memory` is a local-first persistent memory provider for
[Hermes Agent](https://github.com/NousResearch/hermes-agent). One SQLite file
stores durable facts, redacted conversation turns, session summaries, optional
embeddings, graph links, and retrieval feedback. Recall is deterministic and
zero-LLM on the hot path. Local storage needs no cloud account, no vector
database, no daemon, and no model download; optional cold-path LLM features use
the configured Hermes model provider only when enabled (see the disclosure below).

It is built for people who want their agent to remember without handing memory
to a vendor. You own the file, every result is traceable, and every write goes
through duplicate, conflict, and quarantine checks.

- **7 default agent tools**: search, add, update, forget, outcomes, sessions, events.
- **<100 ms cold start**: measured on this codebase at about 88 ms for a recall in a fresh process and 61 ms for `doctor`; the default FTS5 path loads no `torch`, `numpy`, `rich`, or `textual`, and NumPy is imported lazily only for vector scoring when semantic recall is enabled.
- **Lightweight default install**: the base install declares only `textual`, `rich`, and `numpy`; PyTorch, Transformers, and Sentence-Transformers are opt-in through the `local-embeddings` extra, so FTS5-only and BYOK installs never download the local embedding stack.
- **Inspectable by design**: `trace`, `preview`, `quality`, `stats`, the `review` queue, and the 7-tab TUI expose channels, scores, gates, conflicts, and health; `preview` shows the exact next-turn block with section budgets and exclusions.
- **Portable**: JSONL/Markdown export and idempotent import for Git and dotfiles sync.

## Using an AI Agent?

Point your agent at the machine-readable onboarding file. It covers mode
selection, exact non-interactive commands, verification, a troubleshooting tree
for `doctor` output, and agent safety rules. Copy-paste prompt:

> Read
> https://raw.githubusercontent.com/zahidabdillahdev/local-memory/main/llms.txt
> and follow it to install, configure, and verify local-memory for my Hermes
> Agent. Prefer the zero-download FTS5 mode unless I explicitly ask for
> semantic recall.

- [llms.txt](llms.txt): agent onboarding, modes, commands, verification, troubleshooting, safety.
- [CONTRIBUTING.md](CONTRIBUTING.md): repository invariants and required commands for changing the repo.
- [docs/RECIPES.md](docs/RECIPES.md): copy-paste recipes for offline FTS5, Ollama, BYOK cloud, subagent/cron isolation, and Git/dotfiles sync.

## Quick Install (Hermes Users)

**Requirements:** Hermes Agent `>=0.21.6`. Python 3.10+ is used by the plugin;
Hermes manages its own runtime.

```bash
# 1. Install the plugin from the public repository
hermes plugins install https://github.com/zahidabdillahdev/local-memory

# 2. Start in the zero-download default: FTS5 + temporal + graph
hermes local-memory setup --embedding=fts-only --yes

# 3. Verify: fresh installs report 0 fail
hermes local-memory doctor --json
hermes local-memory stats --json
hermes local-memory status --json
```

`doctor --json` should report `status: ok` (or `warn`/`degraded` on a brand-new
home where the first-run database does not exist yet, or when a configured local
embedding cache has no importable backend) with **0 failures**. A mode switch
never rewrites your facts; only new embeddings use a new backend.

The default install stays lightweight: Hermes installs only the plugin's base
dependencies (`textual`, `rich`, and `numpy`). Local Hugging Face embeddings are
an optional extra and are not downloaded unless you explicitly opt in.

### Optional: semantic recall with your own key (BYOK)

BYOK uses any OpenAI-compatible `/v1/embeddings` endpoint. A preset fills the
base URL, a suggested model, and the key variable name. Hermes resolves that
key through its profile-aware secret scope (`agent.secret_scope.get_secret`);
the plugin never reads `.env` files or bare environment variables for
credentials, and the key is never stored in config.

```bash
export OPENROUTER_API_KEY="..."   # or your provider's variable
hermes local-memory setup --embedding=openai-compatible --preset=openrouter --yes
hermes local-memory doctor --json
hermes local-memory stats --json
```

If an endpoint is unreachable, times out, or has no key, recall falls back
gracefully to FTS5 + temporal + graph and `trace` / `quality` report the exact
fallback reason. Dimensions are fingerprinted: changing models is safe, and any
mismatch points to `hermes local-memory reindex --force` while preserving facts,
history, and links.

### Optional: local Hugging Face embeddings

`local-memory` supports open-weight SentenceTransformers models. The
model profile supplies the native vector width, context cap, and query/document
prompt or prefix; dimensions can be reduced only for MRL-capable profiles.

This mode needs the optional `local-embeddings` extra; the default install and
Hermes plugin enablement do not install PyTorch, Transformers, or
Sentence-Transformers. Install that extra in the Python environment that runs
the plugin before selecting local embeddings:

```bash
# From a checkout / owner-managed environment
python -m pip install -e ".[local-embeddings]"

# Or from an installed distribution
python -m pip install "hermes-local-memory[local-embeddings]"
```

Hermes-managed installations prepare only the plugin's declared base
dependencies; the plugin manager does not select plugin-only extras. Local
embeddings therefore need the optional stack supplied by the Python environment
that runs Hermes (for example an owner-managed deployment), or use FTS5/BYOK.
`doctor` and `setup` report missing optional packages without installing
anything, and FTS5/BYOK modes stay available without them.

```bash
hermes local-memory setup --embedding=huggingface \
  --model=BAAI/bge-small-en-v1.5 --dimensions=384 --dtype=float32 --yes
hermes local-memory reindex --force
```

Tested in the isolated `sbx` CPU environment:

| Model | Dim | Native context | Prompt/prefix behavior |
|---|---:|---:|---|
| `Qwen/Qwen3-Embedding-0.6B` | 1024 | 32K | `query` prompt; empty document prompt |
| `BAAI/bge-small-en-v1.5` | 384 | 512 | Empty prompts; optional query instruction |
| `BAAI/bge-base-en-v1.5` | 768 | 512 | Empty prompts; optional query instruction |
| `BAAI/bge-m3` | 1024 | 8192 | Empty prompts; dense path only |
| `Snowflake/snowflake-arctic-embed-l-v2.0` | 1024 | 8192 | `query` prompt; empty document prompt |
| `google/embeddinggemma-300m` | 768 | 2048 | `query` / `document` prompts (with prefix fallback); MRL |
| `nomic-ai/nomic-embed-text-v1.5` | 768 | 8192 | `search_query: ` / `search_document: ` prefixes; MRL |
| `nomic-ai/nomic-embed-text-v2-moe` | 768 | 512 | `query` / `passage` prompts (with prefix fallback); MRL |
| `intfloat/multilingual-e5-small` | 384 | 512 | `query: ` / `passage: ` prefixes |

All listed models are ungated and MIT/Apache-2.0 licensed, except
`google/embeddinggemma-300m`, which is gated under the Gemma license: accept
the license on Hugging Face and predownload it before enabling offline loading.
EmbeddingGemma requires bfloat16 or float32 (auto resolves to bfloat16 on MPS).
`embedding_dtype: auto` selects float32 on CPU and float16 on MPS; use
`float32` for CPU-only hosts. `embedding_trust_remote_code` is off by default
and must be enabled explicitly for models that require custom code.

Changing models is supported, but old-model vectors are scoped by model and are
ignored by the new model. Use `reindex --force --all-models` to clear every
stored model’s vectors before rebuilding the active model, or use a temporary
database when evaluating models side by side. The full model matrix and prompt
rules are in [docs/configuration.md](docs/configuration.md).

## Checkout Development Setup

Use an isolated checkout and virtual environment; never point tests at a live
`~/.hermes` profile.

```bash
# 1. Clone
git clone https://github.com/zahidabdillahdev/local-memory.git
cd local-memory

# 2. Create the development environment
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
# Optional local HF embeddings: python -m pip install -e ".[dev,local-embeddings]"

# 3. Run the same checks CI runs
ruff check .
python -m unittest discover -s tests
pytest -c tests/pytest.ini tests/
python tui.py --smoke-test

# 4. Optional: validate the plugin surface from the checkout
hermes plugins validate /path/to/local-memory --json
```

Every test uses temporary directories and temporary `HERMES_HOME` values; the
suite never touches a real profile database.

## Choose Your Mode in 10 Seconds

| Mode | Downloads | API keys | Works offline | Best for |
|---|---|---|---|---|
| **Zero-Download**<br/>FTS5 + temporal + graph | 0 MB | 0 | ✅ 100% | Default. Fast, private lexical + graph recall with zero setup. |
| **BYOK OpenAI-Compatible**<br/>`/v1/embeddings` | 0 MB | Your provider key | ❌ (needs endpoint) | Semantic recall with OpenRouter, OpenAI, Gemini, Voyage, Cohere, Jina, Mistral, Together, or local Ollama. Any OpenAI-compatible endpoint also works. |
| **Local Offline Embeddings**<br/>optional Hugging Face model | Optional `local-embeddings` extra + model download | 0 | ✅ 100% | Fully air-gapped semantic search when lexical recall is not enough. |

`none` means FTS5-only: no embedding endpoint is called at all. Switch modes at
any time with `hermes local-memory setup`; existing facts and history are
preserved.

## Architecture

<p align="center">
  <img src="assets/architecture.svg" alt="local-memory architecture: one SQLite file, scoped memory, local-first storage, optional LLM features" width="900" />
</p>

```mermaid
---
config:
  htmlLabels: false
  flowchart:
    curve: bumpY
    nodeSpacing: 26
    rankSpacing: 32
    wrappingWidth: 270
---
flowchart TD
    H[Hermes Agent<br/>Hooks + 7 default tools]:::entry --> P[local-memory<br/>In-process provider]:::core
    P --> W[Capture turns<br/>Archive events and apply rules]:::read
    P --> M[Memory tools<br/>Read and write scoped facts]:::read
    P -.-> J[Background worker<br/>Queued extraction and upkeep]:::opt
    W & M & J --> D[(Single SQLite file<br/>WAL · 0600 · schema v22)]:::core
    D --> R[Read within scope<br/>Global · project · agent · task]:::read
    R --> A[Automatic prefetch<br/>Facts, sessions and profile]:::read
    R --> S[local_memory_search<br/>Lexical or hybrid fact search]:::read
    A --> C[Prompt context<br/>Limited by character budget]:::result
    S --> E[Results and evidence tier<br/>Reason if no match]:::result

    classDef entry fill:#fabd2f,stroke:#282828,color:#282828,font-weight:bold
    classDef core fill:#282828,stroke:#fabd2f,color:#fabd2f,stroke-width:2px
    classDef read fill:#3c3836,stroke:#83a598,color:#ebdbb2,stroke-width:2px
    classDef opt fill:#282828,stroke:#d3869b,color:#d3869b,stroke-width:2px
    classDef result fill:#b8bb26,stroke:#282828,color:#282828,font-weight:bold
    linkStyle default stroke:#a89984,stroke-width:2px
```

The plugin owns no separate daemon or external scheduler. Hooks call it
in-process, and bounded maintenance jobs (dream, consolidation, evolution,
summaries, and retention) run on an in-process job worker started by the
provider. All durable state is one SQLite file with WAL and `0600` permissions.
Optional embeddings are external HTTP calls only when you configure them.

### Pipeline

```mermaid
---
config:
  htmlLabels: false
  flowchart:
    curve: bumpY
    nodeSpacing: 26
    rankSpacing: 32
    wrappingWidth: 270
---
flowchart TD
    Q[Incoming prompt]:::entry --> T{{Trivial or empty?}}:::core
    T -->|Yes| Z[Skip prefetch]:::opt
    T -->|No| S[Resolve scope and history<br/>Try local or BYOK embedding if enabled]:::core
    S --> L[Lexical · no query vector<br/>FTS5 with LIKE fallback]:::read
    S --> V[Hybrid · query vector available<br/>FTS5 + vector candidates]:::opt
    V --> F[Rank with RRF and anchors<br/>Apply signal gate]:::opt
    F --> G[Optional graph expansion<br/>Apply relative margin]:::opt
    L & G --> A[Select facts<br/>Check history, trust and mirrors]:::read
    S --> U[Find session summaries<br/>Load profile when relevant]:::read
    A & U --> K{{Any facts, sessions or profile?}}:::core
    K -->|No| N[Return no context]:::opt
    K -->|Yes| B[Include pins and linked facts<br/>Remove duplicates and fit to budget]:::read
    B -->|Nothing fits| N
    B -->|Content fits| C[Inject context<br/>Profile, facts and session evidence]:::result

    classDef entry fill:#fabd2f,stroke:#282828,color:#282828,font-weight:bold
    classDef core fill:#282828,stroke:#fabd2f,color:#fabd2f,stroke-width:2px
    classDef read fill:#3c3836,stroke:#83a598,color:#ebdbb2,stroke-width:2px
    classDef opt fill:#282828,stroke:#d3869b,color:#d3869b,stroke-width:2px
    classDef result fill:#b8bb26,stroke:#282828,color:#282828,font-weight:bold
    linkStyle default stroke:#a89984,stroke-width:2px
```

<p align="center">
  <img src="assets/pipeline.svg" alt="local-memory retrieval pipeline: FTS5, optional vectors, graph, evidence gate" width="900" />
</p>

Full pipeline internals: [docs/RECIPES.md](docs/RECIPES.md), [docs/configuration.md](docs/configuration.md), [docs/COMPATIBILITY.md](docs/COMPATIBILITY.md).

## Evidence tiers and abstention

`search_hybrid` and the `local_memory_search` tool return additive, deterministic
metadata derived from the signals already computed during retrieval:

| Field | Values | Meaning |
|---|---|---|
| `evidence_tier` | `supported` | Results exist and the top fused signal is strong enough to treat the answer as supported. |
|  | `related` | Results exist but are weaker; treat them as related context, not a confident answer. |
|  | `none` | No result survived; read `abstention_reason`. |
|  | `unjudged` | The query was empty/context-loading; no evidence decision was made. |
| `abstention_reason` | `no_candidates` | Nothing matched the query terms. |
|  | `gate_dropped` | Candidates existed but trust/feedback/score floors dropped them all. |
|  | `relative_margin` | Candidates were trimmed behind a stronger result. |
|  | `evidence_floor` | Candidates were seen but none cleared the evidence floor. |
| `candidate_count` | integer | Candidates considered before the final gate. |
| `top_signal` | float or null | Highest fused ranking signal among returned rows. **Heuristic ranking signal, not a calibrated probability.** |

These fields are additive: existing result keys and the 7 tool schemas do not
change. `trace` shows the underlying channels and gate decisions; `quality`
aggregates empty, gate-drop, fallback, and latency rates.

## BYOK embedding presets

`hermes local-memory setup --embedding=openai-compatible --preset=<name>` fills a
known endpoint, a suggested model, and the key variable. Explicit values always
win; Hermes resolves the named secret through its profile-aware secret scope.

| Preset | Endpoint | Suggested model | Key env |
|---|---|---|---|
| `openrouter` | `https://openrouter.ai/api/v1` | `openai/text-embedding-3-small` | `OPENROUTER_API_KEY` |
| `openai` | `https://api.openai.com/v1` | `text-embedding-3-small` | `OPENAI_API_KEY` |
| `gemini` | `https://generativelanguage.googleapis.com/v1beta/openai` | `gemini-embedding-001` | `GEMINI_API_KEY` |
| `voyage` | `https://api.voyageai.com/v1` | `voyage-3.5` | `VOYAGE_API_KEY` |
| `cohere` | `https://api.cohere.ai/compatibility/v1` | `embed-v4.0` | `COHERE_API_KEY` |
| `jina` | `https://api.jina.ai/v1` | `jina-embeddings-v3` | `JINA_API_KEY` |
| `mistral` | `https://api.mistral.ai/v1` | `mistral-embed` | `MISTRAL_API_KEY` |
| `together` | `https://api.together.xyz/v1` | `BAAI/bge-large-en-v1.5` | `TOGETHER_API_KEY` |
| `ollama` | `http://127.0.0.1:11434/v1` | `nomic-embed-text` | *(keyless)* |

`--embedding=none` selects offline FTS5. Fireworks, LM Studio, custom
OpenAI-compatible endpoints, and the legacy BytePlus ModelArk path remain
available through the same setup/config surface without being the primary
onboarding path.

## Scopes and isolation

| Scope | Use |
|---|---|
| `global` | Durable facts that should be visible to every project and session. |
| `project:<slug>` | Project-specific decisions and context. |
| `agent:<name>` | Subagent-private memory. |
| `task:<id>` | Scheduled/cron-task-private memory. |

Reads inherit Global + the parent project + the active agent/task scope;
writes stay isolated by default. Promote a useful scoped fact with
`hermes local-memory promote-scope <fact-id> --to global` (or `project:<slug>`);
provenance stays in `fact_history`.

## Bounded Recall and Maintenance

### Related links on explicit search

Explicit search can attach a bounded set of linked facts without changing the
default payload. Pass `related_limit` (0 to 5; default 0) to the
`local_memory_search` tool or `--related N` to `hermes local-memory search`.
Each hit may include up to N `related` entries with `direction`
(`outgoing`/`incoming`), `relation`, the neighbor's `id`, and a short `text`
snippet. Links stay within same-owner, same-scope visibility and respect active
link and temporal filters. The default `0` omits the field entirely, values are
clamped to 0 to 5, and automatic prefetch never injects related links.

### Count-or-time maintenance triggers

The provider runs two maintenance jobs through its in-process job worker:
`dream` (offline Zettelkasten link synthesis) and `consolidate` (Dream-lite
merge, contradiction, and representation maintenance). At provider
initialization, a count-or-time trigger wakes each job without duplicating an
already queued one:

| Key | Default | Trigger |
|---|---:|---|
| `dream_trigger_pending_facts` | `25` | New active facts since the last successful dream run |
| `dream_interval_hours` | `24` | Time fallback when the count trigger does not fire |
| `consolidation_trigger_pending_observations` | `50` | New candidate observations since the last successful consolidation run |
| `consolidation_interval_hours` | `24` | Time fallback when the count trigger does not fire |

Reaching the count threshold queues the job immediately. With a positive
threshold, the interval path stays idle when nothing new is pending; set the
threshold to `0` to restore interval-only scheduling. A failed consolidation
retries on the next interval even when nothing new is pending. Background runs
record `trigger_reason` (`count` or `interval`) in the job payload and stage
details, and `hermes local-memory status --json` and `health --json` expose the
latest value under `pipeline_runs.by_kind.<kind>.last_trigger_reason`.

### Bounded dream recall and observability

Each fact processed by `dream` recalls same-owner, same-scope peers through
FTS5 lexical recall, capped per fact by `dream_candidate_limit` (default
`200`). A value of `0`, an unavailable FTS5 index, or a fact with no searchable
terms falls back to the deterministic full active-peer scan. Existing
active-status, scope/owner isolation, pinned, negation, similarity, link-weight,
degree-cap, conflict, and duplicate guards still apply on both paths, and no
schema migration is required.

```bash
hermes local-memory dream --dry-run
hermes local-memory dream --dry-run --json
```

`dream` defaults to a read-only dry run that reports proposed links, conflicts,
duplicates, and stale candidates without writing to the database (no links,
Pending rows, cursor, or stage row). `--apply` commits the plan and advances
the cursor; `--full` scans all active facts instead of only facts after the
cursor. The human and `--json` outputs include `candidates_scanned` (peer
candidates evaluated) and the boolean `full_scan`; applied and background runs
persist the same metrics in `StageReport` details and
`pipeline_runs.details`.

### Review queue completeness and exact-duplicate cleanup

`hermes local-memory review --limit N` returns up to 5000 queue items (default
60). A queue with 235 pending observations is returned in full at
`--limit 500`. `--facts-limit` still caps at 2000 and conflict pair auditing keeps its automatic cap; an explicit
`--max-pairs` still truncates. `review --json` adds a top-level `limits` block
(`item_limit`, `requested_item_limit`, `item_limit_capped`, `max_item_limit`,
`facts_limit`, `requested_facts_limit`, `max_facts_limit`,
`facts_limit_capped`), `coverage.partial` continues to report any incomplete
scan or presentation, and human output warns when a requested limit is capped.
The TUI keeps its explicit 200-row rendering cap.

Review output includes deterministic `triage` groups derived from
`revalidate_observation_conflicts`: `stale_annotation`, `exact_duplicate`,
`annotated_conflict_candidate`, and `unannotated_pending_observation`. Groups
respect peer/workspace/scope filters and partition every scanned pending
observation; unannotated observations whose normalized text exactly matches an
active fact in their own boundary are exact duplicates. Stale-annotation and
exact-duplicate overlap is reported under `overlap`, and exact-duplicate
cleanup eligibility includes that overlap. Pending observation items carry
`triage_group`, `classification`, `cleanup_eligible`, and `duplicate_fact_id`,
and human output prints a triage line plus a cleanup hint when exact duplicates
exist. Candidate triage scans at most the newest 5000 observations and reports
`partial` when that bound is hit; review item limits and cleanup eligibility
are reported independently.

Exact-duplicate observations can be resolved with an explicit opt-in pass:

```bash
hermes local-memory maintain --observations --resolve-exact-duplicates --dry-run
hermes local-memory maintain --observations --resolve-exact-duplicates --yes \
  --by operator --reason "cleaned duplicate candidates"
```

Dry-run is the default, `--yes` is required to mutate, and `--dry-run` wins over
`--yes`; `--resolve-exact-duplicates` requires `--observations` (otherwise
exit 2). Apply resolves only candidate observations whose normalized text
exactly matches an active fact in the observation's own peer/workspace/scope
boundary: status becomes `resolved`, `resolved_fact_id` points at that active
fact, and `resolved_by`/`resolution_reason`/`resolved_at` record the actor
(default `cli-maintain`) and reason (a custom `--reason` is kept alongside the
active fact id appended as `exact duplicate of active fact #<id>`). It never
creates, supersedes, edits, or deletes facts, never approves or rejects
observations, never writes conflict-resolution rows, and clears conflict
annotations on resolved duplicates. Stale-annotation cleanup is unchanged
(`maintain --observations --yes` without the new flag clears stale annotations
only) and still runs alongside duplicate resolution when both are requested.
The observations action reports `duplicate_cleanup` and `resolved_duplicates`;
human output shows eligible/resolved counts and the actor.

### Stale fact lifecycle

Dream, review, and `maintain --stale` share one deterministic stale predicate
in `core/stale.py`: a fact is stale when its category is not `user_pref`,
`decision`, or `outcome`, `recall_count` is `0`, age since `created_at` is at
least 180 days, and `importance` is below `0.35`. Pinned facts are never
archived by the stale pass. Review still lists pinned stale facts as stale
items with only the `inspect` action, and dream leaves pinned facts out of its
report-only stale candidates. The stale pass has no automatic trigger in
dream, review loading, background jobs, or startup; it soft-archives facts only
when `maintain --stale --yes` is invoked explicitly.

Preview first; dry-run is the default and `--dry-run` wins over `--yes`:

```bash
hermes local-memory maintain --stale --dry-run
hermes local-memory maintain --stale --dry-run --json
```

Each pass scans up to 5000 active facts (lowest ids first) and reports
`facts_scanned`, `facts_total`, and `partial` so any bounded scan is visible.
Eligible facts are listed with a short reason (never recalled, age,
importance), and the human output prints scan coverage, eligible and archived
counts, skip counts with readable labels, pinned ids, one line per eligible
fact, and a `partial` marker when the scan is bounded; dry runs end with the
standard `dry run` footer. `skipped_counts` and
`skipped_ids_by_reason` group the rest under `pinned`, `protected_category`,
`too_young`, `recalled`, and `importance_too_high`; the thresholds are `180`
days and `0.35`. In `--json`, the report sits under `actions.stale` with
`ok`, `thresholds`, `scan_limit`, `eligible`, `eligible_ids`, `eligible_count`,
`skipped`, `skipped_counts`, `skipped_total`, `skipped_ids_by_reason`,
`archived`, `archived_ids`, `archived_count`, `skipped_at_apply`, `errors`,
`actor`, `reason`, `would_archive`, and the
`dry_run`/`apply`/`applied`/`read_only` flags.

Apply with an explicit actor and optional reason:

```bash
hermes local-memory maintain --stale --yes
hermes local-memory maintain --stale --yes --by operator --reason "quarterly cleanup"
```

Apply re-verifies each fact's eligibility under the store lock and a
`BEGIN IMMEDIATE` transaction immediately before archiving it; facts that
changed so they no longer qualify are listed in `skipped_at_apply`. Only
eligible non-pinned facts are archived, through the existing soft-forget path
(`forget_fact(hard=False, allow_pinned_override=False)`): `valid_to` is set and
the row stays recoverable, fact embeddings are deleted, and `fact_history`
records `action="forget"` with `actor` (default `cli-maintain`) and `reason`
(default `stale archive`; a custom `--reason` is recorded) metadata.
Non-eligible facts are untouched, repeated runs are idempotent, and the schema
stays at v22. Human output on apply also lists archived ids and prints
changed-fact skips as `stale changed #<id>:<reason>`. Archived facts can be
recovered with
`hermes local-memory restore <fact_id>`, which returns the fact to active
status, records `restore` history, and refreshes its embedding when an embedder
is configured (`embedding_queued`; otherwise the restore reports
`needs_embedding: true`).

Without `--stale`, existing `maintain` behavior is unchanged. `--by` and
`--reason` work with `--stale` and with the existing
`--observations --resolve-exact-duplicates` cleanup; using either with any
other `maintain` selection exits with code 2.

### Post-write evolution coverage and observability

Provider, CLI, and core fact-create and supersede paths share one background
enqueue helper, `core/evolution.py: enqueue_fact_evolution`. It checks
`proactive_evolution_enabled` (default `true`), queues one `evolve_fact` job
for each newly written fact only when it is active, non-pinned, and
non-quarantined, keeps the payload `{fact_id, source_session_id, scope}`, and
keeps evolution background-only: writes do not generate evolution links inline,
and the job handler still skips pinned, retired, or quarantined facts. Enqueue
failures log a warning and never fail the already-committed fact write.
Coverage includes provider add/update, record-outcome, auto-capture, built-in
`MEMORY.md` add/replace, extraction/Mem0 resolution, approval flows, CLI `add`,
`record-outcome`, `resolve` lesson promotion, `approve`, `import-builtin`,
`review --merge --yes`, and `import`, plus the core outcome, learning, merge,
and import helpers. Duplicates, no-ops, dry-runs, read-only commands,
rejected/pending/quarantined observations, already-retired imports, pinned
facts, review keep/coexist, consolidation contradiction supersedes,
restore/unsupersede, and `maintain --links-backfill` queue no new jobs; there is
no automatic backfill of older facts. `import --json` summaries and applied
`review --merge --yes --json` results include an `evolution_queued` count.

In the TUI, `proactive_evolution_enabled` governs add, edit, observation
approval, session-learning promotion, and Review actions. With the default or
`true`, each new active fact queues one evolution job; with `false`, no jobs are
queued. Pinned facts are always skipped. The Review detail pane shows triage
metadata and exact-duplicate targets when present. The Health detail pane adds
an `Evolution` section with `evolve_fact` job counts, link totals,
`facts_with_history`, and the latest timestamp; missing values render as `-`.
Existing review actions, keybindings, empty and partial states, health lines,
cache behavior, and the 200-row Review cap are unchanged.

Evolution health is read-only and adds no schema or config changes (schema
stays v22):

```bash
hermes local-memory stats --json    # top-level evolution
hermes local-memory health --json   # evolution + job_health.evolve_fact
```

`evolution` reports `jobs` (`{queued, running, done, failed}` for
`evolve_fact`), `links_by_relation` (active `origin="evolution"` links by
relation; `related`, `refines`, `supports`, and `mitigates` are always
present), `facts_with_history` (distinct fact ids with
`fact_history.action="evolve"`), `latest_at` (latest history or finished `done`
job timestamp; `null` when none), and `latest_history_at` /
`latest_job_finished_at`. `local_memory_stats` (backward-compatible handler) and
the opt-in `local_memory_health` operator tool include `evolution`, and
`local_memory_stats` also carries `job_health.evolve_fact`. Existing keys and
human output are unchanged.

Full option tables live in [docs/configuration.md](docs/configuration.md).

## Inspectable by Design

The TUI and trace output are generated headlessly from a seeded demo database
using the real widgets and rendering paths.

<p align="center">
  <img src="assets/tui-preview.svg" alt="local-memory TUI Review Center: conflict, pending observations, feedback, and stale facts with resolution keys" width="900" />
</p>

<p align="center">
  <img src="assets/trace-preview.svg" alt="local-memory trace output with channels and scores" width="900" />
</p>

## CLI & TUI reference

| Command | What it does |
|---|---|
| `doctor [--json] [--fix] [--fix-orphans]` | Read-only diagnostics for runtime, release metadata, foreign keys, embedding backend, and database health. `--fix` repairs permissions/checksums/side rows; `--fix-orphans` explicitly removes orphan `event_chunks`. |
| `stats [--json]` | Storage/schema sizes, memory breakdown, scopes, embedding coverage, feedback, top-recalled facts, and read-only health invariants; `--json` adds top-level `evolution` counters. |
| `compact [--dry-run] [--vacuum] [--json]` | Remove orphan embeddings, optimize FTS5, checkpoint WAL, `PRAGMA optimize`, optional `VACUUM`. |
| `maintain [--jobs] [--events] [--provenance] [--observations] [--resolve-exact-duplicates] [--stale] [--by ACTOR] [--reason TEXT] [--links-backfill] [--limit N] [--drift-audit] [--dry-run] [--yes] [--json]` | Preview (default) or apply explicit retention/cleanup: prune finished jobs, prune old/overflow events with summaries preserved, clear provenance refs whose target row was purged, revalidate pending observation conflict annotations (clearing only stale targets), optionally resolve exact-duplicate observations with `--observations --resolve-exact-duplicates`, preview or soft-archive stale facts with `--stale` (pinned facts skipped; `--by`/`--reason` select the audit actor and reason), backfill FTS-only evolution links idempotently, and run the read-only version/schema drift audit. `--by`/`--reason` require `--stale` or `--observations --resolve-exact-duplicates`. |
| `dream [--dry-run\|--apply] [--full] [--json]` | Deterministic offline Zettelkasten pass: propose/apply links, queue conflict and duplicate audits, and report stale candidates. The default dry run is read-only; results and applied stage details report `candidates_scanned` and `full_scan`. |
| `consolidate [--dry-run]` | Run Dream-lite consolidation: merge near-duplicates, queue contradiction audits, optionally decay, and refresh the peer representation. |
| `session list\|show\|purge` | List/inspect archived sessions. `purge` is a read-only dry run by default; `--yes` performs the hard delete, `--include-facts` also removes facts sourced from or referenced by the session, and `--json` reports counts for every affected table. |
| `trace <query> [--json]` | Per-channel score breakdown, gate decisions, fallback/embedding status. |
| `preview [query] [--scope SCOPE] [--budget CHARS] [--session ID] [--historical] [--json] [--raw]` | Read-only, terminal-width-aware preview of the exact next-turn prefetch block plus per-section budget bars, historical-gate, active/retired, exclusion and omission diagnostics. Empty query previews the baseline profile + pinned rules. `--raw` prints the verbatim block exactly as sent to the LLM. |
| `quality [--json]` | Recall quality metrics, current-mode sample/latency/cold-warm metrics, historical fallback rate, feedback counts, fact-level open conflicts, and pending observation conflicts. |
| `review [--limit N] [--facts-limit N] [--max-pairs N] [--json]` | Read-only Review Center queue: pending observations/lessons with deterministic triage groups, conflict pairs, harmful feedback, and stale facts. `--limit` accepts up to 5000 queue items (default 60); `--facts-limit` caps at 2000; conflict pair auditing keeps its automatic cap unless `--max-pairs` is given. `--merge ITEM_ID --text-file PATH` previews (default) or, with `--yes`, atomically merges a pending observation into one new fact that supersedes its target; actor `cli-review`. |
| `backup [--force] [--list] [--verify [FILE]] [--restore FILE] [--to PATH\|--replace] [--dry-run] [--yes]` | Create, list, verify, or restore a checksum-verified SQLite backup. Restore is a dry run by default; `--replace` needs `--yes` and a verified pre-restore safety backup. |
| `search <query> [--related N] [--json]` | FTS5 lexical search, plus semantic recall when enabled, with scopes, temporal filters, and evidence metadata. `--related N` attaches 0 to 5 bounded linked facts per hit (opt-in; default 0). |
| `export [--format jsonl\|markdown] [--output PATH] [--redact-secrets] [--redact-pii]` | Deterministic 0600 export for Git/dotfiles sync. `--redact-pii` masks personal identifiers in export output and logs only, never in the database. |
| `import PATH [--dry-run] [--conflict-policy POLICY]` | Idempotent JSONL import with explicit conflict policy (`skip`, `stage`, `overwrite`; default `stage`). |
| `tui` | 7-tab terminal UI: Review, Facts, Sessions, Pending, Health, Trash, Context Preview. |
| `setup [--embedding ...] [--preset ...]` | Configure FTS5/BYOK/local embedding modes. |
| `scopes`, `promote-scope`, `list`, `reindex`, `forget`, `restore` | Operator workflows. |

The TUI opens on Facts with seven numbered tabs: `1` Review, `2` Facts, `3`
Sessions, `4` Pending, `5` Health, `6` Trash, and `7` Context Preview. Use
arrows to move, `/` to search, `?` for help, and `q` to quit. In Review, `k` and
`K` keep the left or right fact, `b` marks both valid, `A` archives a stale or
harmful fact, and `a`/`x` approve or reject pending observations. In the Context
tab, type a query and press Enter (or `ctrl+r`) to render the exact next-turn
prefetch block, budget bars, historical gate, and selection/exclusion reasons.
The budget field defaults to `prefetch_char_limit` and can be edited per preview.
The Review detail pane displays triage metadata and exact-duplicate targets,
and the Health tab includes an Evolution section for background evolution jobs,
links, history, and latest activity. The Review and Pending tabs keep their
explicit 200-row rendering cap; use the CLI `review --limit N` for larger
queues.

`hermes local-memory backup --restore latest` prints a restore plan without
writing. Add `--to ./restored.db --yes` to write a side copy, or `--replace
--yes` to swap the live database after a verified safety backup. Close Hermes
first: the restore refuses while any process holds the database file.

## Removing a session

Inspect the archive before deleting anything:

```bash
hermes local-memory session list
hermes local-memory session show <session_id>
```

`session purge` is a read-only dry run by default. It reports counts for every
affected table and exits without writing:

```bash
hermes local-memory session purge <session_id>
hermes local-memory session purge <session_id> --json
```

Add `--yes` to perform the deletion. This removes the session's events, event
chunks, summary, observations, session scopes, learnings, learning watermarks,
session-linked jobs, embeddings, and matching FTS entries:

```bash
hermes local-memory session purge <session_id> --yes
```

Durable facts are kept by default. `--include-facts` also removes facts sourced
from the session or linked through `session_learnings.fact_id`, together with
their history, links, outcomes, embeddings, FTS rows, and retrieval feedback:

```bash
hermes local-memory session purge <session_id> --yes --include-facts
```

`recall_metrics` rows are retained. They contain query hashes, query lengths,
timings, counts, and modes, with no raw query text or session identifier.
`retrieval_feedback` has no session identifier; it is removed only for facts
deleted with `--include-facts`. After a large purge, run
`hermes local-memory compact` to reclaim disk space.

### Troubleshooting session removal

Some hosts, including Hermes Desktop's lifecycle guard, scan commands and
referenced scripts for direct database paths. Use the official
`hermes local-memory session ...` commands rather than ad-hoc Python heredocs or
one-off scripts that open `local_memory.db` directly. The CLI resolves the
active profile, defaults to dry-run, and keeps the operation auditable.

### `stats` health invariants

`hermes local-memory stats` includes a fast, read-only `health` section in
JSON and human output:

- `orphaned_embeddings`: embedding rows whose fact no longer exists (fixed by `compact`).
- `dangling_links`: active graph links pointing at missing or inactive facts.
- `duplicate_active_facts`: exact normalized-text duplicates in the same scope.
- `fts_row_mismatch`: difference between fact rows and the FTS5 indexed-document count.
- `dangling_source_events`, `dangling_observation_facts`, `dangling_observation_events`: provenance references whose target event/fact was purged; preview cleanup with `maintain --provenance --dry-run`.
- `healthy`: true only when all counts above are zero.

## Security & performance guarantees

- **Single file, `0600`:** SQLite with WAL, `PRAGMA secure_delete=ON`, redaction before persistence.
- **Zero telemetry:** no analytics, remote config, accounts, or phone-home behavior.
- **Zero-LLM hot path:** recall makes no LLM calls and no network calls beyond an explicitly configured embedding endpoint.
- **Optional LLM cold path:** session summaries use the configured Hermes model provider by default (`session_summary_llm: true`); LLM extraction is off by default (`llm_extraction: false`). Set both to `false` for no LLM calls.
- **Seven default agent tools:** the default tool surface stays at seven; operator features stay in the CLI/TUI. Opt-in `expose_operator_tools` adds explain/improve/feedback plus read-only health and review state.
- **Lightweight imports:** no heavy ML/TUI imports on plugin, remember, or status paths, and the default FTS5 recall path stays free of them; Rich is lazy-loaded only for human-rich CLI rendering, and NumPy loads only when semantic recall scores vectors.
- **<100 ms cold start:** measured on this codebase during recent QC: about 88 ms for recall and 61 ms for `doctor` in fresh processes; single SQLite file and no daemon.
- **Portable:** no vendor identity, absolute paths, or benchmark data in committed files.
- **Quiet writes:** cron runs, scheduled heartbeats, and gateway notification turns are skipped; oversized turns are split at paragraph/sentence/word boundaries instead of raw mid-word slices.

## Privacy, Security & Disclosure

- Memory data stays in `~/.hermes/local_memory.db` unless you export it or configure an embedding or LLM endpoint.
- Secrets are detected and replaced before storage; API keys are never written to `local_memory.json`.
- Optional embedding calls send only the text you query/store to the endpoint you configure.
- **Optional LLM features:** with `session_summary_llm` (default `true`), a redacted/capped session transcript is sent to the configured Hermes model provider when a session ends. With `llm_extraction` (default `false`), redacted/capped turn text is sent for structured observation extraction. Set either flag to `false` to avoid those provider calls.
- **Event retention:** `event_retention_days` and `max_events` default to `0`, which keeps events forever. Recommended values are `90` days and `50000` events; `doctor` prints an advisory when both are unbounded.
- No background upload, no analytics, no remote configuration.
- Security policy and threat model: [SECURITY.md](SECURITY.md), [docs/THREAT_MODEL.md](docs/THREAT_MODEL.md).
- Report vulnerabilities privately per [SECURITY.md](SECURITY.md); do not include live secrets or memory contents in issues.

## Contributing

1. Read [CONTRIBUTING.md](CONTRIBUTING.md) for repository invariants, required commands, testing rules, and change guidelines.
2. Work in a temp checkout/venv; never point tests at `~/.hermes`.
3. Run `ruff check .`, `python -m unittest discover -s tests`, `pytest -c tests/pytest.ini tests/`, and `python tui.py --smoke-test`.
4. Release/packaging changes additionally run `python -m build` and a clean-venv wheel smoke install.
5. Update [CHANGELOG.md](CHANGELOG.md), [llms.txt](llms.txt), and relevant docs for user-facing changes.

Contributor setup: [CONTRIBUTING.md](CONTRIBUTING.md). Compatibility: [docs/COMPATIBILITY.md](docs/COMPATIBILITY.md). Configuration: [docs/configuration.md](docs/configuration.md).

## License

MIT. See [LICENSE](LICENSE). `local-memory` is free and open source, with no
account, quota, or mandatory cloud dependency.
