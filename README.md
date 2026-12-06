<p align="center">
  <img src="assets/icon.svg" alt="local-memory icon" width="104" />
</p>
<p align="center">
  <img src="assets/banner-ascii.svg" alt="local-memory" width="620" />
</p>
<h1 align="center">local-memory</h1>
<p align="center">
  Local-first persistent memory for Hermes Agent · One SQLite file, zero cloud
</p>
<p align="center">
  <img src="https://img.shields.io/badge/RELEASE-V1.0.2-fabd2f?style=for-the-badge&labelColor=282828" alt="Release v1.0.2" />
  <img src="https://img.shields.io/badge/PYTHON-3.10%2B-d5c4a1?style=for-the-badge&labelColor=282828" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/STORAGE-SQLITE-504945?style=for-the-badge&labelColor=282828" alt="SQLite" />
  <img src="https://img.shields.io/badge/LICENSE-MIT-d5c4a1?style=for-the-badge&labelColor=282828" alt="MIT License" />
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#choose-your-mode-in-10-seconds">Modes</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#pipeline">Pipeline</a> ·
  <a href="#using-an-ai-agent">AI Agent</a> ·
  <a href="#cli-reference">CLI</a> ·
  <a href="#privacy-security--disclosure">Privacy</a> ·
  <a href="#contributing">Contributing</a>
</p>

**100% Free & Open Source (MIT) — No Cloud Lock-in, No Quotas, No Telemetry.**

`local-memory` is a local-first persistent memory provider for
[Hermes Agent](https://github.com/NousResearch/hermes-agent). One SQLite file
stores durable facts, redacted conversation turns, session summaries, and
optional embeddings. Retrieval is deterministic, inspectable, and requires no
cloud service, vector database, or external LLM call on the hot path.

It is designed for people who want their agent to remember things without
handing their memory to a vendor: everything is a file you own, every query is
traceable, and every write is reviewable.

## Using an AI Agent?

Point your agent at the machine-readable onboarding file — it covers mode
selection, exact non-interactive commands, verification, a `doctor`-output
troubleshooting tree, and agent safety rules. Copy-paste prompt:

> Read
> https://raw.githubusercontent.com/zahidabdillahdev/local-memory/main/llms.txt
> and follow it to install, configure, and verify local-memory for my Hermes
> Agent. Prefer the zero-download FTS5 mode unless I explicitly ask for
> semantic recall.

- [llms.txt](llms.txt) — agent onboarding: modes, commands, verification, troubleshooting, safety.
- [AGENTS.md](AGENTS.md) — repository invariants and commands for coding agents.
- [docs/RECIPES.md](docs/RECIPES.md) — copy-paste recipes for offline FTS5, Ollama, BYOK cloud, subagent/cron isolation, and Git/dotfiles sync.

## Choose Your Mode in 10 Seconds

| Mode | Downloads | API keys | Works offline | Best for |
|---|---|---|---|---|
| **Zero-Download**<br/>FTS5 + temporal + graph | 0 MB | 0 | ✅ 100% | Default. Fast, private lexical + graph recall with zero setup. |
| **BYOK OpenAI-Compatible**<br/>`/v1/embeddings` | 0 MB | Your provider key | ❌ (needs endpoint) | Semantic recall with OpenRouter, OpenAI, Gemini, Voyage, Cohere, Jina, Mistral, or local Ollama. Any OpenAI-compatible endpoint also works. |
| **Local Offline Embeddings**<br/>optional Qwen3 model | Model download | 0 | ✅ 100% | Fully air-gapped semantic search when lexical recall is not enough. |

Switch modes at any time with `hermes local-memory setup`. The database and
existing facts are never rewritten by a mode change; only new embeddings use
the new backend.

## Quickstart

**Requirements:** Hermes Agent `>=0.21.6`, Python `3.10+`. The plugin needs
`textual` and `rich`, which Hermes installs for you.

```bash
# 1. Install the plugin (public repo, or a local checkout path)
hermes plugins install https://github.com/zahidabdillahdev/local-memory

# 2. Pick a mode (or keep the zero-download default)
hermes local-memory setup --embedding=none

# 3. Check that everything is healthy
hermes local-memory doctor
hermes local-memory status
hermes local-memory stats

# 4. Browse the same SQLite file in the TUI
hermes local-memory tui
```

### Maintenance commands

`stats` is an instant, read-only overview of the SQLite file and retrieval
health: DB/WAL/SHM sizes, journal mode, `0600` status, schema v21, active vs.
deprecated facts, entities, graph edges, events, summaries, per-scope counts,
embedding coverage, helpful/harmful/stale feedback, and top-recalled facts
(redacted and truncated). Use `--json` for automation.

`compact` is safe SQLite housekeeping: it removes orphaned fact embeddings,
optimizes FTS5 segments, checkpoints the WAL passively, and runs
`PRAGMA optimize`; add `--vacuum` for a full rebuild. `--dry-run` reports what
would change without touching the database, and a locked database is reported
gracefully instead of crashing.

```bash
hermes local-memory stats --json
hermes local-memory compact --dry-run
hermes local-memory compact --vacuum
```

### Provider presets

`hermes local-memory setup --embedding=openai-compatible --preset=<name>` fills
the endpoint, a suggested model, and the API-key variable name. Keys are read
from the environment (or `$HERMES_HOME/.env`); configuration stores only the
variable *name*.

| Preset | Endpoint | Suggested model | Key env |
|---|---|---|---|
| `openrouter` | `https://openrouter.ai/api/v1` | `openai/text-embedding-3-small` | `OPENROUTER_API_KEY` |
| `openai` | `https://api.openai.com/v1` | `text-embedding-3-small` (or `-3-large`) | `OPENAI_API_KEY` |
| `gemini` | `https://generativelanguage.googleapis.com/v1beta/openai` | `gemini-embedding-001` (or `text-embedding-004`) | `GEMINI_API_KEY` |
| `voyage` | `https://api.voyageai.com/v1` | `voyage-3.5` (or `voyage-code-3`) | `VOYAGE_API_KEY` |
| `cohere` | `https://api.cohere.ai/compatibility/v1` | `embed-v4.0` | `COHERE_API_KEY` |
| `jina` | `https://api.jina.ai/v1` | `jina-embeddings-v3` | `JINA_API_KEY` |
| `mistral` | `https://api.mistral.ai/v1` | `mistral-embed` | `MISTRAL_API_KEY` |
| `ollama` | `http://127.0.0.1:11434/v1` | `nomic-embed-text` (or `bge-m3`) | none (local) |

`together`, `fireworks`, `lmstudio`, and any custom OpenAI-compatible
endpoint work through the same flags; pass `--model`/`--base-url` to override
the preset defaults. Override a preset's model with `--model <id>`.

If the endpoint is unreachable, times out, or has no key, recall falls back
deterministically to FTS5 + temporal + graph and names the reason in `trace` /
`quality`. After changing models, a dimension mismatch is reported by `doctor`
with the exact `reindex --force` fix; facts, history, and links are preserved.

For a checkout-based development setup:

```bash
git clone <repo-url> local-memory
cd local-memory
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/python -m unittest discover -s tests
.venv/bin/python tui.py --smoke-test
```

`local-memory` keeps the default agent tool surface at **seven tools**:
`add`, `record_outcome`, `search`, `search_sessions`, `search_events`,
`update`, `forget`. Everything else is operator surface — CLI, TUI, and the
opt-in `expose_operator_tools` handlers (`explain`, `improve`, `feedback`) —
so the model sees a small, stable contract.

## Architecture

```mermaid
flowchart LR
    subgraph Modes["3 pluggable retrieval modes"]
        direction TB
        M1["Zero-Download<br/>FTS5 + temporal + graph"]
        M2["BYOK /v1/embeddings<br/>OpenRouter · OpenAI · Gemini · Voyage · Cohere · Jina · Mistral · Ollama"]
        M3["Local offline embeddings<br/>optional Qwen3 · air-gapped"]
    end
    DB[("SQLite file<br/>WAL · 0600<br/>facts · events · summaries<br/>FTS5 · vectors · feedback")]
    SC["Scoped isolation<br/>global · project: · agent: · task:"]
    OPS["CLI · 5-tab TUI · export / import<br/>trace · quality · feedback"]
    Modes --> DB
    DB --- SC
    DB <--> OPS
```

Full-size diagram: [assets/architecture.svg](assets/architecture.svg).

- **One file, portable.** Facts, events, summaries, FTS5 indexes, vectors, and
  feedback live in a single SQLite database (`local_memory.db`) with WAL,
  `0600` permissions, verified backups, and transactional migrations.
- **Three retrieval modes, pluggable.** Zero-download FTS5, BYOK
  `/v1/embeddings`, or optional local embeddings — all through one recall
  pipeline.
- **Scoped isolation for agents and cron.** `global`, `project:<slug>`,
  `agent:<name>`, and `task:<id>` namespaces keep subagent and scheduled-run
  memory separate; they read Global + parent project + their own scope and
  never leak across siblings.
- **Deterministic hot path.** Recall is zero-LLM and bounded: FTS5/BM25,
  optional vectors, graph links, temporal windows, and retrieval feedback fuse
  through RRF, then evidence/abstention gates pack a budgeted context block.
- **Operator-first.** A Rich CLI with stable `--json`, a keyboard-driven
  Textual TUI, a trace inspector, quality reporting, and lossless
  export/import.

## Pipeline

```mermaid
flowchart LR
    Q["Query"] --> HOT["Hot path · every turn<br/>zero LLM"]
    subgraph HOT2["Deterministic recall"]
        direction LR
        C["Candidate pools<br/>FTS5 · vector · graph · temporal · feedback"] --> RRF["RRF fusion<br/>calibrated"] --> G["Evidence gates<br/>abstention-aware"] --> T["Trace<br/>optional"]
    end
    HOT --> HOT2
    T --> CTX["Bounded context block<br/>L1 cards + L2 turn evidence"]
    COLD["Cold path · opt-in, explicit"] --> IMP["improve<br/>gated distillation"]
    COLD --> CONF["conflict staging<br/>Pending review"]
    COLD --> CON["consolidate<br/>dedupe · profile"]
    COLD --> DREAM["dream<br/>offline zettelkasten"]
    COLD --> IO["export / import<br/>JSONL · Markdown"]
```

Full-size diagram: [assets/pipeline.svg](assets/pipeline.svg).

- **Hot path:** deterministic fusion and gates; no model calls and no network
  calls. `trace` records channels, scores, gate reasons, and the exact feedback
  modifier when you ask for it.
- **Cold path:** explicitly triggered operator work — gated distillation,
  conflict staging into the Pending queue, consolidation, dreaming, and
  portable export/import. Nothing in the cold path runs on recall.

## Key features

- **Bi-temporal recall.** Ask what was true at a point in time with
  `--as-of` / belief-time filters; superseded facts keep reversible lineage.
- **Conflict staging, never silent clobbering.** Duplicate mentions reinforce
  trust; ambiguous contradictions wait in `3 Pending` for review. Imported
  conflicts follow the same rule (`--conflict-policy stage` by default).
- **Gated `improve`.** Sessions distill into reviewable
  `session_learnings`; candidates enter Pending with watermark-based
  idempotency and per-session provenance.
- **`trace` and `quality`.** Inspect why a query returned what it did, then
  track recall quality: empty rate, gate-drop rate, latency, stale facts, open
  conflicts, pending lessons, and feedback counts.
- **Scoped subagent and cron isolation.** `agent:<name>` and `task:<id>`
  writes stay isolated by default; `promote-scope` lifts a useful finding into
  `global` or a project scope with provenance preserved in `fact_history`.
- **Portable export and import.** Lossless JSONL (metadata header +
  `fact`/`link`/`outcome`/`session_learning` records) and readable Markdown;
  `0600` output, idempotent re-import, scope override, and dry-run.
- **Retrieval feedback.** Helpful / unhelpful / harmful / stale signals apply a
  bounded, deterministic ranking modifier (−0.09…+0.09; harmful is suppressed)
  and surface in trace and quality.
- **5-tab TUI.** Facts, Sessions, Pending, Health, Trash — with scope switcher,
  link/outcome detail, trace inspector, doctor pane, and quick feedback keys.
- **Graceful fallback, safe model switches.** If a BYOK/Ollama endpoint is
  unreachable, times out, or has no key, recall deterministically falls back to
  FTS5 + temporal + graph; `trace`/`quality` name the fallback reason. A
  dimension mismatch after switching models is flagged by `doctor` with the
  exact `reindex --force` fix while facts, history, and links stay intact.
- **Portable sync.** Deterministic JSONL export/import keeps a Git or dotfiles
  backup in sync (see [docs/RECIPES.md](docs/RECIPES.md)).
- **Previewable and inspectable.** The screenshots below are real headless
  captures rendered from a seeded temporary database: no mockups, no personal
  data.

## Inspectable by Design

Real headless captures of the shipped UI and CLI (Gruvbox theme, generic demo
data):

| 5-tab TUI (`hermes local-memory tui`) | Query trace (`hermes local-memory trace`) |
|---|---|
| ![local-memory TUI](assets/tui-preview.svg) | ![local-memory trace](assets/trace-preview.svg) |

The trace inspector shows channels, RRF scores, gate reasons, packing budget,
and the exact retrieval-feedback modifier; the TUI exposes the same data across
Facts, Sessions, Pending, Health, and Trash. Both are generated by the test
workflow in `tests/test_branding.py` and can be reproduced locally with
`hermes local-memory trace --json` and the TUI.

## CLI reference

Every subcommand supports `--help`; inspection commands support `--json` and
`-v/--verbose`.

| Command | Purpose |
|---|---|
| `status`, `stats` | Database, session, job, and backup status |
| `setup` | Choose FTS5-only, BYOK OpenAI-compatible, or local embeddings |
| `search <query>` | Hybrid fact search (`--scope`, `--all-scopes`, temporal filters) |
| `list` | List active facts without loading embeddings |
| `add` | Store one explicit human fact |
| `record-outcome` | Store a verified success, failure, or workaround |
| `pending`, `approve`, `reject`, `resolve` | Review staged observations and lesson candidates |
| `improve` | Distill sessions into gated `session_learnings` |
| `consolidate`, `dream` | Dream-lite dedupe/profile refresh; offline link synthesis |
| `link`, `unlink`, `links` | Manage Zettelkasten fact links |
| `trace <query>` | Inspect channels, RRF scores, gates, feedback modifiers, and packing |
| `quality` | Recall quality, feedback counts, stale facts, conflicts, pending lessons |
| `scopes` | List typed scopes with fact/session/pending counts |
| `promote-scope <id> --to <scope>` | Promote a fact into `global`, `project:`, `agent:`, or `task:` |
| `export --format jsonl\|markdown --output <path>` | Portable export (`0600`), optional redaction |
| `import <path>` | Idempotent JSONL import (`skip`/`stage`/`overwrite`) |
| `feedback <id> --signal ...` | Mark helpful / unhelpful / harmful / stale |
| `inspect <id>`, `pin`, `unpin` | Provenance, lineage, and human-rule pinning |
| `forget <id>`, `restore <id>` | Soft-delete and restore a fact |
| `reindex`, `keywords` | Rebuild embeddings; backfill deterministic keywords |
| `health`, `doctor`, `backup` | Diagnostics, safe repairs, verified backups |
| `profile` | Show the latest peer representation |
| `tui` | Open the keyboard-driven terminal UI |

### TUI keys

| Key | Action |
|---|---|
| `1`–`5` | Facts, Sessions, Pending, Health, Trash |
| `Tab` / `Shift+Tab` | Next / previous tab |
| `/` | Focus live search |
| `n`, `e`, `d`, `u` | Add, edit, delete (Trash), undo |
| `P`, `U` | Pin; un-supersede |
| `a`, `x` | Approve / reject pending items |
| `l`, `o` | Link detail; outcomes-only view |
| `s` | Scope switcher (Global / project / `agent:` / `task:`) |
| `h`, `H`, `J`, `S` | Feedback: helpful, harmful, unhelpful, stale |
| `t` | Query trace on Health; Trash jump elsewhere |
| `i`/`I`, `c`/`C`, `z`/`Z` | Improve, consolidate, dream (dry-run / run) |
| `D` | Doctor diagnostics |
| `r` | Refresh |
| `?`, `q` | Help, quit |

## Configuration

Configuration lives in `$HERMES_HOME/local_memory.json` and is safe to edit;
secrets are never written there — only the *name* of the environment variable
that holds them. Doctor and the Desktop config panel expose the same fields.

Common knobs: `semantic_recall`, `embedding_provider`, `auto_scope`,
`global_categories`, `project_categories`, `isolate_subagent_writes`,
`isolate_cron_writes`, `auto_backup`, `backup_keep`,
`purge_on_session_delete`, `expose_operator_tools`. See
[docs/configuration.md](docs/configuration.md) for the full reference.

The SQLite schema is **v21**; the `v18 → v19 → v20 → v21` migration chain is
transactional, additive, and covered by tests. Existing databases upgrade in
place with zero data loss on first open. See
[docs/COMPATIBILITY.md](docs/COMPATIBILITY.md) for host/Python/Textual
compatibility.

## Privacy, Security & Disclosure

This section is written for Hermes Plugin Catalog review and for anyone who
wants to audit the plugin before installing it.

**Data stays local.** Facts, redacted conversation turns, summaries, vectors,
and feedback are stored only in `$HERMES_HOME/local_memory.db` (plus SQLite
`-wal`/`-shm` sidecars while writing). The database, sidecars, backups, and
exported files are created with mode `0600`; backup directories are `0700`.
`PRAGMA secure_delete=ON` zeroes freed pages on hard purge.

**Exact file access.**

| File | Access |
|---|---|
| `$HERMES_HOME/local_memory.db` (+ `-wal`, `-shm`) | Read/write (the memory store) |
| `$HERMES_HOME/local_memory.json` | Read/write (configuration; no secrets) |
| `$HERMES_HOME/backups/local-memory/` | Write verified `0600` backups and `sha256` sidecars |
| `$HERMES_HOME/.env` / process environment | Read only the embedding-key variable named in config; values never serialized |
| `$HERMES_HOME/state.db` | Optional one-time import of existing built-in memories |
| Paths passed to `export` / `import` | Read/write exactly the paths you name |

**Network access is mode-dependent and disclosed.**

| Mode | Network |
|---|---|
| Zero-Download (FTS5) | None. Embedding calls are never made. |
| BYOK OpenAI-compatible | Only HTTPS to the exact `embedding_base_url` you configure, when semantic recall is enabled. The API key is read from the named environment variable and never written to disk or logs. |
| Local offline embeddings | None after the optional model download at setup time. |
| LLM extraction / summaries | Only if you explicitly enable an LLM-backed feature; the direct PluginLlm surface is used. |
| Doctor | Optional endpoint reachability probe (offline-safe warning only). |

**Zero telemetry, zero quotas, zero accounts.** There is no analytics,
crash reporting, license check, or remote configuration. The plugin does not
create accounts or call home.

**Secrets.** Secret-shaped values (API keys, bearer tokens, passwords, private
keys) are deterministically replaced with `[REDACTED]` before persistence;
secret-only facts are rejected. Exports support `--redact-secrets`. The full
threat model and control set are in [SECURITY.md](SECURITY.md) and
[docs/THREAT_MODEL.md](docs/THREAT_MODEL.md).

**Supply-chain surface.** Runtime dependencies are `textual` and `rich`
(declared with upper bounds). The local embedding backend is an opt-in extra
(`.[embeddings]`); torch/transformers are never required for the default
install.

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for local
setup, the full check list (`ruff`, unittest, pytest, TUI smoke, wheel smoke),
and pull-request guidelines. Security reports go through
[SECURITY.md](SECURITY.md); please do not open public issues for
vulnerabilities.

## License

MIT — see [LICENSE](LICENSE). Trademarks and third-party project names belong
to their respective owners.
