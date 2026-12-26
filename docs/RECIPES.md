# Recipes

Copy-paste, verified configurations for common `local-memory` setups. Every
recipe uses the same single SQLite file and Schema v23; switching modes never
rewrites existing facts, and you can always return to zero-download with
Recipe 1.

All commands are run by the user (or their AI agent) in a normal shell. Before
any mode change you may want a verified backup:

```bash
hermes local-memory backup
```

---

## 1. 100% Offline Zero-Download (FTS5 + temporal + graph)

**0 MB downloads · 0 API keys · 100% offline.** This is the default and the
recommended starting point: fast lexical recall plus temporal windows and offline
graph links, with no model, no key, and no network calls.

```bash
hermes local-memory setup --embedding=fts-only --yes
hermes local-memory doctor --json
hermes local-memory status --json
```

Expected results:

- `local_memory.json` gets `"semantic_recall": false`,
  `"embedding_provider": "none"`, `"embedding_preset": ""`.
- `doctor --json` reports `embedding:status` = FTS5/BM25 only, **0 fail**, and
  `embedding:local-deps` as optional (the `local-embeddings` extra is not
  needed).
- Recall uses FTS5/BM25 with calibrated importance/recency/trust, temporal
  windows, graph-link expansion, and retrieval feedback.

To undo any other recipe: run this recipe again (`setup --embedding=fts-only`).
Existing facts stay; only future recall modes change.

---

## 2. Local Semantic Search via Ollama (no API key)

Use a local Ollama server for embeddings. The preset talks to
`http://127.0.0.1:11434/v1` and needs no key.

```bash
# 1) Start Ollama and pull an embedding model (once)
ollama serve
ollama pull nomic-embed-text

# 2) Point local-memory at it
hermes local-memory setup --embedding=openai-compatible \
  --preset=ollama --model=nomic-embed-text --yes

# 3) Verify
hermes local-memory doctor --json
hermes local-memory status --json
```

Expected results:

- config: `"semantic_recall": true`, `"embedding_provider":
  "openai_compatible"`, `"embedding_preset": "ollama"`,
  `"embedding_base_url": "http://127.0.0.1:11434/v1"`,
  `"embedding_api_key_env": ""`.
- `doctor --json`: `embedding:status` = configured and ready (or a warning if
  Ollama is not reachable — FTS5 continues to work).
- If you change models later, rebuild vectors:
  `hermes local-memory reindex --force`.

`bge-m3` works the same way:

```bash
ollama pull bge-m3
hermes local-memory setup --embedding=openai-compatible \
  --preset=ollama --model=bge-m3 --yes
hermes local-memory reindex --force
```

---

## 3. BYOK Cloud OpenAI-Compatible (`/v1/embeddings`)

Bring your own key; the secret is resolved by Hermes's profile-aware secret
scope (`agent.secret_scope.get_secret`). Hermes may load it from the active
profile's `.env`, but the plugin never reads `.env` files or bare environment
variables itself, and the key is never in `local_memory.json` or logs. Config
stores only the *variable name* and is written `0600`.

```bash
# Example: OpenRouter (use $OPENAI_API_KEY / $ARK_API_KEY for other presets)
export OPENROUTER_API_KEY="..."          # never commit or echo this value
hermes local-memory setup --embedding=openai-compatible \
  --preset=openrouter --model=openai/text-embedding-3-small

hermes local-memory doctor --json
hermes local-memory reindex
```

Other mainstream presets take the same shape (suggested defaults shown):

```bash
# OpenAI
export OPENAI_API_KEY="..."
hermes local-memory setup --embedding=openai-compatible \
  --preset=openai --model=text-embedding-3-small

# Google Gemini (OpenAI-compatible endpoint)
export GEMINI_API_KEY="..."
hermes local-memory setup --embedding=openai-compatible \
  --preset=gemini --model=gemini-embedding-001

# Voyage AI
export VOYAGE_API_KEY="..."
hermes local-memory setup --embedding=openai-compatible \
  --preset=voyage --model=voyage-3.5

# Cohere
export COHERE_API_KEY="..."
hermes local-memory setup --embedding=openai-compatible \
  --preset=cohere --model=embed-v4.0

# Jina AI
export JINA_API_KEY="..."
hermes local-memory setup --embedding=openai-compatible \
  --preset=jina --model=jina-embeddings-v3

# Mistral
export MISTRAL_API_KEY="..."
hermes local-memory setup --embedding=openai-compatible \
  --preset=mistral --model=mistral-embed
```

Other providers keep working through the same OpenAI-compatible path:
`--preset=together`, `--preset=fireworks`, or any `--base-url` endpoint. See
`hermes local-memory setup --help` for the full preset list.

Custom endpoint (vLLM, LM Studio, any OpenAI-compatible server):

```bash
hermes local-memory setup --embedding=openai-compatible \
  --base-url=http://127.0.0.1:1234/v1 \
  --model=text-embedding-nomic-embed-text-v1.5 --yes
```

Expected results:

- config: `"embedding_provider": "openai_compatible"`,
  `"embedding_preset": "<preset>"`, `"embedding_api_key_env":
  "OPENROUTER_API_KEY"` (name only), and the preset's base URL/model.
- `doctor --json`: `embedding:status` = ready; if the variable is missing,
  `embedding:status` = missing API key (`fail`). Configure it in Hermes's
  secret scope (for example the active profile's `.env`, which Hermes loads)
  and re-run `doctor`.
- Never paste keys into `local_memory.json` or commits; rotate the key if it is
  ever exposed.

---

## 4. Subagent & Cron Memory Isolation

By default, subagent (`agent:<name>`) and cron/scheduled (`task:<id>`) sessions
write only to their own typed scope, and read Global + the parent project + that
own scope. Siblings never leak into each other. The defaults are already safe;
this recipe shows how to confirm, inspect, and promote verified findings.

Defaults (explicit, for reference):

```json
{
  "isolate_subagent_writes": true,
  "isolate_cron_writes": true
}
```

Inspect what exists:

```bash
hermes local-memory scopes --json
hermes local-memory trace "my query" --scope agent:researcher --json
```

`scopes --json` lists each scope with `kind` (`global`, `project`, `agent`,
`task`), active/total facts, events, sessions, and pending review counts. Copy
the exact `scope_id` it prints (for example a `git:<repo>-<hash>` project scope)
for `--to`; plain slugs are preserved as-is.

Promote a verified cron/subagent finding into primary memory (audited in
`fact_history`; refuses to duplicate an identical active fact):

```bash
hermes local-memory promote-scope 42 --to global --reason "verified useful"
hermes local-memory promote-scope 43 --to git:my-repo-1a2b3c4d --reason "project-wide"
hermes local-memory scopes --json      # counts move to the target scope
```

To deliberately disable isolation for a session kind (only if your automation
should write directly into primary memory), edit `local_memory.json` and set
the relevant key to `false`; this preserves all existing scopes and facts.
Keep the file `0600`.

---

## 5. Git / Dotfiles Sync (Deterministic JSONL Export/Import)

Keep a portable, reviewable copy of your memory in a private dotfiles repo and
restore it on another machine. JSONL is lossless, deterministic, and idempotent
to re-import: exact duplicates are skipped, and conflicts stage into Pending by
default instead of overwriting active facts. Exports are `0600` and values are
already redacted at capture time; never commit API keys or `.env` files.

```bash
# Export from the current machine (facts, links, outcomes, lessons)
hermes local-memory export --format jsonl --output ./dotfiles/local-memory.jsonl

# Inspect and commit only the export (private repo recommended)
ls -l ./dotfiles/local-memory.jsonl        # should be -rw------- (0600)
git -C ./dotfiles add local-memory.jsonl
git -C ./dotfiles commit -m "memory backup $(date -u +%Y-%m-%d)"

# On another machine: dry-run first, then import
hermes local-memory import ./dotfiles/local-memory.jsonl --dry-run
hermes local-memory import ./dotfiles/local-memory.jsonl
hermes local-memory doctor --json          # 0 fail expected
```

Useful variants:

```bash
# One scope only, including superseded history
hermes local-memory export --format jsonl --output ./dotfiles/memory-alpha.jsonl \
  --scope git:my-repo-1a2b3c4d --include-deleted --include-learnings

# Human-readable archive (Markdown) for diff review in Git
hermes local-memory export --format markdown --output ./dotfiles/local-memory.md

# Re-import after edits: --conflict-policy skip|stage|overwrite (default stage)
hermes local-memory import ./dotfiles/local-memory.jsonl --conflict-policy skip
```

Round-trip guarantees: facts, temporal metadata, scopes, links, outcomes, and
session learnings are preserved; the second import of the same file imports
nothing (`skipped_duplicate`). Run `hermes local-memory backup` first if you are
testing import options against a populated profile.

---

## 6. Inspect and Hard-Purge One Archived Session

`session` commands resolve the database from `HERMES_HOME`/`local_memory.json`;
there is deliberately no `--db` argument to point at a live profile by mistake.

```bash
# Read-only inventory and detail (no writes)
hermes local-memory session list --json
hermes local-memory session show <session_id> --json

# Default is a read-only dry run: counts and exit 0, nothing deleted
hermes local-memory session purge <session_id>
hermes local-memory session purge <session_id> --json

# Explicit write: hard-delete events, chunks, summaries, observations,
# session scopes, learnings, watermarks, session-linked jobs, and the trash
# tombstone. Base-row triggers also clear the matching FTS entries.
hermes local-memory session purge <session_id> --yes

# Opt in to deleting durable facts sourced from this session, referenced by
# session_learnings.fact_id, or carrying source_session_id = <session_id>.
# Their history, links, outcomes, embeddings, FTS rows, and retrieval_feedback
# rows are removed too.
hermes local-memory session purge <session_id> --yes --include-facts
```

The dry-run reports counts for every affected table: `events`, `summaries`,
`chunks`, `observations`, `session_scopes`, `learnings`,
`learning_watermarks`, `jobs`, `embeddings`, `facts`, `fact_history`,
`fact_links`, `fact_outcomes`, `retrieval_feedback`, `events_fts`,
`event_chunks_fts`, `session_summaries_fts`, `facts_fts`, `trash_entries`, and
`graph_entities`. It also reports `session_found` and any post-transaction
foreign-key `orphans`.

Policy notes for schema `v23`:

- `retrieval_feedback` stores redacted query text keyed by `fact_id` but has no
  `session_id`, so it cannot be enumerated per session. With `--include-facts`,
  feedback rows for the facts being deleted are removed. Without that flag,
  feedback for retained facts remains.
- `recall_metrics` stores only `query_hash`, query length, timings, counts, and
  mode. It has no raw query text or session reference, and its aggregate rows
  are intentionally retained for quality reporting.
- Facts are kept unless `--include-facts` is passed. Existing backups still
  contain the data; rotate or purge them separately for irreversible removal.

## 7. Run the Recall Evaluation Baseline

The evaluation harness uses a synthetic fixture and a temporary database. Do
not point it at the live profile database.

```bash
# Build a fresh fixture. The fixture refuses to overwrite an existing file.
python3 evals/recall_fixture.py --db ./local-memory-eval.db

# Run lexical baseline with warm latency and JSON output.
python3 -m core.eval_recall --db ./local-memory-eval.db \
  --cases evals/recall_cases.json --warm-latency --json

# For a semantic run, embed the fixture's facts and summaries first with the
# same config you pass to --semantic. The fixture stores no vectors by itself.
python3 - <<'PY'
import json
from pathlib import Path

from core.embeddings import EmbeddingIndex, build_embedder
from core.store import MemoryStore

config = json.loads(Path("eval-config.json").read_text(encoding="utf-8"))
embedder = build_embedder(config)
if embedder is None or not embedder.is_available():
    raise SystemExit("embedding config is not configured or available")
store = MemoryStore("local-memory-eval.db")
index = EmbeddingIndex(store.db_path, embedder)
try:
    print(index.backfill())
finally:
    index.close()
    store.close()
PY

# Optional semantic run with the same config file.
python3 -m core.eval_recall --db ./local-memory-eval.db \
  --cases evals/recall_cases.json --semantic \
  --config ./eval-config.json --warm-latency --json
```

The JSON report includes recall@1/3/5/10, MRR, nDCG@10, negative pass rate,
stale hit rate, duplicate rate, evidence coverage, tokens per recall, cold and
warm latency, database size, and peak RAM. Use a new database path for each
run; delete the temporary database when finished.
