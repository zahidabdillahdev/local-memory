# The local-memory manifesto

*This document describes local-memory v1.2.0 on SQLite schema v22. Versions will change. The commitments below should not.*

Memory is the most personal thing an agent touches. It knows what you are building, which decision you reversed, which project you abandoned, and which preference you repeated for the third time because the last tool forgot it. That is not data you should have to upload to a vendor to use.

Cloud memory is a reasonable product for some people. It is a bad default for a personal agent. The moment memory leaves the machine, it acquires a billing model, a retention policy, an admin console, and failure modes you cannot inspect. `local-memory` takes the opposite position: the database is a file on your disk, and the agent is a guest with a narrow set of tools.

The constraint is simple. An agent should remember without asking for an account. It should work on a plane, in a locked-down network, or on a machine that has never seen a model API. It should be able to say "I do not know" instead of inventing a memory. And when it changes its mind, you should be able to see what changed and why.

That is the project. The rest is detail.

## The file is the boundary

`local-memory` stores durable facts, redacted conversation turns, session summaries, graph links, retrieval feedback, and optional vectors in one SQLite database. WAL and SHM are sidecars, not separate stores. The database and its sidecars are `0600`; backup directories are `0700`; freed pages are zeroed with `PRAGMA secure_delete=ON`.

There is no server, no daemon, no background sync, and no account. If the process dies, the file remains. If the plugin disappears, `sqlite3` still opens it. If you move the file to another machine and point Hermes at it, your memory moves with you.

Local-first is not a deployment mode. It is an ownership model. The network is optional; the file is not. Local-first also does not mean offline-only. It means the local file is the source of truth. A remote embedding endpoint or an LLM feature is a dependency you can choose, not a requirement for the store to work.

This is why the project resists a second database, a cache server, or a separate metadata store. Every additional component is another thing that can drift, leak, or disappear. One SQLite database is easier to back up, easier to inspect, and easier to delete. Those are not marketing properties. They are operational ones.

## Retrieval must be inspectable

Recall is deterministic and zero-LLM on the hot path. FTS5 BM25 is the default. Temporal and graph signals can join the result. Vectors are optional. The final ranking uses reciprocal rank fusion and explicit gates, not a model's mood.

A memory system that cannot explain why it returned a fact is a slot machine with better copy. So the product surface includes the explanation:

- `trace` shows per-channel scores, gate decisions, fallback status, and the feedback modifier.
- `preview` shows the exact next-turn block, section budgets, exclusions, and omission reasons.
- `quality` aggregates empty results, gate drops, fallbacks, latency, and conflict counts.
- Search results carry `evidence_tier`, `abstention_reason`, `candidate_count`, and `top_signal`.

`top_signal` is a ranking signal, not a calibrated probability. We say that out loud because pretending otherwise is how retrieval systems become untrustworthy. The tiers are deliberately plain: `supported`, `related`, `none`, and `unjudged`. When no candidate survives, the result says why: `no_candidates`, `gate_dropped`, `relative_margin`, or `evidence_floor`.

Abstention is a feature. A memory system that always answers is not confident. It is unsafe. The agent can be creative on its own time; the memory layer should be honest about the evidence it has.

## Models are optional

The default mode needs no model download, no API key, and no vector database. FTS5, temporal filters, and graph expansion are enough to make memory useful, and they work offline. The local embedding stack is an optional `local-embeddings` extra (since v1.2.0), so the base install stays lightweight; the default FTS5 path never imports it, and semantic recall loads it only for vector scoring or for a local model you opted into.

Semantic recall is opt-in. You can point the plugin at an OpenAI-compatible endpoint with your own key, run Ollama or LM Studio locally, or use an open-weight SentenceTransformers model. The tested local profiles include Qwen3, BGE, Arctic, Nomic, and E5. They are ungated and MIT or Apache-2.0 licensed. Gated models such as EmbeddingGemma require accepting the model license on Hugging Face before use. The model profile defines the native dimension, context cap, and query/document prompt behavior, because those details matter more than a generic "embedding model" label.

Open weights matter because memory outlives model releases. A model is a dependency. The file is the asset. Changing the model is supported, but it is a deliberate migration: vectors are scoped by model, mismatches point to `reindex --force`, and reindexing stays manual. We do not silently download a model, swap a backend, or rebuild an index in the background because a config value changed.

The hot path makes no LLM calls. Cold-path features are separate. Session summaries use the configured Hermes provider by default and send a redacted, capped transcript at session end. Structured LLM extraction is off by default. Both can be disabled. An agent should not need a model to remember what it already knows, and a memory system should not hide when a model is in the loop.

## Diagnostics tell the truth

`doctor` is read-only. On a brand-new, empty `HERMES_HOME` it must report **0 fail**. A missing first-run database is a warning, not a failure. Missing optional embedding dependencies are not a failure unless the user explicitly configured local embeddings. Embedding coverage below 95% is a warning, never a failure. A warning is information; a hidden failure is a bug.

The diagnostics cover permissions, schema state, foreign keys, orphaned rows, release metadata, backup checksums, embedding readiness, endpoint reachability, active LLM flags, and event-retention advisories. If a check cannot verify something, it says so instead of guessing. If an endpoint is down, `trace` and `quality` show the fallback reason and FTS5 keeps working.

`doctor --fix` only performs the safe repairs it reports. Orphaned `event_chunks` require the explicit `--fix-orphans` flag. Ordinary diagnostics do not mutate data. A diagnostic that quietly repairs the thing it was supposed to report is not a diagnostic; it is an undocumented migration with a friendly label.

## Writes are contracts

The agent gets seven default tools:

`local_memory_add`, `local_memory_record_outcome`, `local_memory_search`, `local_memory_search_sessions`, `local_memory_search_events`, `local_memory_update`, and `local_memory_forget`.

Everything else lives in the CLI or TUI, or behind an explicit operator opt-in. That is not a temporary limitation. The tool surface is part of the security model. Every new default tool is another schema the model has to understand, another path that can be abused, and another source of context bloat. Operator features belong to the operator.

Memory is not append-only, but it is never silently rewritten. Writes pass through duplicate, conflict, and quarantine checks. Exact or near-duplicate text refreshes the existing row. A high-confidence factual update retires the old fact with `valid_to`, `superseded_by`, and a reason. An ambiguous pair goes to `Pending` with `conflicts_with`, where a human can approve or reject it. Superseded facts stay in history; historical retrieval can surface them when that arm is enabled.

Scopes are isolation, not decoration. `global` holds durable preferences; `project:<slug>` holds project decisions; `agent:<name>` and `task:<id>` isolate subagents and scheduled runs. Reads inherit Global plus the parent project plus the active agent or task scope. Writes stay isolated by default. Promotion to a broader scope is an explicit action, with provenance kept in `fact_history`.

Destructive operations are explicit. `session purge` is a dry run by default; `--yes` performs the hard delete, and `--include-facts` extends it to facts sourced from or linked to the session. There is no implicit cleanup from reads, diagnostics, or a helpful background job. If a command is going to delete something, it asks first. That is slower, and that is the point.

## Privacy is enforced before storage

Redaction happens before persistence, not after a leak. Secret-shaped values are replaced with `[REDACTED]` before they reach SQLite, logs, exports, or queued-job payloads. Secret-only facts and observations are rejected instead of stored.

Credentials are resolved through Hermes's profile-aware secret scope (`agent.secret_scope.get_secret`). The plugin does not read profile `.env` files or bare process environment variables for credentials. `local_memory.json` stores the name of the key variable, never the value. Provider errors redact the active key, and base URLs containing userinfo are rejected.

Filesystem permissions are part of the security model: `0600` for the database, WAL, SHM, exports, and backups; `0700` for backup directories. New backups get a SHA-256 sidecar. `--redact-secrets` applies the storage redactor to exported text. `--redact-pii` additionally masks emails, phone numbers, payment cards, national IDs, and IP addresses in export output and logs. It never rewrites rows in SQLite. Personal data stays where the user put it.

There is no telemetry, no analytics, no remote configuration, no account system, no quota, and no license check. The project is MIT licensed. Network access exists only for a remote embedding endpoint, a local model download, or an LLM feature; each path is documented, and the LLM flags can be turned off.

We do not claim at-rest encryption. The database is protected by filesystem permissions and OS full-disk encryption. A user with the same OS account can read it. That is a real limitation, and the [threat model](docs/THREAT_MODEL.md) says so plainly. Pretending that a `0600` mode is encryption would make the system less safe, not more.

## Memory has a lifecycle

Memory is not a pile of rows. It has a lifecycle: capture, redact, observe, resolve conflicts, store facts, summarize sessions, collect feedback, consolidate, export, and eventually purge.

Each step has a boundary:

- Capture stores redacted turns and session context. It skips trivial, empty, cron, and gateway-notification noise; subagent captures stay isolated to their own scope.
- Extraction turns observations into candidate facts. LLM extraction is optional and off by default.
- Conflict review decides whether a new statement refreshes, supersedes, or waits for a human.
- Summaries compress sessions without pretending the original is gone.
- Feedback changes ranking within a bounded range and can suppress harmful results. It does not rewrite the underlying fact.
- Consolidation and dream jobs run offline and never mutate the live database from a read path.
- Export produces deterministic JSONL or Markdown with `0600` permissions. Import is idempotent and stages conflicts.
- Purge is explicit, audited, and covers every session-bound table.

Retention is conservative by default. `event_retention_days` and `max_events` both default to `0`, which means keep forever. `doctor` prints an advisory when both are unbounded, and recommends starting values of 90 days and 50,000 events. Nothing is pruned unless the operator sets a positive limit. Keeping data forever is not a promise that disk is infinite; it is a refusal to delete someone's memory on their behalf.

Session deletion is a hard delete, not a hide. It removes events, event chunks, summaries, observations, session scopes, learning watermarks, learnings, session-linked jobs, embeddings, and matching FTS rows. `--include-facts` also removes facts sourced from or referenced by the session, together with their history, links, outcomes, embeddings, FTS rows, and retrieval feedback. Dry-run counts show every affected table. `secure_delete` zeroes freed pages, and the regression suite checks raw database and WAL bytes after a purge.

`compact` handles storage maintenance: orphan embedding rows, FTS optimization, WAL checkpointing, `PRAGMA optimize`, and an optional `VACUUM`. It does not delete facts. Reindexing is manual. Backups are copies, and deleting a live fact does not delete older backups; manual backups are never silently pruned. Forgetting is a feature, but it has to be deliberate.

## What we deliberately do not build

- **A hosted memory service.** No sync account, no multi-tenant RBAC, no admin console. Hosted memory is a different product with different failure modes. This is a single-user local store, and it should be excellent at that.
- **Telemetry and growth loops.** No analytics, no remote config, no usage pings, no license server, no quota counter. The plugin does not need to know how often you use it.
- **Mandatory intelligence.** No mandatory embedding model, no automatic model download, no API key required to start. A memory system that needs a cloud account before it can remember a preference is not local-first.
- **A separate daemon or vector database.** No service to babysit, no port to expose, no second source of truth. SQLite and the plugin process are enough.
- **Silent mutation.** No auto-delete, no silent conflict resolution, no background reindex, no "helpful" cleanup that runs because a read touched the store. Ambiguity goes to a human, not a coin flip.
- **Encryption theater.** No claim that file permissions are encryption, and no claim that deleting a row removes every copy from snapshots, backups, or swap. The threat model is specific about residual risk.
- **Tool sprawl.** Seven default tools. More operator power belongs in the CLI and TUI, not in the model's function schema.
- **Language-specific magic in the conflict engine.** Structural rules with tests scale better than a growing dictionary of one language's verbs. Language-specific retrieval behavior belongs in the retrieval profiles, where it can be measured.
- **Benchmark theater.** No performance claim without a reproducible method, and no benchmark data or personal paths in the public repository.
- **A personality layer.** `local-memory` does not impersonate the user, make decisions for them, or turn every conversation into a permanent identity. It stores what the agent needs to remember and keeps the rest out of the way.

## Boring is a feature

The implementation is deliberately unglamorous. SQLite from the Python standard library. FTS5. No ORM. Additive, transactional migrations with a tested `v18 -> v19 -> v20 -> v21 -> v22` chain. Python 3.10 through 3.13. CI on Linux and macOS, plus a Textual compatibility leg and a clean-venv wheel install. Tests use temporary directories and temporary `HERMES_HOME` values; they never touch a real profile.

The public repository stays public-safe: no personal absolute paths, no live databases, no real `local_memory.json`, no secrets, no generated build artifacts. The seven-tool surface is small enough to reason about. The schema changes only when it has to, and every migration is a promise to databases that already exist.

We choose boring because memory is long-lived. A clever shortcut that saves a table today becomes a migration hazard for every user tomorrow. A cache that makes one query faster can become a second source of truth. A background job that "fixes" data can become the reason the data is wrong. The boring solution is usually the one you can still explain two years later.

## How we will know this worked

- A new user can install the plugin, run `doctor`, and see **0 fail** without downloading a model or creating an account.
- A user can copy the database to another machine and keep the same memory.
- A user can ask why a fact appeared and get a traceable answer.
- A user can delete a session and verify that its content is gone, including from raw database bytes.
- A user can switch embedding models without losing facts, history, or links.
- A user can export memory and read it without this plugin.
- An agent can return "I do not know" when the evidence is weak instead of inventing a memory.
- No network call happens on the recall hot path beyond an explicitly configured embedding endpoint, and every other network path is visible in configuration.
- A maintainer can read the schema, the tests, and the threat model and understand the failure modes without a meeting.

`local-memory` is not trying to be the biggest memory system. It is trying to be the one you can keep. If that sounds conservative, good. Memory should be conservative. The agent can be clever; the store should be boring.
