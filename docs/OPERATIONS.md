# Operations

Day-to-day commands, maintenance workflows, and checks for `local-memory`.

## CLI and TUI reference

| Command | What it does |
|---|---|
| `doctor [--json] [--fix] [--fix-orphans] [--no-update-check]` | Read-only diagnostics for runtime, release metadata, foreign keys, embedding backend, and database health. `--fix` repairs permissions, checksums, and side rows. `--fix-orphans` removes orphan `event_chunks`. |
| `stats [--json]` | Storage and schema sizes, memory breakdown, scopes, embedding coverage, feedback, top-recalled facts, and health invariants. |
| `compact [--dry-run] [--vacuum] [--json]` | Remove orphan embeddings, optimize FTS5, checkpoint WAL, run `PRAGMA optimize`, and optionally `VACUUM`. |
| `maintain [--jobs] [--events] [--provenance] [--observations] [--resolve-exact-duplicates] [--stale] [--by ACTOR] [--reason TEXT] [--links-backfill] [--limit N] [--drift-audit] [--dry-run] [--yes] [--json]` | Preview or apply retention and cleanup. `--stale` previews or soft-archives stale facts. `--observations --resolve-exact-duplicates` resolves exact-duplicate candidates. `--by` and `--reason` require one of those two selections. |
| `lifecycle [--status] [--expire] [--decay] [--dry-run] [--yes] [--json]` | Preview or apply context-fact expiry (`context_ttl_days`) and opt-in importance decay. `--status` is read-only; writes are dry-run unless `--yes` is passed. |
| `dream [--dry-run\|--apply] [--full] [--json]` | Deterministic offline link synthesis and audits. Dry run is read-only. |
| `consolidate [--dry-run]` | Merge near-duplicates, queue contradiction audits, optionally decay, and refresh the peer profile. |
| `session list\|show\|purge` | Inspect or delete archived sessions. `purge` is a dry run unless `--yes` is passed. |
| `trace <query> [--json]` | Per-channel scores, gate decisions, fallback state, temporal intent, and supersession additions. |
| `preview [query] [--scope SCOPE] [--budget CHARS] [--session ID] [--historical] [--json] [--raw]` | Read-only preview of the next-turn prefetch block with section budgets and exclusion reasons. |
| `quality [--json]` | Recall quality, latency, fallback rate, feedback counts, open conflicts, and pending observations. |
| `review [--limit N] [--facts-limit N] [--max-pairs N] [--json]` | Review Center queue with triage groups, conflicts, harmful feedback, and stale facts. `--limit` accepts up to 5000 items. |
| `backup [--force] [--list] [--verify [FILE]] [--restore FILE] [--to PATH\|--replace] [--dry-run] [--yes]` | Create, verify, or restore a checksum-verified SQLite backup. Restore is a dry run by default. |
| `search <query> [--diagnostics] [--token-budget N] [--adaptive-weights] [--related N] [--historical] [--as-of TIME] [--belief-as-of TIME] [--json]` | Lexical search, plus hybrid recall when embeddings are enabled, with scopes, temporal filters, evidence metadata, and optional diagnostics. |
| `export [--format jsonl\|markdown] [--output PATH] [--redact-secrets] [--redact-pii]` | Deterministic `0600` export for Git and dotfiles sync. |
| `import PATH [--dry-run] [--conflict-policy POLICY]` | Idempotent JSONL import. Policies: `skip`, `stage`, `overwrite`. Default `stage`. |
| `tui` | 7-tab terminal UI: Review, Facts, Sessions, Pending, Health, Trash, Context Preview. |
| `setup [--embedding ...] [--preset ...]` | Configure FTS5, BYOK, or local embedding modes. |
| `scopes`, `promote-scope`, `list`, `reindex`, `forget`, `restore` | Operator workflows. |

### TUI keys

The TUI opens on Facts with seven numbered tabs: `1` Review, `2` Facts, `3` Sessions, `4` Pending, `5` Health, `6` Trash, and `7` Context Preview.

- Arrows move, `/` searches, `?` shows help, `q` quits.
- In Review: `k` and `K` keep the left or right fact, `b` marks both valid, `A` archives a stale or harmful fact, and `a`/`x` approve or reject pending observations.
- In Context: type a query and press Enter, or `ctrl+r`, to render the exact next-turn block, budget bars, historical gate, and selection reasons.
- Review and Pending keep a 200-row rendering cap. Use CLI `review --limit N` for larger queues.

### Backup and restore

`hermes local-memory backup --restore latest` prints a restore plan without writing. Add `--to ./restored.db --yes` for a side copy, or `--replace --yes` to swap the live database after a verified safety backup. Close Hermes first; restore refuses while any process holds the database file.

## Bounded recall and maintenance

### Related links on explicit search

Explicit search can attach a bounded set of linked facts. Pass `related_limit` (0 to 5, default 0) to `local_memory_search` or `--related N` to `hermes local-memory search`. Each hit may include up to N `related` entries with `direction`, `relation`, neighbor `id`, and a short `text` snippet. Links stay within same-owner, same-scope visibility and respect active link and temporal filters. Automatic prefetch never injects related links.

### Count or time maintenance triggers

The provider runs `dream` and `consolidate` through its in-process job worker. A count-or-time trigger wakes each job without duplicating an already queued job.

| Key | Default | Trigger |
|---|---:|---|
| `dream_trigger_pending_facts` | `25` | New active facts since the last successful dream run |
| `dream_interval_hours` | `24` | Time fallback when the count trigger does not fire |
| `consolidation_trigger_pending_observations` | `50` | New candidate observations since the last successful consolidation run |
| `consolidation_interval_hours` | `24` | Time fallback when the count trigger does not fire |

A positive count threshold queues the job immediately. The interval path stays idle when nothing new is pending. Set a threshold to `0` for interval-only scheduling. A failed consolidation retries on the next interval. `status --json` and `health --json` expose the latest trigger reason under `pipeline_runs.by_kind.<kind>.last_trigger_reason`.

### Bounded dream recall

Each fact processed by `dream` recalls same-owner, same-scope peers through FTS5, capped per fact by `dream_candidate_limit` (default `200`). A value of `0`, an unavailable FTS5 index, or a fact with no searchable terms falls back to the full active-peer scan. Existing active-status, scope and owner isolation, pinned, negation, similarity, link-weight, degree-cap, conflict, and duplicate guards apply on both paths.

```bash
hermes local-memory dream --dry-run
hermes local-memory dream --dry-run --json
```

`--apply` commits the plan and advances the cursor. `--full` scans all active facts instead of facts after the cursor. Results include `candidates_scanned` and `full_scan`.

### Review queue and exact duplicates

`hermes local-memory review --limit N` returns up to 5000 queue items (default 60). `--facts-limit` caps at 2000. Conflict pair auditing keeps its automatic cap unless `--max-pairs` is passed.

`review --json` adds a `limits` block with requested and applied limits, plus `coverage.partial` for incomplete scans or presentations. Triage groups are `stale_annotation`, `exact_duplicate`, `annotated_conflict_candidate`, and `unannotated_pending_observation`. Pending items carry `triage_group`, `classification`, `cleanup_eligible`, and `duplicate_fact_id`.

Resolve exact-duplicate observations with an explicit opt-in pass:

```bash
hermes local-memory maintain --observations --resolve-exact-duplicates --dry-run
hermes local-memory maintain --observations --resolve-exact-duplicates --yes \
  --by operator --reason "cleaned duplicate candidates"
```

Dry run is the default. `--yes` is required to mutate, and `--dry-run` wins over `--yes`. `--resolve-exact-duplicates` requires `--observations`. Apply resolves only candidate observations whose normalized text matches an active fact in the same peer, workspace, and scope boundary. It never creates, supersedes, edits, or deletes facts and never writes conflict-resolution rows.

### Stale fact lifecycle

Dream, review, and `maintain --stale` share one deterministic predicate in `core/stale.py`. A fact is stale when its category is not `user_pref`, `decision`, or `outcome`, `recall_count` is `0`, age since `created_at` is at least 180 days, and `importance` is below `0.35`. Pinned facts are never archived by the stale pass. The stale pass runs only when `maintain --stale --yes` is invoked.

```bash
hermes local-memory maintain --stale --dry-run
hermes local-memory maintain --stale --dry-run --json
hermes local-memory maintain --stale --yes
hermes local-memory maintain --stale --yes --by operator --reason "quarterly cleanup"
```

Each pass scans up to 5000 active facts and reports `facts_scanned`, `facts_total`, and `partial`. Skipped facts are grouped under `pinned`, `protected_category`, `too_young`, `recalled`, and `importance_too_high`. Apply re-verifies eligibility under the store lock and lists changed facts in `skipped_at_apply`. Eligible non-pinned facts are soft-archived through `forget_fact(hard=False, allow_pinned_override=False)`: `valid_to` is set, embeddings are deleted, and `fact_history` records the actor and reason. Restore an archived fact with `hermes local-memory restore <fact_id>`.

### Evolution coverage and observability

Provider, CLI, and core fact-create and supersede paths queue through one helper, `core/evolution.py: enqueue_fact_evolution`. It honors `proactive_evolution_enabled` (default `true`) and queues one `evolve_fact` job for each new active, non-pinned, non-quarantined fact. Queue failures log a warning and never fail the committed write. Evolution is background-only; the job handler skips pinned, retired, and quarantined facts.

Duplicates, no-ops, dry runs, read-only commands, rejected or pending observations, retired imports, pinned facts, review keep or coexist actions, restore, unsupersede, and explicit `maintain --links-backfill` queue no new jobs. There is no automatic backfill of older facts.

```bash
hermes local-memory stats --json    # top-level evolution
hermes local-memory health --json   # evolution + job_health.evolve_fact
```

`evolution` reports `jobs`, `links_by_relation`, `facts_with_history`, `latest_at`, `latest_history_at`, and `latest_job_finished_at`. These fields are read-only and schema stays at v24.

## Removing a session

Inspect the archive first:

```bash
hermes local-memory session list
hermes local-memory session show <session_id>
hermes local-memory session purge <session_id>
hermes local-memory session purge <session_id> --json
```

`session purge` is a read-only dry run by default. Add `--yes` to delete the session's events, event chunks, summary, observations, session scopes, learnings, watermarks, session-linked jobs, embeddings, and matching FTS entries:

```bash
hermes local-memory session purge <session_id> --yes
```

Durable facts are kept by default. `--include-facts` also removes facts sourced from the session or linked through `session_learnings.fact_id`, together with their history, links, outcomes, embeddings, FTS rows, and retrieval feedback:

```bash
hermes local-memory session purge <session_id> --yes --include-facts
```

`recall_metrics` rows are retained. They contain query hashes, query lengths, timings, counts, and modes, with no raw query text or session identifier. `retrieval_feedback` has no session identifier and is removed only for facts deleted with `--include-facts`. Run `hermes local-memory compact` after a large purge to reclaim disk space.

### Troubleshooting session removal

Some hosts, including Hermes Desktop's lifecycle guard, scan commands and referenced scripts for direct database paths. Use `hermes local-memory session ...` rather than ad-hoc Python scripts that open `local_memory.db` directly. The CLI resolves the active profile, defaults to dry run, and keeps the operation auditable.

## Stats health invariants

`hermes local-memory stats` includes a read-only `health` section in JSON and human output:

- `orphaned_embeddings`: embedding rows whose fact no longer exists. Fixed by `compact`.
- `dangling_links`: active graph links pointing at missing or inactive facts.
- `duplicate_active_facts`: exact normalized-text duplicates in the same scope.
- `fts_row_mismatch`: difference between fact rows and the FTS5 indexed-document count.
- `dangling_source_events`, `dangling_observation_facts`, `dangling_observation_events`: provenance references whose target was purged. Preview cleanup with `maintain --provenance --dry-run`.
- `healthy`: true only when all counts are zero.
