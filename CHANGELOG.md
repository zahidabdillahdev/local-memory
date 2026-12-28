# Changelog

All notable changes to `local-memory` are documented here. The project follows
[Semantic Versioning](https://semver.org/); the SQLite schema version is
independent of the package version and is called out explicitly.

## [Unreleased]

### Schema

- SQLite schema v24 adds `memory_kind`, `provenance_kind`, `source_span_start`,
  `source_span_end`, and `derived_from` to `facts`, plus `memory_kind` to
  `observations`. The additive migration backfills `provenance_kind` from the
  legacy `source` (`builtin-memory`/`builtin-import` -> `document`,
  `cli`/`review-merge`/`restore`/`backfill`/`user` -> `upsert`, else `turn`)
  and `memory_kind` from the legacy `category` (`user_pref` -> `instruction`,
  else `knowledge`), adds `idx_facts_kind`, and records migration 24. No rows
  are deleted or rewritten otherwise.

### Added

- Memory kinds (`identity`, `knowledge`, `context`, `instruction`) on facts and
  observations, with closed vocabularies and normalisers in `core/choices.py`.
- Authority policy on conflict: `reconciliation_cross_source_policy` (default
  `uncertainty`) turns cross-provenance conflicts into pending observations
  instead of superseding another source's fact; pinned and
  `trust_tier = 'human_direct'` facts are never auto-superseded;
  `reconcile_confidence_floor` (default `0.7`) plus the existing 0.15 tolerance
  gate same-provenance supersede.
- Per-category lifecycle in `core/lifecycle.py`: `context` facts older than
  `context_ttl_days` (default `7`) are soft-expired, and opt-in daily decay
  (`lifecycle_decay_enabled`, default `false`) scales importance per kind
  (context `0.95`, knowledge `0.995`, identity `1.0`, floor `0.01`, skip facts
  recalled in the last 30 days). A `lifecycle` background job runs expiry hourly
  and decay daily.
- `hermes local-memory lifecycle --status|--expire|--decay` (dry run by
  default, `--yes` to apply, `--json` supported).
- `Instructions:` and `Open questions:` sections in the prefetch block, and a
  structured `sections` object (`identity`, `knowledge`, `context`,
  `instruction`, `unknowns`) from `local_memory_profile`.
- LLM extraction emits `memory_kind`; facts store the character span of a
  verbatim `evidence` quote in `source_span_start`/`source_span_end`.
- `local_memory_add`, `local_memory_update`, and `local_memory_search` accept
  `memory_kind`; `hermes local-memory search` gains `--memory-kind`;
  diagnostics include `memory_kind`, `provenance_kind`, `source_span_start`,
  and `source_span_end`. `local_memory_update` returns `memory_kind` and
  `provenance_kind`.
- Eval: new `context_ttl`, `authority_no_overwrite`, `memory_kind_profile`, and
  `unknowns` case groups, plus a `block` case kind that evaluates the rendered
  prefetch block.

### Fixed

- `hermes local-memory list --pinned` now filters pinned rows in SQL instead of
  after the LIMIT, so pinned facts outside the first page are returned.

## [1.5.0] — 2026-12-26

### Schema

- SQLite schema v23 adds a nullable `observations.valid_to` column so extracted
  expiry times survive the pending-observation queue. Pending approval and
  in-request auto-accept carry that `valid_to` into the created fact, and
  `merge_pending_observation()` prefers the observation's `valid_to` with
  fallback to the target fact's. Existing observation rows keep `NULL` and are
  not rewritten.

### Fixed

- The settings panel and runtime config reader now agree:
  `read_config_fields()` returns every `DEFAULT_CONFIG` key, including the 18
  fields previously missing from `CONFIG_SCHEMA` read-back;
  `get_config_schema()` covers all of `DEFAULT_CONFIG` instead of a partial
  list; and the TUI config-path reader uses the shared
  `core.config.load_config_file()` loader.
- CLI commands now share one top-level error boundary: storage,
  schema-version, and OS errors print the original message and exit 1, while
  date/input errors print the original message and exit 2. With `--json` the
  error is emitted as JSON instead of a traceback.
- Tool JSON results that return stored text now include `untrusted_notice`,
  including `review`, `profile`, `pending`, `health`, `inspect_fact`, `forget`,
  `restore`, `ask`, `observations`, `explain`, `improve`, `consolidate`,
  `add`, `update`, `record_outcome`, and `approve`. Tools that return no stored
  text keep their existing payload.
- Operator-tool lists now agree across `README.md`, `README.zh-CN.md`,
  `llms.txt`, and the `expose_operator_tools` config schema description,
  including `local_memory_explain`, `local_memory_health`,
  `local_memory_review`, `local_memory_feedback`, and `local_memory_improve`.
- `explain_query` now reports the exact embedding fallback reason when no
  query vector is available, including `fts_fallback_timeout` without counting
  a timeout as a provider failure, instead of checking for `None` after
  `_embed_query` already returned an empty list.
- `build_vector_matrix` now decodes container float32 vectors after their
  header, so cached NumPy scores match the scalar decoder.
- `transcript_for_llm` no longer duplicates the opening messages when a session
  has 24 or fewer messages, and avoids overlapping head and tail selections.
- CLI and TUI commands now resolve `peer_id` from `local_memory.json` when
  `--peer` is omitted. `forget` and `restore` pass the resolved peer to the
  store, so one peer cannot retire or restore another peer's facts; listing,
  keyword, pin, inspect, and scope views use the same resolved peer.
- Default JSONL/Markdown export now uses the active-fact predicate instead of
  `valid_to IS NULL`, so active facts with a future `valid_to` are included
  while expired and superseded rows still require `--include-deleted`.
- `_safe_url` no longer raises on an invalid port such as
  `http://localhost:abc/v1`. Provider construction returns no embedder for an
  invalid base URL, and `doctor` reports the endpoint configuration as a
  failed check instead of crashing.
- Extreme relative temporal expressions such as `999999999 days ago` now
  return no temporal window instead of raising `OverflowError`.
- Config coercion now handles `OverflowError` and non-finite numeric strings,
  so values such as `"1e999"`, `"inf"`, and very large integers fall back to
  defaults instead of crashing `_load_config`.
- `EmbeddingIndex.scores(candidate_ids=[])` now returns `{}` (fail closed);
  `candidate_ids=None` remains the unfiltered form.
- TUI startup wraps `SchemaVersionError` into `TUIStartupError` with a clean
  startup message.
- CI now installs `numpy`, so the NumPy vector tests execute instead of being
  skipped.
- Preview, trace, and explain now use `record_recall=False` on hybrid search,
  so inspecting results no longer changes `recall_count` or
  `last_recalled_at`.
- Session hybrid search now keeps the session vector-rank map when turn hits
  are scored, so vector-only session candidates keep their RRF contribution
  and trace rank.
- Consolidation now saves the generated profile under the requested scope
  instead of the last fact scope visited while clustering.
- Prefetch and ask now fall back to lexical thresholds when semantic recall is
  configured but no stored vectors are available, instead of dropping matching
  FTS5 candidates.
- Tool boolean arguments now go through `_coerce_bool`, so `"false"`, `"0"`,
  and `"no"` no longer enable flags such as `hard`, `purge_source`, or
  `allow_scope_move`.
- Read-only SQLite connections in backups and `doctor` now percent-encode
  database paths, so paths containing `?`, `#`, `%`, spaces, or non-ASCII
  characters open the intended database and read-only checks never create
  stray files.
- Profile prefetch no longer injects empty section headings. Cleanly shortened
  profile bullets stay visible, explicit loss markers and overlong legacy
  ellipsis lines are still dropped, headings without bullets are removed, and
  inline `Label: value` sections from LLM-built profiles are preserved.
  Suspicious profile bullets keep the `[!suspicious]` marker, and shortened
  bullets no longer hide separate facts from the Facts section.
- Fixed `local_memory_search_sessions` failing with a keyword error when
  semantic search was active; session summary search no longer receives
  fact-graph arguments it cannot accept.

### Added

- Added an optional `max_chars` argument (100-2000, default 500) to
  `local_memory_search_events`. Each result now reports whether its snippet
  was truncated.

### Changed

- `LocalMemoryProvider` keeps the repository-root `__init__.py` as the public
  entrypoint and `handle_tool_call()` as the single dispatcher while tool
  handlers are organized into `core/provider_tools_facts.py`,
  `core/provider_tools_retrieval.py`, `core/provider_tools_review.py`,
  `core/provider_tools_admin.py`, `core/provider_tool_schemas.py`, and
  `core/provider_config.py`, with shared imports and helpers in
  `core/provider_common.py`. Existing tool names, schemas, default and
  operator surfaces, imports, and behavior are unchanged.
- `core/store.py` now keeps `MemoryStore` as the public entrypoint while
  composing its methods from responsibility mixins: `core/store_schema.py`
  (schema and migrations), `core/store_facts.py` (fact writes, lifecycle, and
  observations), `core/store_search.py` (search and hybrid retrieval),
  `core/store_graph.py` (links and outcomes), and `core/store_admin.py` (jobs,
  health, and admin helpers). Shared module-level helpers and constants live
  in `core/store_common.py` and remain re-exported from `core/store.py`;
  existing method names, signatures, imports, and behavior are unchanged.
- Home-relative path rendering now uses one shared
  `core.paths.display_path()` helper across `core/cli.py`, the provider, and
  the TUI instead of duplicated `_display_path`/`_short_path`
  implementations; TUI custom config paths keep using the shared
  `core.config.load_config_file()` loader. Embedding and doctor flag coercion
  now delegates to `core.config._coerce_bool()` with identical behavior.
- Removed dead parameters from `MemoryStore.job_health()`,
  `fact_temporal_score()`, and `Consolidator._build_llm_representation()`,
  along with their unused internal call arguments. Removed unused `noqa`
  directives and cleaned intentional unused-argument findings in production
  code without changing behavior or public interfaces.
- Prefetch now drops hybrid fact candidates whose score is far below the best
  match (`prefetch_relative_floor`, default `0.6`; `0` disables). Lexical-only
  prefetch is unchanged.
- Linked-fact expansion during prefetch can be turned off with
  `prefetch_expand_linked` for stricter recall; hybrid associative graph
  recall stays controlled by `associative_recall_enabled`.
- The system prompt now tells the agent that fact lines include their date
  and to prefer the newer fact when two facts conflict.
- Recall evaluation now supports `prefetch` cases with `prefetch_limit` and
  `prefetch_relative_floor`, plus a `prefetch_noise` group with distractor
  facts.

## [1.4.0] — 2026-12-20

### Recall evaluation harness

- Added a deterministic recall evaluation harness in `core/eval_recall.py`,
  a synthetic fixture in `evals/recall_fixture.py`, and baseline cases in
  `evals/recall_cases.json`. It reports recall@1/3/5/10, MRR, nDCG@10, negative
  pass rate, stale hit rate, duplicate rate, evidence coverage, tokens per
  recall, cold and warm latency, database size, and peak RAM.
- Added `scope_isolation` coverage and tests for the evaluation CLI, grouping,
  and baseline metrics.

### Evidence-aware retrieval

- Search results now support opt-in `diagnostics` metadata (`signals` and
  `evidence`) and a `token_budget` cap through the search tool and CLI flags
  `--diagnostics` and `--token-budget`.
- Evidence metadata distinguishes user, agent, and other sources, and tracks
  valid, superseded, expired, flagged-stale, quarantined, and pinned states.
- Deduplication now runs after ranking and preserves distinct long facts,
  negation differences, and pinned human rules. Pinned replacements do not
  evict rows that already fit the budget.
- Added query-profile helpers for opt-in weighted RRF experiments and a
  lexical fallback that keeps text matches when embeddings are unavailable.

### Temporal and graph recall

- Added temporal intent classification (`general`, `historical`, `change`,
  `date_range`) and deterministic fact temporal scoring using `occurred_at`,
  `learned_at`, and validity timestamps.
- Change queries with superseded history enabled now include predecessor facts
  through `superseded_by`, marked with `supersession_of`, while preserving
  scope, trust, quarantine, and harmful-feedback checks.
- Added safer date parsing so invalid or out-of-range expressions do not stop a
  search, and preserved explicit historical cues such as "before today".
- FTS, LIKE, vector, and graph queries now load event dates needed by temporal
  scoring.

### Faster local vector search

- Added `core/vector_search.py`, a pure-Python + NumPy vector cache used by
  `EmbeddingIndex.scores` and `MemoryStore.search_turn_chunks`. It builds a
  normalized `float32` matrix per owner/model/dimension, invalidates on local
  writes and SQLite `PRAGMA data_version` changes, and keeps the existing SQL
  scalar fallback for small tables or unavailable NumPy. Event-chunk scans
  also keep a bounded metadata filter snapshot (50k rows / 24 MB) with the
  same invalidation rules; larger tables fall back to SQL. Optional `float16`
  and `int8` BLOB encodings (versioned header, legacy `float32` unchanged)
  reduce stored vector size; schema stays v22.

## [1.3.0] — 2026-12-16

### Evolution coverage and observability

- Added a shared post-write enqueue helper,
  `core/evolution.py: enqueue_fact_evolution(store, fact_id, *, config=None,
  session_id="", scope_id="")`. It checks `proactive_evolution_enabled`
  (default `true`), queues one `evolve_fact` job only for active, non-pinned,
  non-quarantined facts, preserves the payload
  `{fact_id, source_session_id, scope}`, and logs a warning and returns `False`
  if enqueueing fails so the already-committed fact write never fails.
  Evolution remains background-only: writes do not generate evolution links
  inline, and the job handler's `evolve_fact_links` still skips pinned, retired,
  and quarantined facts.
- All provider, CLI, and core fact-create and supersede paths now queue one
  `evolve_fact` job per new active fact: provider `_store_fact_with_conflict`
  (agent add, record outcome, auto-capture, built-in `MEMORY.md` add),
  `_tool_update`, and `on_memory_write` replace; CLI `add`, `record-outcome`,
  `resolve` lesson promotion, `approve` (single and `--all`),
  `import-builtin`, `review --merge --yes`, and `import`;
  `store.record_outcome`, `store.promote_session_learning`,
  `core.extraction.ObservationResolver`/`approve_observation`,
  `core.resolution.apply_mem0_decisions` ADD/UPDATE,
  `core.builtin_import.import_builtin_memories`,
  `store.merge_pending_observation`, and `store.import_bundle` /
  `core.portability.import_export`. `store.add_fact` gained an internal optional
  `evolution_config` keyword; production callers pass their config, while
  direct `store.add_fact` calls without it remain opt-in (no job). The TUI now
  uses `MemoryTUI.config` as the evolution config source: direct add/edit,
  the smoke helper, observation approval, session-learning promotion, and
  Review actions pass it to `store.add_fact` or the shared helpers, so
  `proactive_evolution_enabled: false` queues nothing and enabled/default
  config queues one job per new active fact. `MemoryTUIApp` forwards its
  runtime config and `config_path` into `MemoryTUI` and keeps both views
  aligned; pinned facts remain skipped.
- The TUI Review detail pane shows `triage_group` and `classification` when
  present, plus `exact duplicate of fact #<id>` when `duplicate_fact_id`
  exists, while keeping the queue `actions` line, empty/partial coverage text,
  existing keybindings, and the 200-row Review cap. The TUI Health detail pane
  adds a compact `Evolution` section with `evolve_fact` jobs (queued/running/
  done/failed), link total and per-relation counts, `facts_with_history`, and
  the latest timestamp; missing keys render as `-`, and existing health lines
  and cache behavior are unchanged.
- Duplicates, no-ops, dry-runs, read-only commands, rejected/pending/
  quarantined observations, already-retired imports or facts, and pinned facts
  enqueue zero jobs. Review conflict `keep`/`coexist`, consolidation
  contradiction supersedes (retiring an older fact in favor of the existing
  winner), `restore`, `unsupersede`, and explicit `maintain --links-backfill` do
  not enqueue new jobs; there is no automatic backfill of older facts. Import
  summaries (`import --json`) and applied `review --merge --yes --json` results
  include an `evolution_queued` count.
- Added read-only evolution observability with no schema change (stays v22) and
  no new config keys. `store.evolution_health()` returns `jobs`
  (`{queued, running, done, failed}` for `kind="evolve_fact"`),
  `links_by_relation` (active `origin="evolution"` links by relation, with
  `related`/`refines`/`supports`/`mitigates` always present),
  `facts_with_history` (distinct fact ids with `fact_history.action="evolve"`,
  including explicit backfill), `latest_at` (latest history or finished `done`
  job timestamp; `null` when none), plus `latest_history_at` and
  `latest_job_finished_at`. `stats()` and `database_overview()` add top-level
  `evolution`; `job_health()` adds nested
  `evolve_fact: {queued, running, done, failed}` while keeping its existing
  keys. CLI `stats --json` and `health --json` expose `evolution` (plus
  `job_health.evolve_fact` in `health --json`), `status --json` inherits it via
  `store.stats()`, and the backward-compatible `local_memory_stats` handler
  plus the opt-in `local_memory_health` operator tool include `evolution`.
  Existing JSON keys and human output are unchanged.

### Stale fact lifecycle

- Dream, review, and `maintain --stale` now share one deterministic stale
  predicate in `core/stale.py`: category not in
  `{user_pref, decision, outcome}`, `recall_count == 0`, age of at least 180
  days since `created_at`, and `importance < 0.35`. Pinned facts are never
  archived by the stale pass; review still lists pinned stale facts as stale
  items with only the `inspect` action, and dream excludes pinned facts from
  its report-only stale candidates. The new stale pass has no automatic
  trigger: dream, review loading, background jobs, and startup never run it;
  only an explicit `maintain --stale --yes` archives through this lifecycle.
- Added `hermes local-memory maintain --stale [--dry-run] [--yes] [--by ACTOR]
  [--reason TEXT] [--json]`. Dry-run is the default and `--dry-run` wins over
  `--yes`; existing `maintain` behavior is unchanged without `--stale`.
  `--by`/`--reason` now require `--stale` or the existing `--observations
  --resolve-exact-duplicates` cleanup and exit 2 otherwise, so the duplicate
  cleanup flags keep working.
- The stale pass scans up to 5000 active facts (lowest ids first) and reports
  `facts_scanned`, `facts_total`, and `partial` truthfully. Human output shows
  scan coverage, eligible/archived counts, skip counts (`pinned`, `protected
  category`, `too young`, `recalled`, `importance too high`), pinned ids,
  eligible fact lines with age and importance reason, changed-fact skips, and
  the dry-run footer. JSON reports `actions.stale` with `ok`, `thresholds`,
  `scan_limit`, `eligible`/`eligible_ids`/`eligible_count`,
  `skipped`/`skipped_counts`/`skipped_ids_by_reason`,
  `archived`/`archived_ids`/`archived_count`, `skipped_at_apply`, `errors`,
  `actor`, `reason`, `would_archive`, and
  `dry_run`/`apply`/`applied`/`read_only`.
- Apply re-verifies eligibility under the store lock and a `BEGIN IMMEDIATE`
  transaction before each archive, reporting facts changed since the scan in
  `skipped_at_apply`. Only eligible non-pinned facts are archived through
  `forget_fact(hard=False, allow_pinned_override=False)`: `valid_to` is set (no
  hard delete), fact embeddings are deleted, and `fact_history` records
  `action="forget"` with `actor`/`reason` metadata (defaults `cli-maintain` and
  `stale archive`; a custom `--reason` is recorded). Non-eligible facts are
  untouched, repeated runs are idempotent, and schema v22 is unchanged.
  Archived facts can be restored with `hermes local-memory restore <fact_id>`,
  which returns them to active status, records `restore` history, and refreshes
  their embedding when an embedder is configured (`embedding_queued`; otherwise
  `needs_embedding: true`).

### Review Center queue hygiene

- `hermes local-memory review --limit N` now accepts up to 5000 queue items
  (default 60). The old silent 200-item clamp is gone, so `--limit 500` returns
  all pending items when they fit (for example, 235 pending observations).
  `--facts-limit` still caps at 2000 and conflict pair auditing keeps its
  automatic cap (explicit `--max-pairs` still truncates). `review --json` gains
  a top-level `limits` block (`item_limit`, `requested_item_limit`,
  `item_limit_capped`, `max_item_limit`, `facts_limit`,
  `requested_facts_limit`, `max_facts_limit`, `facts_limit_capped`),
  `coverage.partial` continues to report any incomplete scan or presentation,
  and human output warns when a requested limit is capped. The TUI keeps its
  explicit 200-row rendering cap unchanged.
- Review output now surfaces deterministic `triage` groups derived from
  `core/extraction.py revalidate_observation_conflicts` (no duplicated
  classification logic): `stale_annotation`, `exact_duplicate`,
  `annotated_conflict_candidate`, and `unannotated_pending_observation`. Groups
  respect peer/workspace/scope filters and partition every scanned pending
  observation; unannotated observations whose normalized text exactly matches
  an active fact in their own boundary are classified as `exact_duplicate`.
  Stale-annotation/exact-duplicate `overlap` is reported, and exact-duplicate
  cleanup eligibility includes that overlap. Pending observation items carry
  `triage_group`, `classification`, `cleanup_eligible`, and
  `duplicate_fact_id` with triage-specific reasons; human output prints a
  triage line and a cleanup hint when exact duplicates exist. Candidate triage
  scans at most the newest 5000 observations and reports `partial` when that
  bound is hit; review item limits and cleanup eligibility are reported
  independently.
- Added opt-in `hermes local-memory maintain --observations
  --resolve-exact-duplicates [--by ACTOR] [--reason TEXT] [--dry-run] [--yes]`.
  Dry-run remains the default, `--yes` is required to mutate, `--dry-run` wins
  over `--yes`, and `--resolve-exact-duplicates` requires `--observations`
  (exit 2 otherwise). Apply resolves only candidate observations whose
  normalized text exactly matches an active fact in the observation's own
  peer/workspace/scope boundary: status becomes `resolved`, `resolved_fact_id`
  points at the existing active fact, and `resolved_by`/`resolution_reason`/
  `resolved_at` record the actor (default `cli-maintain`) and reason (a custom
  `--reason` is recorded with the active fact id appended as
  `exact duplicate of active fact #<id>`). It never creates, supersedes,
  edits, or deletes facts, never approves or rejects observations, and never
  writes `conflict_resolutions` rows; conflict
  annotations on resolved duplicate observations are cleared. Stale-annotation
  cleanup is unchanged (`maintain --observations --yes` without the new flag
  still clears stale annotations only) and still runs alongside duplicate
  resolution when both are requested. The observations action reports a nested
  `duplicate_cleanup` section and a `resolved_duplicates` count, and human
  output shows eligible/resolved counts and actor.
- `local_memory_review` (opt-in read-only operator tool) now accepts `limit` up
  to 5000 for `action=list`; it remains read-only with no approve, reject,
  merge, or apply surface. Its dry-run `action=revalidate` now classifies all
  pending observations (including unannotated ones) by default, matching review
  triage; `maintain --observations` without `--resolve-exact-duplicates` keeps
  the legacy annotated-only scan for backward compatibility.

### Current-mode reporting and version drift audit

- `quality --json` now includes a `current_mode` section: runtime
  `embedding_status`, current-mode sample count, p50/p95 latency, cold/warm
  sample counts, observed mode counts, and a clearly labeled
  `historical_fallback_rate` (the legacy `embedding_fallback_rate` is
  preserved). Existing quality keys are unchanged.
- `local_memory_search` now describes the runtime accurately: “FTS5 lexical
  search, plus semantic recall when enabled.”
- Added read-only `hermes local-memory maintain --drift-audit --json` to scan
  active facts and pending observations for version/schema claims (`vX.Y.Z`,
  `schema vN`, Indonesian `versi`/`skema` forms), grouped by token with ids,
  categories, and claims. It writes nothing and exposes no apply path; `--yes`
  does not change its read-only behavior.

### Safe review merge and read-only operator tools

- Added `hermes local-memory review --merge ITEM_ID --text-file PATH`
  (`--dry-run` default, `--yes` to apply, actor `cli-review`). The caller
  supplies the merged fact text; dry-run prints the proposed fact and every
  write without touching the database. Apply inserts exactly one new fact,
  supersedes the target, repoints links, resolves the observation, preserves
  the available `source_event_id`, and writes exactly one
  `conflict_resolutions` row in a single transaction that rolls back fully on
  error. Empty or over-length merged text is rejected.
- Added opt-in (`expose_operator_tools`) read-only agent tools
  `local_memory_health` (db, health, retrieval, review counts, pending
  observation conflicts, dangling provenance) and `local_memory_review`
  (`action=list` with limit/scope filters, or dry-run
  `action=revalidate`). They expose no approve, reject, merge, or apply
  action, and the default seven-tool surface is unchanged.

### FTS5 lexical evolution backfill

- Lexical fact evolution now builds candidates from FTS5 top matches for the
  source fact tokens (with an over-fetch window) instead of scanning only the
  oldest 200 active ids, falling back to a bounded `list_active_facts(limit=5000)`
  scan only when FTS is unavailable. Self, retired, pinned, quarantined,
  cross-peer, and cross-workspace rows are filtered out.
- Added `proactive_evolution_lexical_min_similarity` (default `0.40`), used
  only when semantic vectors are unavailable; `proactive_evolution_min_similarity`
  remains the vector floor.
- Added `hermes local-memory maintain --links-backfill [--limit N] [--dry-run]
  [--yes]`. Dry-run reports candidate and link counts without writing; `--yes`
  creates only missing lexical links and skips existing pairs, so repeated runs
  are idempotent. Ordinary reads and prefetch never write links.

### Doctor provenance check

- `hermes local-memory doctor --json` now includes a read-only
  `database:provenance` check that agrees with `stats.health`: it returns
  `warn` when facts reference a missing `source_event_id` or observations
  reference missing resolved facts/events. The check reports all three counts
  and a fix hint (`hermes local-memory maintain --provenance --dry-run`); doctor
  never clears provenance references itself.

### Observation conflict safety

- Added `hermes local-memory maintain --observations` (dry-run by default).
  It revalidates pending observation conflict annotations and reports stale
  targets, exact duplicates, and valid targets. `--yes` clears stale
  annotations only; it never approves or rejects observations.
- Approving a stale-annotated observation now re-runs the normal duplicate and
  conflict resolution instead of inserting unchecked. Exact duplicates
  reinforce the existing active fact and resolve the observation without a
  second fact; new text creates exactly one fact. Conflict approvals continue
  to write exactly one `conflict_resolutions` row with the review actor.
- `quality --json` now splits `open_conflicts` (unresolved fact-level conflict
  and duplicate pairs, excluding resolved `coexist` pairs) from
  `pending_observation_conflicts` (candidate observations with conflict
  annotations).

### Active-fact consistency

- Status, stats, scope counts, embedding coverage, `top_recalled`, duplicate
  detection, and proactive evolution now share one active-fact definition:
  a `NULL` `valid_to` is durable, a future `valid_to` is active until expiry,
  and a past `valid_to` is retired. The shared SQL and Python predicates live
  in `core/fact_semantics.py` so no surface can drift back to a raw
  `valid_to IS NULL` check.
- Future-valid facts are now eligible for embedding backfill and evolution
  links; active-fact counts from `status`, `stats`, and scope rows agree.

### Honest embedding coverage

- Embedding coverage now measures coverage by the active embedding model only.
  When semantic recall is off (`embedding_model` empty), `stats`, `compact`,
  and chunk coverage report `embedding_coverage` `0.0` with
  `coverage_status: "semantic_off"` instead of counting old vectors as
  coverage.
- Stored vectors from inactive models are reported separately as
  `inactive_vectors` (and `inactive_embedding_vectors` in compact/doctor
  summaries). `stale_vectors` remains meaningful only when an active model is
  configured, and no vector is deleted by reporting.
- `doctor` now describes semantic-off as an FTS5-only mode rather than healthy
  coverage.

### Doctor update notice and unified copy

- `hermes local-memory doctor` now performs a lightweight, cached check of the
  public GitHub releases feed and prints an orange update notice when a newer
  release is available. The check is bounded to 1.5 seconds, never changes
  doctor's status or exit code, and stays silent on offline/rate-limited
  machines. Opt out with `--no-update-check` or
  `LOCAL_MEMORY_UPDATE_CHECK=0`.
- `hermes local-memory status` now leads with a plain-language summary:
  “Local memory is active on SQLite — fast keyword search (FTS5), optional
  semantic/vector recall, and session context.”
- Plugin metadata (`plugin.yaml`, `pyproject.toml`) uses the unified tagline
  “Local-first SQLite memory for Hermes Agent — fast FTS5 & semantic recall,
  associative graph links, and session context.”

### Proactive memory evolution

- Successful provider writes now queue a lightweight deterministic
  `evolve_fact` job (payload: fact id, source session, scope) instead of doing
  extra work inline. The job finds a small bounded set of same-owner,
  same-scope active candidates through the embedding index (lexical fallback
  when embeddings are unavailable), infers a typed relation (`refines`,
  `supports`, `mitigates`, or `related`), and creates or reinforces
  `fact_links` rows with `origin = "evolution"`.
- Evolution respects the existing Zettelkasten degree cap, never modifies
  pinned or retired facts destructively, and appends one `fact_history`
  audit row per run. When an older cross-session fact is refined or mitigated,
  a bounded deterministic `refresh_summary` job rewrites that session summary
  without calling an LLM.
- New keys: `proactive_evolution_enabled` (`true`),
  `proactive_evolution_max_links` (`3`),
  `proactive_evolution_min_similarity` (`0.68`), and
  `proactive_evolution_refresh_summary` (`true`).

### Associative recall

- Hybrid fact recall can now follow bounded 1–2 hop paths over active,
  temporally valid, in-scope `fact_links`. Neighbors are scored with
  `edge.weight * edge.confidence * relation_weight * hop_decay**depth` and get
  an additive cross-session bridge bonus. The score is applied as a capped
  post-fusion boost (`match += weight * graph_score * (1 - match)`); strongly
  connected neighbors can also be added as graph-only candidates.
- The traversal enforces the existing scope/owner, trust, retired/quarantine
  visibility, and harmful-feedback suppression gates, and is skipped when
  disabled. `trace --json` exposes each neighbor's `graph_score`, `hop`, and
  `relation`.
- New keys: `associative_recall_enabled` (`true`), `associative_hops` (`2`,
  clamped 1–2), `associative_weight` (`0.12`), `associative_hop_decay`
  (`0.5`), `associative_cross_session_bonus` (`0.15`),
  `associative_max_seeds` (`5`), and `associative_max_edges` (`200`).
- SQLite schema stays **v22**; both features use existing `facts`,
  `fact_links`, `fact_history`, and `jobs` tables.

## [1.2.0] — 2026-12-11

### Schema

- SQLite schema **v22** scopes the two FTS update triggers to the columns they
  index: `facts_au` now fires only on `UPDATE OF text, keywords, category` and
  `event_chunks_au` only on `UPDATE OF content, role, session_id`. Recall-counter
  bumps and chunk embedding backfills no longer rewrite FTS rows, which removes
  FTS delete+insert churn from the hot path. The v21 -> v22 step is a
  trigger-only, idempotent migration with no data rewrite, no table rebuild
  (`DROP TRIGGER IF EXISTS` plus `CREATE TRIGGER`), and no row loss; existing
  databases upgrade in place.

### Performance

- Embedding vector scans (`EmbeddingIndex.scores`) now use NumPy when the host
  provides it, promoting stored float32 vectors to float64 and preserving the
  scalar path's positive-only filter, stable descending ordering, zero-norm and
  dimension-mismatch handling, and fallback when NumPy is absent or a stored
  vector is malformed. Measured on this machine: a 480-vector/1,024-dimension
  scan drops from ~23 ms to ~1 ms and a 2,000-vector scan from ~99 ms to ~5 ms
  (after the one-time NumPy import, which local embedding setup normally pays
  anyway).
- CLI handler modules are imported lazily. Registering the
  `hermes local-memory` argparse tree now loads only a dependency-free choice
  module instead of SQLite/store, session, doctor, and embedding machinery.
  Same-machine measurements: `import core.cli` ~121 ms -> ~4 ms,
  parser registration ~124 ms -> ~7 ms, and a store-backed subcommand loads
  only its own dependencies (~28 ms for `stats`). The shared
  `core/choices.py` keeps parser vocabularies single-sourced for the core
  modules, and `core/accel.py` caches the optional NumPy probe.

### Documentation

- Moved the repository invariants, required commands, testing rules, and change
  guidelines from `AGENTS.md` into `CONTRIBUTING.md`, and removed `AGENTS.md`.
  `llms.txt` is now the single agent onboarding path for installing and using
  the plugin, while `CONTRIBUTING.md` is the source of truth for changing the
  repository.

### Local embeddings

- Added a tested `google/embeddinggemma-300m` profile: 768 dimensions,
  2048-token context, native `query`/`document` prompts with prefix
  fallback, MRL truncation, and bfloat16 instead of float16 on MPS
  (the model does not support float16 activations). The model is gated
  under the Gemma license, so accept it on Hugging Face and predownload it
  before enabling offline loading.
- Added `embedding_warmup` (default `true`): after the startup embedding
  backfill the background thread preloads the local model, so the first recall
  is not a cold start. Warmup is local-only (no encode, no network call, and it
  is skipped when online model loading is enabled), and failures are logged
  without failing recall or backfill.
- Turn-chunk embeddings are now model-aware: the background backfill
  re-embeds chunk vectors that belong to a previous model instead of only
  filling missing ones, so switching models no longer leaves stale inline
  vectors behind. `stats` and `doctor` report chunk vector coverage and stale
  vector counts.

### Review Center

- Pending observations and session lessons in `review`, `pending`, and the TUI are
  now filtered by peer, workspace, and the selected scope, so one project's
  staged memory cannot appear in another project's review queue.
- A Review approval now writes exactly one `conflict_resolutions` row, attributed
  to the review actor (`tui-review` for the Review tab, `tui` for Pending),
  instead of resolving the observation twice.
- Rejected observations record `fact_id = NULL` with the target in
  `conflicting_fact_id`, so a rejection no longer creates a self-pair audit row.
- Conflict keep/archive actions report `kept`/`archived` only when the stored
  fact actually changed; pinned or stale targets now return `failed` with a
  reason instead of a hardcoded success status.

### Maintenance

- Added a dry-run-first `maintain` command: `--jobs` prunes finished job rows
  while keeping the newest `--keep`, `--events` prunes old/overflow events with
  session summaries preserved, and `--provenance` clears provenance refs whose
  target fact or event was purged. Nothing is deleted without `--yes`.
- Completed job payloads are trimmed automatically; queued and failed payloads
  are retained for retries and debugging.
- Turn-history retention stays opt-in and transparent: `event_retention_days`
  and `max_events` continue to drive the existing background prune when set,
  and `maintain --events --older-than-days 90 --max-events 50000` is the
  explicit equivalent (recommended bounds: 90 days, 50000 events).
- Storage hygiene: WAL connections cap the sidecar with a 500-page
  autocheckpoint and a 2 MiB `journal_size_limit`, and the maintenance job
  runs a passive checkpoint, so the `-wal` file no longer stays at its
  multi-megabyte high-water mark.
- The TUI Health tab caches `quick_check` and the latest-backup checksum for 30
  seconds, and the job worker backs idle polling off exponentially
  (`job_idle_max_interval`, default 15 s) instead of waking every second.
- Session purge and event pruning detach dangling provenance pointers (fact
  source event, observation event/resolved fact); `stats` reports them and
  `maintain --provenance --yes` repairs pre-existing rows.

### Review coverage

- `review --json` adds an additive `coverage` object with shown/total counts for
  active facts, pending observations, and session lessons, plus scanned/total
  pair counts and a `partial` flag; `counts` is unchanged.
- The Review queue audits every active-fact pair when the set is at or below
  150,000 pairs and otherwise keeps a finite 30,000-pair cap, reporting
  `coverage.partial`; an explicit `--max-pairs` value still wins. The standalone
  `conflicts` command keeps its 50,000-pair default.
- Conflict auditing now computes lexical and entity features once per fact
  instead of once per pair, so a full 100,000+ pair scan finishes in well under
  a second and the default review no longer hides findings beyond the old
  30,000-pair cutoff.
- The TUI Review and Pending tabs load up to 200 rows each, show the Review tab
  as shown/total with a partial marker, and the empty state names the scanned
  subset instead of claiming the whole queue is clear.

### Lightweight default install and public plugin seams

- The default install is now lightweight: `plugin.yaml` and the base
  `pyproject.toml` dependencies declare only `textual`, `rich`, and `numpy`.
  `torch`, `transformers`, and `sentence-transformers` moved to the optional
  `local-embeddings` extra (`embeddings` remains as a compatibility alias), so
  FTS5-only and BYOK/Ollama installs no longer download the local embedding
  stack. `local-memory setup`, `doctor`, and local-embedding initialization
  report the missing extra without installing packages; CLI, TUI, FTS-only, and
  remote BYOK paths operate cleanly without it. Hermes-managed plugin
  enablement installs only the declared base dependencies; local HF requires
  the optional stack to be provisioned in the environment running Hermes.
- Query rewrite now runs through the public `ctx.llm` / `PluginLlm` seam and
  the plugin-registered `local_memory_query_rewrite` auxiliary task instead of
  importing `plugins.memory.query_rewrite`. Hermes version reporting uses the
  public `hermes_cli.version_info.hermes_user_agent` seam.
- Built-in `MEMORY.md` / `USER.md` promotion keeps its minimal
  `tools.memory_tool` adapter in `core/promotion.py` because Hermes has no
  public plugin writer for the built-in memory store yet; this is the only
  remaining private-core import and is documented for replacement when that
  seam is published.

## [1.1.0] — 2026-12-09

SQLite schema remains **v21**; the seven default agent tools and the zero-LLM
hot path are unchanged.

### Review Center

- Added a read-only `review` queue that aggregates pending observations and
  session lessons, conflict-audit pairs, harmful feedback, and stale facts. It
  makes no LLM calls, loads no embeddings, writes nothing, and needs no schema
  change.
- Added a seventh TUI tab, `1 Review`, with resolution keys: `k` keep left,
  `K` keep right, `b` both valid, `A` archive, `a` approve, and `x` reject. The
  detail pane shows both sides of a conflict plus the audit evidence.
- `hermes local-memory review --json` exposes the same deterministic queue for
  scripts and audits.

### Verified restore

- `backup --restore` now stages the backup, verifies the staged copy, and only
  then swaps it into place with an atomic replace. A failed or tampered backup
  never touches the live database.
- Replacing the live database requires `--replace --yes`, refuses while Hermes
  or another process holds the database file, and creates a fresh verified
  safety backup first.
- Restoring to a side file (`--to PATH`) remains the safe default and leaves the
  live database untouched.

### Documentation

- Added `MANIFESTO.md`, a plain-language statement of the project's local-first,
  inspectable, and conservative memory principles.

### Conflict review

- Replaced hardcoded language-specific slot and purpose patterns with a
  structural single-value replacement check. It detects one value-like span
  inside a stable sentence frame and leaves subject or purpose changes
  ambiguous, so the public code carries no natural-language slot lexicon.
- Conflict token helpers retain only conservative English polarity/update cues;
  language-specific recall and query support remains in the retrieval layer.

### Privacy and portability

- `export --redact-pii` masks emails, phone numbers, payment cards, national
  IDs, and IP addresses in JSONL/Markdown output and in logs emitted during the
  export. Stored facts are never rewritten.
- Secret documentation is consistent across `SECURITY.md`, `README.md`, and
  this changelog: embedding keys are resolved through
  `agent.secret_scope.get_secret`, never by reading profile `.env` files or
  bare process environment variables.

### Recall safety

- `recall` and `preview` mark instruction-like fact snippets, session summaries,
  and turn evidence with `[!suspicious]`. Marked text is still shown as
  untrusted data; it is never hidden, rewritten, or treated as an instruction.

### Phase 1: embedding cutover trust and delete transparency

- Embedding indexes now compare provider and model metadata, not only vector
  width, so a same-dimension model swap (for example 1024d Qwen3 to BGE-M3) is
  detected instead of silently returning partial recall.
- Added `embedding:coverage` to doctor: below 95% coverage is a warning, never a
  failure. `stats` now reports vector counts per model and active-model fact and
  summary coverage. `compact --prune-stale-embeddings` removes vectors for
  inactive models only when the active model has 100% fact and summary
  coverage; reindexing stays a manual `reindex --force` action.
- Hard-delete responses now report `source_event_id`, `source_event_retained`,
  `source_event_shared`, and `source_event_redacted`. `--purge-source` remains
  opt-in and still defaults to false: a unique event is deleted, while an event
  shared by another fact is redacted to `[REDACTED]` and retained.

### Multi-model local embeddings

- Added tested local Hugging Face profiles for Qwen3, BGE small/base/M3,
  Snowflake Arctic, Nomic v1.5/v2-MoE, and multilingual E5, with model-aware
  query/document prompts, manual prefixes, MRL truncation, and a generic
  fallback.
- Local embeddings now default to float32 on CPU, expose opt-in
  `embedding_trust_remote_code`, validate incomplete Hugging Face caches and
  CPU float16 in doctor, and support `reindex --force --all-models` cleanup.
- Setup and configuration labels are generic local-Hugging-Face paths while
  keeping `qwen`/`qwen3` aliases compatible; README and configuration docs list
  the tested ungated models.

### Phase 3: documentation and invariants polish

- README and README.zh-CN now document session inspection and hard deletion,
  including dry-run defaults, `--yes`, `--include-facts`, retained aggregate
  tables, and `compact` after large purges. Added the script-scanning host
  troubleshooting note for Hermes Desktop's lifecycle guard.
- Polished README visual copy so the headless demo database and real rendering
  paths are stated directly.
- AGENTS.md now requires destructive data operations to expose a CLI surface,
  default to dry-run, and require explicit `--yes` confirmation. Scoped repair
  flags remain explicit. Version stays **1.0.5** and schema stays **v21**.

### Phase 2: full session deletion contract and stronger doctor checks

- `purge_session()` and `session purge` now cover every session-bound table:
  events, event chunks, summaries, observations, session scopes, learning
  watermarks, learnings, jobs (matched through `json_extract` for
  `$.session_id`/`$.sessionId` and event ids), summary/fact embeddings, and the
  matching FTS rows. Facts linked through `session_learnings.fact_id` are
  included with `--include-facts`, together with their history, links, outcomes,
  FTS rows, embeddings, and `retrieval_feedback` rows. Dry-run counts expose
  each table.
- Documented schema `v21` retention policy: `retrieval_feedback` stores no
  session id and is cleaned only for facts deleted with `--include-facts`;
  aggregate `recall_metrics` rows contain no raw query text or session id and
  are retained for quality reporting.
- Doctor adds `database:foreign-keys` (`PRAGMA foreign_key_check` plus orphan
  event chunks), `runtime:embedding-backend` (imports torch and
  sentence-transformers when local cache/backend requires them, with a
  `degraded` status and a Hermes plugin-enable hint), and `release:metadata`
  (plugin.yaml, pyproject.toml, `__init__.py`, and CHANGELOG agreement).
- New explicit `hermes local-memory doctor --fix-orphans` repair, including
  `--json` and `--dry-run`; ordinary doctor runs remain read-only. SQLite schema
  remains **v21** and the package remains **1.0.5**.

### Catalog review fixes

- Embedding credentials now resolve only through Hermes's profile-aware
  `agent.secret_scope.get_secret`; the plugin no longer reads dotenv files or
  bare `os.environ` values for API keys. Standalone tests inject a fake secret
  scope instead of mutating the process environment.
- Authenticated embedding requests use a redirect-safe urllib opener that
  refuses cross-origin and HTTPS-downgrade redirects, so a Bearer key cannot
  follow a redirect to another host.
- `doctor --fix` no longer runs pip inside Hermes's Python environment. The
  manifest continues to declare `textual` and `rich` in `python_dependencies`;
  package checks now direct operators to Hermes plugin enablement instead.
- Hermes-home resolution uses injected `hermes_home` or
  `hermes_constants.get_hermes_home()` rather than bare `HERMES_HOME` or
  `~/.hermes` fallbacks. SQLite schema remains **v21**; version remains **1.0.5**.

### Session CLI and defensive purge

- New `hermes local-memory session list|show|purge` commands. `session purge`
  is a read-only dry run by default, prints counts for events, summaries,
  chunks, observations, embeddings, facts, learnings, and jobs, and requires
  `--yes` before writing; `--include-facts` opts into deleting durable facts.
  The CLI resolves the database from the Hermes home/config and never accepts
  a database path argument.
- `purge_session()` now deletes turn chunks by both `session_id` and their
  owning event before removing events, uses bounded subqueries instead of
  materialized `IN (?, ?, ...)` lists, removes session learnings, learning
  watermarks, and session-linked jobs, and returns `session_found` plus the
  post-transaction `foreign_key_check` orphan count. `purge_sessions()` counts
  sessions cleaned by any deletion counter, not only events/summaries.
- Add an explicit `cleanup_orphan_chunks()` maintenance helper for chunks
  whose event no longer exists; normal reads never run it implicitly.
  SQLite schema remains **v21**; package version remains **1.0.5**.

## [1.0.5] — 2026-12-09

Release polish for the CLI, TUI, and time-bound facts. SQLite schema remains
**v21**; the seven default agent tools and the zero-LLM hot path are unchanged.

### CLI experience

- `hermes local-memory --help` now carries the plugin description in Gruvbox
  green, grouped command sections, and a Gruvbox-toned Guide and Examples block.
  ANSI styling survives Hermes's speculative stdout redirect and falls back to
  plain text for non-TTY output, `NO_COLOR`, and `TERM=dumb`.
- Human `setup` output distinguishes first-run initialization from an already
  active install and prints the exact ready message.
- `doctor` prints the exact healthy summary when every check passes, or a single
  actionable needs-attention line otherwise.

### TUI

- Decluttered the persistent footer to `q Quit`, `? Help`, `/ Search`, and
  `^p Palette`, with contextual actions for Facts (`n Add`, `e Edit`, `P Pin`,
  `d Delete`, `u Undo`), Sessions (`Enter Inspect`, `d Purge session`), and
  Health (`c Compact DB`). Refresh, context preview, un-supersede, helpful
  feedback, and trace/trash moved to Help and the command palette.
- Sessions now have an interactive purge confirmation showing the session ID,
  event/summary counts, and an `Include facts` checkbox that defaults to off.
- Health's `c Compact DB` runs safe SQLite compaction and reports the result.

### Time-bound facts

- Extraction can populate `valid_to` for clear one-off events and schedules,
  with malformed dates discarded safely. Recurring and durable facts keep
  `valid_to` NULL.
- Active recall, profile/facts prefetch, and search include future time-bound
  facts and exclude facts whose `valid_to` has passed. Expired rows remain in
  SQLite for history/inspection and are kept separate from Trash.

### Dependencies

- The local embedding stack (`torch`, `transformers`, `sentence-transformers`,
  `numpy`) is part of the base dependency set in `pyproject.toml` and
  `plugin.yaml`, so Hermes installs it into the plugin runtime environment. CI
  installs the project without dependencies and adds only its lightweight test
  tools, so the release checks do not download CUDA wheels. Version remains
  **1.0.5** and schema stays **v21**.

## [1.0.4] — 2026-12-08

Release polish for live context inspection, TUI ergonomics, and recall safety.
SQLite schema remains **v21**; the seven default agent tools and the zero-LLM
hot path are unchanged.

### Batch #3 — recall safety and profile quality

- Prefetch prefers active/current facts over retired duplicates; active facts
  are retrieved first, retired rows are capped, and historical rows must not
  crowd out active context.
- Historical query detection no longer treats bare "history"/"historical" as a
  past-state cue; explicit temporal phrases still trigger the historical arm.
- Active-session lineage exclusion tracks the current session and direct parent
  IDs across compression/switching; no ancestor table exists in schema v21.
- Atomic Profile rendering drops truncated cached bullets and stale
  `MEMORY.md`/`USER.md` mirrors instead of showing mid-sentence fragments.
- Pinned Profile items are tagged `[pinned]`; facts use compact `[F#id]` IDs in
  prefetch so agents can update/forget without a redundant search round-trip.

### Batch #4 — live context preview and plugin ergonomics

- New `hermes local-memory preview` command: optional query (blank previews the
  baseline profile + pinned rules), `--scope`, `--budget`, `--session`,
  `--historical`, `--json`, and `--raw`. The human view is terminal-width aware,
  word-wrapped with hanging indents, TTY-gated colors respecting `NO_COLOR`,
  collapsed safety-preamble note, section hierarchy, budget bars, historical
  gate, fact-pool counts, excluded sessions, and omission reasons; `--raw`
  prints the exact verbatim block sent to the LLM.
- TUI Context Preview uses the same word-wrapped section/budget renderer for
  consistent readability with the CLI.
- New TUI **Context Preview** tab (`6`) with editable query/budget and the same
  faithful block + budget/diagnostics (Enter or `Ctrl+R`).
- `sync_turn()` skips cron, heartbeat and gateway-notification turns; oversized
  turns are split on paragraph/sentence/word boundaries instead of raw slices.
- Compression/rewind preserve active session lineage; explicit `/new`,
  `/resume`, and `/branch` boundaries reset it cleanly.
- Search tool descriptions now distinguish distilled active facts
  (`search`), high-level summaries (`search_sessions`), and raw verbatim turns
  (`search_events`); missing-query errors include actionable hints.
- `local_memory_add` no longer advertises outcome/evidence fields; the Python
  handler remains backward compatible and `local_memory_record_outcome` owns
  that surface.

### Verification

- 576 unit/integration tests; ruff; TUI smoke; focused TUI async-settle stress
  runs; live `hermes local-memory tui --smoke-test` and `preview` checks.

## [1.0.3] — 2026-12-07

Release polish focused on operator trust, repository clarity, and SQLite/CLI/TUI
resilience. SQLite schema remains **v21**; the seven default agent tools and
zero-heavy-import hot path are unchanged.

### Evidence and operator health

- Additive heuristic recall metadata: `evidence_tier` (`supported` / `related` /
  `none` / `unjudged`), `abstention_reason`, `candidate_count`, and
  `top_signal`. These are deterministic signals, not calibrated probabilities,
  and do not change existing result keys or tool schemas.
- `stats.health` now reports orphaned embeddings, dangling links, duplicate
  active facts, and **identity-based** FTS gaps (`fts_missing_rows`,
  `fts_orphan_rows`, `fts_row_mismatch`), with `healthy` derived from all checks.

### Repository layout and documentation

- Organize 34 internal modules into the `core/` subpackage (history-preserving
  `git mv`), keeping only plugin entrypoints at the root. Wheels install as
  `hermes_local_memory.core` / `hermes_local_memory.tui` with no top-level
  `core` package or dependency changes.
- Overhaul `README.md` and add a full Simplified Chinese `README.zh-CN.md`, both
  with language switchers; refresh `assets/architecture.svg` and
  `assets/pipeline.svg` with roomier layouts and the `local-memory × Hermes`
  header lockup.

### SQLite, CLI, TUI and portability reliability

- `stats` and `compact --dry-run` now use a genuine read-only SQLite connection
  (`mode=ro`, `query_only=ON`): no WAL switch, migration, chmod, or schema
  writes; inspecting a `0444` copy leaves it untouched.
- Clean error boundaries for `stats`, `compact`, `search`, `trace`, and TUI
  startup/refresh on locked, read-only, corrupt, or newer-schema databases;
  partial `MemoryStore`/`SessionRecall`/`EmbeddingIndex` handles are closed.
- Optional `EmbeddingIndex` initialization failures now warn and fall back to
  deterministic FTS5 lexical recall instead of aborting `search`/`trace`.
- JSONL export streams line-by-line to the 0600 file (or stdout); Markdown is
  bounded with a clean error, and CLI export reports sqlite/memory failures.
- `compact` catches broader SQLite errors and optimizes `event_chunks_fts` in
  addition to the other FTS indexes; dry runs report whether a `facts_fts`
  rebuild is recommended without mutating.

### Verification

- 510 unit/integration tests; ruff; TUI smoke; clean wheel/sdist build and
  isolated install; `hermes plugins validate --install-deps --json` 15/15.

## [1.0.2] — 2026-12-07

Operator maintenance and deeper hardening. SQLite schema stays at **v21**
(unchanged migration chain); the seven default agent tools are unchanged.

### New CLI maintenance commands

- `hermes local-memory stats` (human table + `--json`): instant, read-only
  storage/schema overview (DB/WAL/SHM sizes, journal mode, `0600` check, schema
  v21), memory breakdown (active/deprecated facts, entities, graph edges,
  events, summaries, per-scope counts), embedding coverage, retrieval feedback
  (`helpful`/`harmful`/`stale`), and safely truncated top-recalled facts.
- `hermes local-memory compact` (`--dry-run`, `--vacuum`, `--json`): removes
  orphaned fact embeddings, optimizes FTS5 segments, runs a passive WAL
  checkpoint and `PRAGMA optimize`, and optionally `VACUUM`; reports before/
  after/saved bytes and survives a database locked by another process without
  crashing.

### Security & resilience hardening

- Eliminated the six CodeQL `py/clear-text-logging-sensitive-data` alerts by
  removing credential environment-variable names from CLI/doctor/log output
  (booleans and static labels only); rescan reports **0 open alerts**.
- Validated every dynamic SQL identifier (`_ensure_column`, scope predicates,
  FTS table optimization) and removed string-built column selection; user
  values remain fully parameterized.
- Hardened export/import against symlink writes, non-regular files, invalid
  UTF-8, malformed JSONL, and oversized input (bounded file/line/record sizes);
  exports remain `0600` from creation.
- Added malformed-FTS5-query fuzz coverage (quotes, operators, `NEAR`,
  punctuation, NULs, emoji) across lexical, hybrid, event, summary, and
  turn-chunk search.

### Lightness

- `stats`/`compact` and plugin import/remember/recall load no `rich`,
  `textual`, `torch`, `transformers`, `sentence-transformers`, or `numpy`;
  Rich is now imported lazily for human CLI rendering.
- Fresh FTS5 installs still report `doctor --json` with **0 fail**.

### Compatibility

- Version `1.0.2` across `plugin.yaml`, `pyproject.toml`, `doctor.py`, README,
  and `llms.txt`; schema v21 and Hermes `>=0.21.6` unchanged.

## [1.0.1] — 2026-12-07

Agent experience (AX), first-time UX, and visual-proof polish. SQLite schema
stays at **v21** with the full `v18 -> v21` migration chain unchanged.

### First-time UX: zero-fail fresh install

- A brand-new empty `HERMES_HOME` now demonstrably initializes in Zero-Download
  FTS5 mode: default `doctor --json` reports **0 fail** (a missing first-run
  database is only a warning). Optional local-HF packages are reported as
  optional, not failures, in FTS5/BYOK modes.
- Existing users' explicit `local_memory.json` embedding preferences are never
  rewritten or silently downgraded; a regression test pins both behaviors.
- `trace`/`explain` now reflect the actual recall path in FTS-only mode:
  previously the hybrid semantic floor dropped every fact with no vector
  channel, reporting `facts=0/N`; zero-download users now see the lexical
  candidates that prefetch actually returns (new regression test).

### Agent-first onboarding

- Add `llms.txt`: agent-facing install/configure/verify flow, mode decision
  matrix, a `doctor`-output troubleshooting tree, and strict agent safety rules
  (no raw SQL writes, no secrets, no automatic ~2 GB local-HF installs).
- Add `AGENTS.md`: architectural invariants for coding agents (7 default tools,
  zero-LLM hot path, single SQLite file/WAL/`0600`, schema v21, MIT/zero
  telemetry, redaction) plus the exact lint/test/validation commands.
- README gains a copy-paste “Using an AI Agent?” prompt pointing at
  `llms.txt`, with links to `AGENTS.md` and `docs/RECIPES.md`.
- Add `docs/RECIPES.md` with four verified copy-paste recipes: offline FTS5,
  Ollama local semantic search, BYOK OpenAI-compatible cloud, and subagent/cron
  scoped isolation with promotion.

### Real visual proof

- Add real headless captures from a seeded generic temporary database:
  `assets/tui-preview.svg` (Gruvbox 5-tab TUI) and
  `assets/trace-preview.svg` (Gruvbox-styled trace output), embedded in a new
  README “Inspectable by Design” section with XML/palette tests.
- Document the 1280x640 social-preview render workflow (SVG source committed;
  PNG generated for GitHub upload, not committed).

### Packaging

- Version `1.0.1` across `pyproject.toml`, `plugin.yaml`, `doctor.py`, README
  badge, compatibility docs, and test assertions; dependencies unchanged.
- Ship `docs/RECIPES.md` in the wheel's docs package data.

## [1.0.0] — 2026-12-07

First public open-source debut (MIT). `local-memory` is a local-first
persistent memory provider for Hermes Agent: one SQLite file, zero cloud, zero
telemetry, deterministic recall.

### Memory and retrieval

- SQLite store for durable facts, redacted conversation turns, session
  summaries/cards, FTS5 indexes, and optional embeddings.
- Deterministic hybrid recall: FTS5/BM25, optional vector candidates,
  graph-link expansion, temporal windows, and retrieval feedback fused with
  RRF and calibrated importance/recency/trust features.
- Evidence-sufficiency and answer-type gates suppress unsupported context
  instead of injecting it.
- Bi-temporal `as_of` / belief-time recall with reversible supersede lineage.
- Three pluggable retrieval modes: zero-download FTS5, BYOK OpenAI-compatible
  `/v1/embeddings`, and optional local air-gapped embeddings.
- Zero-LLM hot path; LLM extraction, session summaries, and profile synthesis
  are explicit opt-ins.

### Scopes, automation, and conflicts

- Typed scopes: `global`, `project:<slug>`, `agent:<name>`, and `task:<id>`,
  backward-compatible with legacy `git:`/`dir:` scope strings.
- Subagent and cron/scheduled runs read Global + parent project + their own
  scope, never a sibling's; captures write only to their own scope by default
  (`isolate_subagent_writes`, `isolate_cron_writes`).
- `scopes` listing and `promote-scope` promotion with audit provenance.
- Conflict staging into the Pending queue, duplicate reinforcement, and
  conservative auto-supersede with reversible history.
- Gated session distillation (`improve`) with per-session watermarks, stage
  reports, consolidation, and offline dreaming.

### Portability and feedback

- Lossless JSONL export (metadata header plus typed fact/link/outcome/learning
  records) and readable Markdown export; `0600` files, optional secret
  redaction.
- Idempotent JSONL import with `skip` / `stage` / `overwrite` policies,
  `--scope-override`, and `--dry-run`.
- Deterministic retrieval feedback (`helpful`, `unhelpful`, `harmful`,
  `stale`) with a bounded ranking modifier (harmful is suppressed) and
  visibility in `trace`, `quality`, and the TUI.

### Operators and interfaces

- Rich human-readable CLI with stable `--json` output, including `trace`,
  `quality`, `scopes`, `export`, `import`, and `feedback`.
- Keyboard-driven five-tab Textual TUI (Facts, Sessions, Pending, Health,
  Trash) with a trace inspector, scope switcher, doctor pane, and quick
  feedback keys.
- Default agent surface stays at seven tools; operator handlers are opt-in via
  `expose_operator_tools`.

### Security, privacy, and packaging

- Local-only storage; database, WAL/SHM sidecars, backups, and exports are
  `0600`; backup directories are `0700`; `PRAGMA secure_delete=ON`.
- Secret-shaped values are redacted before persistence; only embedding-key
  environment variable names are stored in configuration.
- Verified backups with SHA-256 sidecars, transactional migrations, and
  `doctor` diagnostics with safe repairs.
- MIT license; runtime dependencies are `textual` and `rich` with declared
  upper bounds; local embedding packages remain optional extras.
- Schema v21, with the full v18 -> v19 -> v20 -> v21 migration chain preserved.
