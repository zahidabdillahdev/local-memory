# Changelog

All notable changes to `local-memory` are documented here. The project follows
[Semantic Versioning](https://semver.org/); the SQLite schema version is
independent of the package version and is called out explicitly.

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
