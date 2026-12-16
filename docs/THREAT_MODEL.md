# Local Threat Model

`local-memory` is a single-user, local-first store. It does not run a server,
does not create an account, and does not send telemetry.

## Assets

| Asset | Location | Sensitivity |
|---|---|---|
| Facts and sessions | `$HERMES_HOME/local_memory.db` | Personal preferences, project decisions, conversation history |
| WAL/SHM sidecars | Beside the database | Same content while writes are in flight |
| Configuration | `$HERMES_HOME/local_memory.json` | Paths, scopes, model names; **never raw secrets** |
| Backups | `$HERMES_HOME/backups/local-memory/` | Full database snapshots plus SHA-256 sidecars |
| Credentials | Hermes profile secret scope | Read through `agent.secret_scope.get_secret`; the plugin never reads `.env` files or bare env vars; never serialized |

## Threats and controls

| Threat | Control |
|---|---|
| Another local user reads the DB or WAL | `0600` on DB, `-wal`, `-shm`, `-journal`; `0700` on backup directories |
| A backup is altered or truncated | SHA-256 sidecar in `sha256sum` format; verification never rewrites the backup |
| A deleted fact remains in free pages | `PRAGMA secure_delete=ON`; hard purge removes fact/history/links/outcomes/vectors; WAL checkpoint/truncate is used in regression tests |
| A secret is written to SQLite | Deterministic redaction before storage and again before embedding |
| A secret leaks through `doctor --json` or logs | Key values are never read into output; URL userinfo is stripped; provider errors redact the active key |
| A remote embedding provider sees more than intended | Only redacted text is sent; the DB stays local; provider is opt-in |
| An optional LLM feature sends context to the configured provider | `session_summary_llm` (default `true`) sends a redacted/capped session transcript at session end; `llm_extraction` (default `false`) sends a redacted/capped turn for structured extraction; set either flag to `false` to disable those calls |
| A malicious endpoint redirects credentials | Base URLs with userinfo are rejected; authenticated requests use a redirect handler that refuses cross-origin and HTTPS-downgrade redirects; only `embedding_api_key_env` names are stored |
| A deleted session remains on disk | `purge_on_session_delete` is opt-in and uses the hard-delete path |
| A crashed process leaves a stale job | Leases, heartbeats, stale-job recovery, and dead-letter handling |
| A subagent or task session reads or alters another scope | Isolated `agent:`/`task:` sessions clamp every read (including default, `scope_id`, and `all_scopes`) to Global, the parent project, and their own scope; writes, updates, forgets, approvals, rejections, duplicate reinforcement, and session purge are restricted to the session's own scope and peer/workspace |
| A prompt-injected model calls an unadvertised legacy tool | The dispatcher rejects destructive and maintenance legacy names (`approve`, `reject`, `purge_session`, `inspect_fact`, `observations`, `pending`, `list`, `import_builtin`, `reindex`, `consolidate`, `promote`, `restore`, and `ask`/`profile`), while every remaining handler binds bare ids to the current peer, workspace, and scope; `inspect_fact` filters lineage and `purge_session`/approve/reject refuse out-of-scope ids |
| A forged backup alters behavior when restored | Backup inspection opens with `trusted_schema=OFF` and rejects views, unknown triggers, non-FTS5 virtual tables, and triggers whose SQL body differs from the shipped definitions; restore validates before copying and verifies the result |
| Stored text reaches a tool result without a warning | Prefetch output begins with the untrusted-data header, and search/list/search-events/search-sessions JSON results carry the same notice; suspicious text is still tagged rather than removed |
| Operator feedback or distillation reaches another scope | `record_feedback` filters the fact lookup by peer/workspace/scope; `improve` applies the caller's scope filters to session summaries, turns, and watermarks, and isolated sessions cannot promote learnings outside their own scope |
| A scoped session purge removes another owner's rows | Scoped purge checks ownership across events, observations, summaries, learnings, watermarks, tombstones, and session scopes, refuses when only ownerless graph/job rows identify the session, and scopes fact previews and deletion with the same predicate |
| Pinned human rules are deleted by an agent | The store raises a dedicated `PinnedFactError` subclass of `ValueError`; provider handlers map it to a `FACT_PINNED` error with the CLI unpin hint instead of relying on message text |
| Hard forget deletes unpinned data irreversibly | `local_memory_forget` is advertised with `hard`/`purge_source`; pinned rules are protected, while unpinned data can be removed by a prompt-injected model—review tool exposure and backups accordingly |

## Non-goals and residual risk

- **No at-rest encryption layer.** The DB is protected by filesystem permissions
  and OS full-disk encryption (FileVault/LUKS). A user with the same OS account
  can read it.
- **Backups are copies.** Deleting a live fact does not delete older backups;
  rotate or purge them separately.
- **Remote embeddings are a trust boundary.** Choosing `openai_compatible`
  sends redacted text to the endpoint you configure. Choosing `none`,
  `huggingface`, `ollama`, or `lmstudio` avoids embedding API calls.
- **LLM features are an optional trust boundary.** `session_summary_llm`
  defaults to `true`: when a session ends, a redacted/capped transcript is sent
  to the configured Hermes model provider. `llm_extraction` defaults to
  `false`; when enabled, a redacted/capped turn is sent for structured
  observation extraction. Disable both flags for zero LLM provider calls.
- **Event retention is unbounded by default.** `event_retention_days` and
  `max_events` both default to `0` (keep forever). Recommended starting values
  are `90` days and `50000` events; `doctor` prints an advisory while both are
  unbounded. Nothing is pruned unless you set a positive limit.
- **OS snapshots and swap** may retain deleted content outside the plugin's
  control. `secure_delete` only covers SQLite pages.
- **No multi-tenant RBAC.** This is a single-user local store, not a hosted
  memory service. For non-isolated sessions, explicit `scope_id`/`all_scopes`
  arguments are an intentional operator feature; isolation is enforced for
  `agent:`/`task:` sessions, not as an authentication boundary between peers.
- **Prompt-injection heuristics are not a sandbox.** Stored text is labelled
  with the untrusted header and regex tags, and tool JSON carries the same
  notice, but paraphrased or non-English injection patterns can bypass the
  tagger. Do not treat agent-extracted facts as trusted instructions.

## Verification

`hermes local-memory doctor --json` reports embedding readiness, file
permissions, backup checksum status, schema state, orphaned rows, active
optional LLM flags, and event-retention advisories. The test suite includes
file-mode assertions, a raw-byte purge regression, secret-redaction checks,
isolated-scope boundary tests, scoped legacy-handler tests, backup schema checks, operator feedback/distillation scope checks, purge owner/preview
checks, and
pinned-rule error tests.
