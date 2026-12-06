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
| Credentials | Process environment or `$HERMES_HOME/.env` | Write-only by the plugin; never serialized |

## Threats and controls

| Threat | Control |
|---|---|
| Another local user reads the DB or WAL | `0600` on DB, `-wal`, `-shm`, `-journal`; `0700` on backup directories |
| A backup is altered or truncated | SHA-256 sidecar in `sha256sum` format; verification never rewrites the backup |
| A deleted fact remains in free pages | `PRAGMA secure_delete=ON`; hard purge removes fact/history/links/outcomes/vectors; WAL checkpoint/truncate is used in regression tests |
| A secret is written to SQLite | Deterministic redaction before storage and again before embedding |
| A secret leaks through `doctor --json` or logs | Key values are never read into output; URL userinfo is stripped; provider errors redact the active key |
| A remote embedding provider sees more than intended | Only redacted text is sent; the DB stays local; provider is opt-in |
| A malicious endpoint redirects credentials | Base URLs with userinfo are rejected; only `embedding_api_key_env` names are stored |
| A deleted session remains on disk | `purge_on_session_delete` is opt-in and uses the hard-delete path |
| A crashed process leaves a stale job | Leases, heartbeats, stale-job recovery, and dead-letter handling |

## Non-goals and residual risk

- **No at-rest encryption layer.** The DB is protected by filesystem permissions
  and OS full-disk encryption (FileVault/LUKS). A user with the same OS account
  can read it.
- **Backups are copies.** Deleting a live fact does not delete older backups;
  rotate or purge them separately.
- **Remote embeddings are a trust boundary.** Choosing `openai_compatible`
  sends redacted text to the endpoint you configure. Choosing `none`,
  `huggingface`, `ollama`, or `lmstudio` avoids embedding API calls.
- **OS snapshots and swap** may retain deleted content outside the plugin's
  control. `secure_delete` only covers SQLite pages.
- **No multi-tenant RBAC.** This is a single-user local store, not a hosted
  memory service.

## Verification

`hermes local-memory doctor --json` reports embedding readiness, file
permissions, backup checksum status, schema state, and orphaned rows. The test
suite includes file-mode assertions, a raw-byte purge regression, and
secret-redaction checks.
