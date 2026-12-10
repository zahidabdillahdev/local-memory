# Security Policy

## Supported versions

| Version | Supported |
|---|---|
| `1.1.x` | ✅ Active |
| `1.0.x` | Security fixes only |

## Reporting a vulnerability

Please report security issues **privately** through GitHub Security Advisories
("Report a vulnerability" on the repository's Security tab). Do not open a
public issue, and do not include live secrets, tokens, database dumps, or
personal memory contents in a report.

We aim to acknowledge reports within 72 hours and to provide a remediation
plan within 7 days. Please give us a reasonable window to ship a fix before
public disclosure; coordinated disclosure is appreciated and credited unless
you prefer otherwise.

## Local-first security model

`local-memory` stores facts, redacted conversation turns, summaries, and
optional embeddings in one SQLite database on the local machine. It does not
run a server, create an account, or send telemetry. **No telemetry, zero
quotas, zero accounts.** The hot retrieval path
makes no network calls and requires no cloud service. Network access only
occurs when an operator explicitly configures a remote embedding endpoint or
an LLM-backed feature.

## Data protection

- The SQLite database and its `-wal`, `-shm`, and `-journal` sidecars are
  restricted to mode `0600` when opened. Backup directories are `0700`; new
  backups are `0600`.
- `PRAGMA secure_delete=ON` zeroes freed pages on hard purge; a regression test
  verifies the purged text is absent from raw database/WAL bytes.
- New backups include a `<backup>.db.sha256` sidecar in standard `sha256sum`
  format. `health` reports checksum verification status without rewriting
  existing backups.
- BYOK embedding keys are resolved through the Hermes secret scope
  (`agent.secret_scope.get_secret`) at request time. The plugin never reads the
  profile `.env` or bare process environment variables for credentials, and
  only the secret name is stored in `local_memory.json`. Values are never
  written to config, logs, or `doctor --json`. Base URLs containing userinfo
  are rejected.
- Secret-shaped values are deterministically replaced with `[REDACTED]` before
  persistence, including capture, extraction, event, and queued-job payloads.
  Secret-only facts and observations are rejected rather than stored.
- Exported JSONL/Markdown files are created `0600`; `--redact-secrets` applies
  the same redactor to exported text. `--redact-pii` additionally masks emails,
  phone numbers, payment cards, national IDs, and IP addresses in export output
  and logs; it never rewrites rows in SQLite.
- Manual backups and unrelated files are never modified or pruned by the
  automatic backup rotation.
- The full threat model is in [docs/THREAT_MODEL.md](docs/THREAT_MODEL.md).
- `hermes local-memory doctor` audits these controls without changing data;
  `doctor --fix` only performs the specific safe repairs it reports.

## Network access by mode

| Mode | Network |
|---|---|
| Zero-Download (FTS5) | None |
| BYOK OpenAI-compatible | HTTPS to the exact `embedding_base_url` you configure |
| Local offline embeddings | None after the optional model download |
| LLM extraction / summaries | Only when explicitly enabled |
| Doctor | Optional endpoint reachability probe (offline-safe warning only) |

## Hardening recommendations

- Keep `$HERMES_HOME` and its `local_memory.db` on a disk with appropriate
  filesystem permissions; `0600` protects against other local users, not a
  compromised account.
- Point backups at storage you trust and preserve the `0600`/`0700` modes.
- Treat `local_memory.json` as potentially sensitive metadata even though it
  never contains raw secrets.
- Prefer local embeddings or BYOK with a dedicated key; rotate keys as you
  would for any other tool.
