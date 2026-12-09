# AGENTS.md — contributing to local-memory

This file is for coding agents (and humans) changing this repository. Follow it
unless a maintainer explicitly overrides a rule.

## What this project is

`local-memory` is a local-first persistent memory provider plugin for
[Hermes Agent](https://github.com/NousResearch/hermes-agent). One SQLite file
stores durable facts, redacted conversation turns, session summaries, FTS5
indexes, optional vectors, and retrieval feedback. Retrieval is deterministic
and zero-LLM on the hot path. MIT licensed, zero telemetry, no cloud
dependencies.

## Architectural invariants (do not break)

1. **Seven default agent tools, no bloat.** The advertised surface is exactly:
   `local_memory_add`, `local_memory_record_outcome`, `local_memory_search`,
   `local_memory_search_sessions`, `local_memory_search_events`,
   `local_memory_update`, `local_memory_forget`. New operator capabilities go to
   the CLI/TUI or behind `expose_operator_tools`.
2. **Zero-LLM deterministic hot path.** Recall (`prefetch`, `search`,
   `search_hybrid`, trace-off path) must make no LLM calls and no network
   calls. LLM features are explicit cold-path opt-ins. Feedback calibration is
   one indexed aggregate query, bounded to ±0.09, with harmful suppression.
3. **Single SQLite file, `WAL`, `0600`.** Database, WAL/SHM sidecars, exports,
   and backups stay `0600`; backup directories `0700`; `PRAGMA secure_delete=ON`.
   Keep `logs` free of secrets and raw memory contents.
4. **Schema `v21` with a backward-compatible migration chain.** Schema changes
   must be additive, idempotent, transactional, and preserve
   `v18 -> v19 -> v20 -> v21`; extend migration tests whenever the schema moves.
   Existing databases must open without data loss.
5. **100% MIT, zero telemetry, no accounts/quotas.** No analytics, remote
   config, license checks, or "phone home" behavior. Optional network calls are
   limited to the user-configured embedding endpoint or an explicitly enabled
   LLM feature.
6. **Redact before persistence.** Secret-shaped values are replaced with
   `[REDACTED]` before SQLite, logs, exports, and queued-job payloads. Never
   print `.env` values or API keys.
7. **Local-first UX.** A brand-new empty `HERMES_HOME` must produce
   `doctor --json` with **0 fail** (zero-download FTS5 defaults; local-HF
   packages are optional). Never silently change an existing user's explicit
   `local_memory.json` preferences.
8. **Keep the repo public-safe.** No personal absolute paths (user-home or
   machine-specific directories), no internal benchmark/audit files, no live
   profile databases, no `local_memory.json` from a real profile, no secrets.
9. **Destructive operations are explicit.** Every destructive data operation
   must expose a CLI surface, default to dry-run (`--dry-run`) and require
   explicit confirmation (`--yes`) before mutating stored memory. Scoped repair
   commands may use their own named opt-in flag, such as `--fix-orphans`, but no
   destructive cleanup may run implicitly from reads or diagnostics.

## Layout

| Path | Purpose |
|---|---|
| `__init__.py` | Hermes memory-provider plugin, hooks, tools, capture, recall |
| `cli.py` | Thin host-facing CLI entrypoint (delegates to `core/cli.py`) |
| `core/` | Internal modules: store, scopes, CLI implementation, doctor, import/export, embeddings, retrieval, jobs |
| `core/store.py` | SQLite schema/migrations, FTS5, hybrid recall, feedback |
| `core/scoping.py` | Typed scopes and read/write inheritance |
| `core/cli.py` | `hermes local-memory ...` subcommand implementation |
| `core/doctor.py` | Read-only diagnostics and safe repairs |
| `core/review.py` | Read-only Review Center queue and explicit resolution actions |
| `core/portability.py` | JSONL/Markdown export and idempotent import |
| `core/embeddings.py` | Pluggable embedding backends |
| `tui/` | Textual 7-tab TUI |
| `tui.py` | Root TUI entrypoint wrapper for `python tui.py` |
| `tests/` | Unit/integration/TUI tests (temp dirs only) |
| `docs/` | Compatibility, configuration, threat model, recipes |
| `assets/` | Gruvbox SVG branding, architecture, previews |

## Required commands before a PR

```bash
ruff check .
python -m unittest discover -s tests
pytest -c tests/pytest.ini tests/
python tui.py --smoke-test
hermes plugins validate .            # must print ok: true
```

Release/packaging changes additionally require:

```bash
python -m build                      # wheel + sdist, version must match plugin.yaml
```

and a clean-venv wheel smoke install:

```bash
python3 -m venv /tmp/lm-wheel-smoke
/tmp/lm-wheel-smoke/bin/pip install dist/hermes_local_memory-*.whl
HERMES_HOME=/tmp/lm-wheel-smoke-home \
  /tmp/lm-wheel-smoke/bin/local-memory-tui --smoke-test
```

Fresh-install sanity (must be `0 fail`):

```bash
python - <<'PY'
import tempfile
from pathlib import Path
from config import _coerce_config
import doctor
home = Path(tempfile.mkdtemp(prefix="lm-fresh-"))
config = _coerce_config({}); config["hermes_home"] = str(home)
report = doctor.collect_checks(home, config, db_path=home/"local_memory.db",
                               backup_dir=home/"backups", cache_dir=home/"hf-cache",
                               check_network=False)
print(report.status, [c.id for c in report.checks if c.status == doctor.FAIL])
PY
```

## Testing rules

- Every test must use temporary directories / temporary `HERMES_HOME`; never
  touch a real `~/.hermes` profile.
- Cover storage, retrieval, CLI, TUI, migration, and privacy behavior for the
  code you touch.
- Cross-version UI tests must be deterministic: avoid asserting exact animation
  frames or timer races (use membership/outcome assertions and patch timers
  where needed). CI runs Textual 0.86.3 plus the current release on
  Python 3.10–3.13.
- Add version assertions to tests when bumping the release version.

## Change guidelines

- Keep commits focused; describe the behavior change and list the commands you
  ran.
- Update `CHANGELOG.md` and relevant docs (`README.md`, `docs/configuration.md`,
  `docs/COMPATIBILITY.md`, `docs/RECIPES.md`, `llms.txt` when agent-facing UX
  changes).
- When bumping the version, update `pyproject.toml`, `plugin.yaml`,
  `core/doctor.py` (`EXPECTED_PLUGIN_VERSION`), the README badge, and the version
  assertions in tests. Keep the SQLite schema version independent and unchanged
  unless the schema actually changes.
- Do not push, merge, or tag releases unless the user explicitly authorizes it.
- Never commit generated artifacts (`dist/`, `build/`, `*.egg-info/`, `.venv/`,
  caches, live DBs).

## Security

Report vulnerabilities privately per `SECURITY.md`; do not include secrets,
tokens, or personal memory contents in issues/PRs. The local security model and
threat table live in `SECURITY.md` and `docs/THREAT_MODEL.md`.
