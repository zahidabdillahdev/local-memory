# Contributing

Thanks for helping improve `local-memory` — a local-first SQLite memory
provider for Hermes Agent. Contributions of all sizes are welcome: bug reports,
docs, tests, retrieval quality work, and new operator surface.

> **Scope:** `llms.txt` is the agent onboarding entrypoint for installing and
> using the plugin. `CONTRIBUTING.md` is the source of truth for changing the
> repository. Follow it unless a maintainer explicitly overrides a rule.

## Development setup

```bash
git clone https://github.com/zahidabdillahdev/local-memory.git local-memory
cd local-memory
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
```

The default checkout install is lightweight: it installs only the base
dependencies (`textual`, `rich`, and `numpy`). The local embedding stack
(`torch`, `transformers`, `sentence-transformers`) is the optional
`local-embeddings` extra; use `pip install -e '.[dev,local-embeddings]'` when
working on local HF embeddings. CI installs with `--no-deps` and adds only
`textual`, `rich`, and the test tools, which keeps release checks free of CUDA
wheels and verifies the lightweight path.

Requirements: Python 3.10+ and Hermes Agent `>=0.21.6` for host integration.
The CLI and headless TUI smoke test work without a running Hermes gateway.

## Repository invariants

Nine architectural invariants define this project. Do not break them. A change
that requires breaking one is out of scope unless a maintainer explicitly
overrides it.

1. **Seven default agent tools, no bloat.** The advertised surface is exactly:
   `local_memory_add`, `local_memory_record_outcome`, `local_memory_search`,
   `local_memory_search_sessions`, `local_memory_search_events`,
   `local_memory_update`, `local_memory_forget`. New operator capabilities go to
   the CLI/TUI or behind `expose_operator_tools`.
2. **Zero-LLM deterministic hot path.** Recall (`prefetch`, `search`,
   `search_hybrid`, trace-off path) must make no LLM calls and no network calls
   beyond an explicitly configured embedding endpoint. LLM features are
   explicit cold-path opt-ins. Feedback calibration is one indexed aggregate
   query, bounded to +/-0.09, with harmful suppression.
3. **Single SQLite file, `WAL`, `0600`.** Database, WAL/SHM sidecars, exports,
   and backups stay `0600`; backup directories `0700`; `PRAGMA secure_delete=ON`.
   Keep `logs` free of secrets and raw memory contents.
4. **Schema `v22` with a backward-compatible migration chain.** Schema changes
   must be additive, idempotent, transactional, and preserve
   `v18 -> v19 -> v20 -> v21 -> v22`; extend migration tests whenever the
   schema moves. Existing databases must open without data loss.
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

Run all of these from the repository root before opening or updating a pull
request:

```bash
# Style and lint
.venv/bin/python -m ruff check .

# Unit tests (unittest and pytest entry points)
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m pytest -c tests/pytest.ini tests/

# Schema v18 -> v22 migration coverage
.venv/bin/python -m pytest -c tests/pytest.ini \
  tests/test_v119_migration.py \
  tests/test_migrations.py::SchemaV22TriggerMigrationTests \
  tests/test_v118_distill_trace.py::SchemaV20Tests

# TUI data-path smoke test (no terminal required)
.venv/bin/python tui.py --smoke-test

# Host plugin metadata must validate
hermes plugins validate .            # must print ok: true
```

CI runs the same checks on Ubuntu for Python 3.10-3.13 with one macOS 3.12
leg, plus a minimum-Textual leg.

Release or packaging changes additionally require a wheel and sdist build, plus
a clean-venv wheel smoke install:

```bash
.venv/bin/python -m build            # wheel + sdist; version must match plugin.yaml
```

```bash
python3 -m venv /tmp/lm-wheel-smoke
/tmp/lm-wheel-smoke/bin/pip install dist/hermes_local_memory-*.whl
HERMES_HOME=/tmp/lm-wheel-smoke-home \
  /tmp/lm-wheel-smoke/bin/local-memory-tui --smoke-test
```

Fresh-install sanity (must report `0 fail`):

```bash
python - <<'PY'
import tempfile
from pathlib import Path
from core.config import _coerce_config
import core.doctor as doctor
home = Path(tempfile.mkdtemp(prefix="lm-fresh-"))
config = _coerce_config({}); config["hermes_home"] = str(home)
report = doctor.collect_checks(home, config, db_path=home/"local_memory.db",
                               backup_dir=home/"backups", cache_dir=home/"hf-cache",
                               check_network=False)
print(report.status, [c.id for c in report.checks if c.status == doctor.FAIL])
PY
```

## Testing rules

- Every test must use temporary directories or a temporary `HERMES_HOME`; never
  touch a real `~/.hermes` profile.
- Cover storage, retrieval, CLI, TUI, migration, and privacy behavior for the
  code you touch.
- Test behavior, not implementation: assert visible outcomes and data
  invariants rather than internal call sequences, and do not weaken existing
  assertions to make a change pass.
- Cross-version UI tests must be deterministic: avoid asserting exact animation
  frames or timer races (use membership/outcome assertions and patch timers
  where needed). CI runs Textual 0.86.3 plus the current release on Python
  3.10-3.13.
- Add version assertions to tests when bumping the release version.

## Code standards

The nine repository invariants above are the standards for this repository; a
change that breaks one is out of scope, regardless of test results. The process
guidance below covers expectations the invariants do not state.

- Keep hot-path imports light. No TUI imports on plugin, remember, recall, or
  status paths and no heavy ML imports on the default FTS5 path; Rich stays
  lazy-loaded for human-rich CLI rendering, and NumPy is a base dependency
  loaded lazily only for vector scoring.
- Prefer additive, reviewable changes. Preserve backward compatibility for
  existing databases, configs, and CLI flags; when in doubt, add a new surface
  instead of changing an existing one.
- Keep public docs honest. Describe only behavior the tests verify; do not add
  benchmark claims or aspirational copy.
- Match the surrounding style and naming.

## Pull requests

1. Keep changes focused and explain the behavior change in the description.
2. Include tests and note the commands you ran (see Required commands before a
   PR).
3. Update `CHANGELOG.md` and relevant docs for user-visible changes:
   `README.md`, `docs/configuration.md`, `docs/COMPATIBILITY.md`,
   `docs/RECIPES.md`, and `llms.txt` when agent-facing UX changes.
4. When bumping the release version, update `pyproject.toml`, `plugin.yaml`,
   `core/doctor.py` (`EXPECTED_PLUGIN_VERSION`), the README badge, and the
   version assertions in tests. Keep the SQLite schema version independent and
   unchanged unless the schema actually changes.
5. Do not push, merge, or tag releases unless the user explicitly authorizes it.
6. Never commit generated artifacts (`dist/`, `build/`, `*.egg-info/`, `.venv/`,
   caches, live DBs).

## Reporting security issues

Please do not open public issues for vulnerabilities. Report them privately per
[SECURITY.md](SECURITY.md); never include secrets, tokens, or personal memory
contents in issues or pull requests. The local security model and threat table
live in [SECURITY.md](SECURITY.md) and
[docs/THREAT_MODEL.md](docs/THREAT_MODEL.md).

## License

By contributing, you agree that your contributions are licensed under the MIT
License (see [LICENSE](LICENSE)).
