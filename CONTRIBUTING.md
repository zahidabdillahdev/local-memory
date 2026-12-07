# Contributing

Thanks for helping improve `local-memory` — a local-first SQLite memory
provider for Hermes Agent. Contributions of all sizes are welcome: bug reports,
docs, tests, retrieval quality work, and new operator surface.

## Development setup

```bash
git clone https://github.com/zahidabdillahdev/local-memory.git local-memory
cd local-memory
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'

# Optional: local offline embeddings (torch/transformers stack)
.venv/bin/pip install -e '.[embeddings]'
```

Requirements: Python 3.10+ and Hermes Agent `>=0.21.6` for host integration.
The CLI and headless TUI smoke test work without a running Hermes gateway.

## Checks to run before a pull request

```bash
# Style and lint
.venv/bin/python -m ruff check .

# Unit tests (unittest and pytest entry points)
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m pytest -c tests/pytest.ini tests/

# Schema v18 -> v21 migration coverage
.venv/bin/python -m pytest -c tests/pytest.ini \
  tests/test_v119_migration.py tests/test_v118_distill_trace.py::SchemaV20Tests

# TUI data-path smoke test (no terminal required)
.venv/bin/python tui.py --smoke-test

# Package build + clean-venv wheel smoke
.venv/bin/python -m build
python3 -m venv /tmp/lm-wheel-smoke
/tmp/lm-wheel-smoke/bin/pip install dist/hermes_local_memory-*.whl
HERMES_HOME=/tmp/lm-wheel-smoke-home \
  /tmp/lm-wheel-smoke/bin/local-memory-tui --smoke-test
```

CI runs the same checks on Ubuntu and macOS across Python 3.10–3.13, plus a
minimum-Textual leg.

## Code standards

- **Keep the hot recall path zero-LLM.** No model calls and no network calls
  during recall; LLM features are explicit cold-path opt-ins.
- **Keep the agent tool surface small.** The default advertised surface is
  seven tools. Add operator capabilities to the CLI/TUI or behind
  `expose_operator_tools`.
- **Schema changes must be additive, idempotent, and transactional.** Keep the
  `v18 → v19 → v20 → v21` chain working and extend migration tests when the
  schema moves.
- **Redact before persistence.** Secret-shaped values go through the shared
  redactor; never log or store API keys, tokens, or `.env` values.
- **Test behavior, not implementation.** Add focused tests for storage,
  retrieval, CLI, TUI, and migration paths touched by your change.
- **Keep the repo public-safe.** Do not commit live profile databases,
  `local_memory.json` files, personal absolute paths, generated evaluation data,
  or generated caches.

## Pull requests

1. Keep changes focused and explain the behavior change in the description.
2. Include tests and note the commands you ran.
3. Update `CHANGELOG.md` and relevant docs for user-visible changes.
4. For releases, bump the version consistently in `pyproject.toml`,
   `plugin.yaml`, and `core/doctor.py` (and any version assertions in tests).
5. Do not push or merge on behalf of a maintainer unless asked.

## Reporting security issues

Please do not open public issues for vulnerabilities. Follow
[SECURITY.md](SECURITY.md) for private reporting and response expectations.

## License

By contributing, you agree that your contributions are licensed under the MIT
License (see [LICENSE](LICENSE)).
