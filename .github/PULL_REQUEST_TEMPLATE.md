## Summary

What changed and why? Keep it focused; link related issues.

## Type of change

- [ ] Bug fix
- [ ] New feature / operator surface
- [ ] Retrieval, schema, or migration change
- [ ] Documentation / packaging
- [ ] Security hardening

## Verification

- [ ] `ruff check .`
- [ ] `python -m unittest discover -s tests`
- [ ] `python -m pytest -c tests/pytest.ini tests/`
- [ ] `python tui.py --smoke-test`
- [ ] `python -m build` + clean-venv wheel smoke (when packaging changes)

## Safety checklist

- [ ] Hot recall path remains zero-LLM and network-free.
- [ ] Default advertised agent tool surface remains seven tools (or the change is explicitly operator-gated).
- [ ] Schema changes are additive, idempotent, and covered by migration tests.
- [ ] Secret-shaped values are redacted before persistence; no `.env` values or tokens are logged or stored.
- [ ] No live profile databases, personal absolute paths, or generated caches are committed.
- [ ] `CHANGELOG.md` and relevant docs are updated for user-visible changes.
