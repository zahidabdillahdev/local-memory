# Compatibility Matrix

`local-memory` v1.2.0 uses **SQLite schema v22** (additive over the schema
shipped during the 1.x preview line). Migrations are transactional and
additive: existing facts, sessions, vectors, and fingerprint metadata are
preserved, and the full v18 -> v19 -> v20 -> v21 -> v22 chain is covered by
migration tests. Existing databases open and upgrade in place with zero data loss.

| Surface | Supported | Notes |
|---|---|---|
| Hermes Agent | `>=0.21.6` | `on_session_switch` was introduced in this release line. |
| Hermes newer kwargs | `>=0.23.1` | `previous_message` and turn-author fields degrade gracefully on older hosts. |
| Python | `3.10` – `3.13` | CI matrix covers all four. |
| Textual | `>=0.86,<9.0` | Tested against `0.86.3` and `8.2.8`. |
| Rich | `>=13.7` | Used by the CLI renderer. |
| SQLite | Python stdlib SQLite with FTS5 | No server, extension, or ORM. |
| macOS | Apple Silicon and Intel | Default local device is `mps` with CPU fallback. |
| Linux | x86_64 and arm64 | CPU local embeddings. |
| Embeddings | FTS5-only, OpenAI-compatible, local Hugging Face models (Qwen3, BGE, Arctic, Nomic, E5, EmbeddingGemma) | Optional; see `README.md` and `docs/configuration.md`. |
| Schema | v22 | v18 -> v19 -> v20 -> v21 -> v22 chain is covered by migration tests. |

## Hermes hook behavior

| Hook | Behavior when the host predates it |
|---|---|
| `on_session_switch` | Requires `>=0.21.6`; the declared floor covers it. |
| `previous_message` | Read via `kwargs.get`; absent means no previous-turn hint. |
| `agent_context` | Read via `kwargs.get`; absent is treated as `primary`. |
| `platform` | `cron` / `subagent` drive typed `task:` / `agent:` write isolation; absent falls back to `agent_context`. |
| `on_turn_start` author fields | Read via `kwargs.get`; absent means no author metadata. |
| `on_session_delete` | Registered through `ctx.register_hook`; host must support plugin hooks. |

## CI verification

`.github/workflows/ci.yml` runs the suite on Ubuntu for Python 3.10–3.13,
with one macOS 3.12 leg and a Textual `0.86.3` leg. It also builds a wheel and
sdist and installs the wheel in a clean venv.
