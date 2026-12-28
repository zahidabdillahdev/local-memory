# Configuration

`local-memory` reads `local_memory.json` from the active Hermes profile home
(usually `~/.hermes`). A relative `db_path` resolves against that directory.
Environment variables in `db_path` are expanded.

## Core

| Key | Default | Description |
|---|---:|---|
| `db_path` | `local_memory.db` | SQLite database path |
| `prefetch_limit` | `5` | Maximum facts injected per turn |
| `prefetch_relative_floor` | `0.6` | Prefetch drops facts scoring below this fraction of the best match; `0` disables |
| `prefetch_expand_linked` | `true` | Prefetch appends linked neighbor facts; `false` skips that one-hop expansion (hybrid associative graph recall stays controlled by `associative_recall_enabled`) |
| `session_prefetch_limit` | `5` | Base maximum session summaries injected per turn; adaptive expansion may add up to two, up to 5 total, without reducing a larger configured base; `0` disables |
| `prefetch_char_limit` | `6000` | Character budget for the recall block |
| `session_summary_chars` | `300` | L1 summary characters per session |
| `session_card_chars` | `250` | L1 card characters per session |
| `evidence_reserve_chars` | `900` | Budget reserved for L2 turn evidence |
| `skip_builtin_mirrors` | `true` | Avoid duplicating `MEMORY.md` / `USER.md` entries |
| `skip_builtin_imports` | `true` | Skip imported built-in memories during recall |
| `default_importance` | `0.6` | Default importance for new facts |
| `min_trust` | `0.3` | Minimum trust for injected facts |
| `multi_user` | `false` | Derive peer ids from the gateway user |
| `peer_id` | `local-user` | Peer id in single-user mode |
| `workspace_id` | `hermes` | Default workspace |
| `scope_id` | `""` | Explicit scope override; empty means automatic/Global |
| `isolate_subagent_writes` | `true` | Subagent captures write only to their `agent:<name>` scope |
| `isolate_cron_writes` | `true` | Scheduled-run captures write only to their `task:<id>` scope |

## Automatic project scoping and conflicts

| Key | Default | Description |
|---|---:|---|
| `auto_scope` | `true` | Resolve `git:<repo>` / `dir:<folder>` from the working directory |
| `global_categories` | `["user_pref"]` | Categories always written to Global |
| `project_categories` | `["project","decision","tool"]` | Categories written to the active project |
| `conflict_detection` | `true` | Enable the two-stage conflict pipeline |
| `auto_supersede_threshold` | `0.72` | Minimum similarity for high-confidence supersede |
| `conflict_review_threshold` | `0.72` | Similarity above which uncertain conflicts go to Pending |
| `conflict_duplicate_threshold` | `0.94` | Similarity for duplicate refresh |
| `conflict_review_mode` | `pending` | `pending` stages ambiguous conflicts; `coexist` stores them |
| `conflict_candidate_vector` | `0.55` | Semantic candidate floor |
| `conflict_candidate_lexical` | `0.30` | Lexical candidate floor |
| `conflict_candidate_entity` | `0.50` | Entity-overlap candidate floor |
| `reconciliation_cross_source_policy` | `uncertainty` | `uncertainty` stages cross-provenance conflicts for review; `supersede` restores plain supersede |
| `reconcile_confidence_floor` | `0.7` | Minimum confidence for a same-provenance supersede |

With auto-scoping enabled, `user_pref` writes stay Global and project-bound
categories use the active repository/folder. Reads include **Global + active
scope** so legacy unscoped memories remain available while another project's
facts stay isolated. Use `--scope` for an exact scope or `--all-scopes` for
maintenance searches.

Conflict handling is abstention-first. Exact/near duplicates refresh the
existing row, high-confidence factual updates retire the old fact with
`valid_to`, `superseded_by`, and `supersede_reason`, and ambiguous pairs are
staged in `3 Pending` with `conflicts_with: #<id>`. Approving an annotated
observation supersedes the referenced fact; rejecting leaves it untouched.
Set `temporal_arm_weight` above `0` to let historical questions retrieve
superseded facts (shown with a `[superseded YYYY-MM-DD]` marker).

## Memory kinds, provenance, and lifecycle

Every fact carries two schema v24 columns:

- `memory_kind`: `identity` (stable facts about the user), `knowledge`
  (general facts and preferences), `context` (temporary working state), or
  `instruction` (standing behaviour rules). `user_pref` facts default to
  `instruction`; everything else defaults to `knowledge`.
- `provenance_kind`: `turn`, `document`, `upsert`, `reflect`, `elaboration`, or
  `consolidation`. It is derived from `facts.source` when not passed explicitly
  (`builtin-memory`/`builtin-import` -> `document`, `cli`/`review-merge`/
  `restore`/`backfill`/`user` -> `upsert`, everything else -> `turn`).

The schema also stores `source_span_start`, `source_span_end` (character
offsets of the verbatim `evidence` quote in the user turn), `derived_from`
(JSON array of source fact ids), and `observations.memory_kind`.

Authority policy on conflict:

- A fact from a different provenance never supersedes another one while
  `reconciliation_cross_source_policy` is `uncertainty`. The candidate waits
  as a pending observation instead.
- `pinned` facts and `trust_tier = 'human_direct'` facts are never
  auto-superseded.
- A same-provenance update must reach `reconcile_confidence_floor` and stay
  within 0.15 of the target confidence; otherwise it waits for review.

Lifecycle settings:

| Key | Default | Description |
|---|---:|---|
| `context_ttl_days` | `7` | Active `context` facts older than this are soft-expired; `0` disables |
| `lifecycle_expire_enabled` | `true` | Run context expiry in the background `lifecycle` job |
| `lifecycle_expire_interval_hours` | `1` | Minimum hours between expiry sweeps |
| `lifecycle_decay_enabled` | `false` | Opt-in daily decay of `importance` |
| `lifecycle_decay_interval_hours` | `24` | Minimum hours between decay sweeps |
| `lifecycle_decay_floor` | `0.01` | Lowest importance decay can reach |
| `lifecycle_decay_skip_recalled_days` | `30` | Skip decay for facts recalled within this many days |
| `lifecycle_decay_context` | `0.95` | Daily multiplier for `context` facts |
| `lifecycle_decay_knowledge` | `0.995` | Daily multiplier for `knowledge` facts |
| `lifecycle_decay_identity` | `1.0` | Daily multiplier for `identity` facts |
| `lifecycle_importance_context` | `0.5` | Initial importance for new `context` facts |
| `lifecycle_importance_knowledge` | `0.8` | Initial importance for new `knowledge` facts |
| `lifecycle_importance_identity` | `1.0` | Initial importance for new `identity` facts |

Expiry soft-retires a fact (sets `valid_to`, records `fact_history` action
`context_ttl` with reason and actor, removes the fact embedding, and records a
`pipeline_runs` row with `kind="lifecycle"` and `stage="expire"`). Decay only
lowers `importance`; it never deletes or retires a fact. Run either pass on
demand:

```bash
hermes local-memory lifecycle --status
hermes local-memory lifecycle --expire            # dry run
hermes local-memory lifecycle --expire --yes      # apply
hermes local-memory lifecycle --decay --yes       # requires lifecycle_decay_enabled
```

Prefetch adds an `Instructions:` section (up to 3 active non-pinned
`instruction` facts that are not already in Facts or Profile) and an
`Open questions:` section (up to 3 pending conflicts, newest first), both
under the same untrusted-memory header. `local_memory_profile` returns a
`sections` object with `identity`, `knowledge`, `context`, `instruction`, and
`unknowns` lists next to the existing `representation` text.

## Retrieval and fusion

| Key | Default | Description |
|---|---:|---|
| `relevance_min_match_score` | `0.45` | Minimum calibrated session match score |
| `relevance_min_vector` | `0.30` | Minimum vector score for session candidates |
| `turn_retrieval_enabled` | `true` | Enable turn-level candidate rescue |
| `turn_fusion_mode` | `adaptive_blend` | `adaptive_blend`, `max`, or `summary_only` |
| `turn_fusion_alpha_strong` | `0.25` | Turn weight for strong summaries |
| `turn_fusion_alpha_weak` | `0.75` | Turn weight for weak summaries |
| `turn_strong_summary_threshold` | `0.60` | Strong-summary cutoff |
| `advice_fusion_alpha` | `0.0` | Summary-heavy fusion for advice requests |
| `global_coverage_gate` | `0.72` | Minimum query evidence coverage |
| `global_coverage_drop` | `true` | Return no context when evidence is insufficient |
| `global_answer_type_gate` | `true` | Require numbers, dates, durations, names, etc. |
| `global_answer_type_max_coverage` | `1.0` | Coverage above which the answer-type gate is skipped |
| `global_answer_type_drop` | `false` | Drop all context on answer-type failure instead of falling back |
| `global_gate_skip_advice` | `true` | Do not suppress open-ended advice requests |
| `global_coverage_drop_top_score` | `0.70` | Confidence guard for terse queries |
| `global_coverage_borderline_floor` | `0.65` | Coverage below which the low-coverage guard applies |
| `global_coverage_borderline_top_score` | `0.75` | Confidence guard for borderline coverage |
| `hybrid_vector_weight` | `0.45` | Vector weight in fact fusion |
| `hybrid_bm25_weight` | `0.30` | BM25 weight in fact fusion |
| `hybrid_importance_weight` | `0.10` | Importance weight in fact fusion |
| `hybrid_recency_weight` | `0.10` | Recency weight in fact fusion |
| `hybrid_trust_weight` | `0.05` | Trust weight in fact fusion |

### Temporal and entity-graph arms (opt-in)

Both arms are disabled by default so an existing installation keeps its
current retrieval behavior. They use only local SQLite data and the configured
embedding model; neither arm calls an LLM on the retrieval path.

| Key | Default | Description |
|---|---:|---|
| `temporal_arm_weight` | `0.0` | Boost for matching facts and sessions inside a parsed time window; `0` disables |
| `temporal_arm_limit` | `10` | Maximum temporal candidates added |
| `temporal_bucket_count` | `8` | Time buckets used for coverage-aware selection |
| `temporal_reference` | `""` | ISO timestamp used as "now"; empty uses the latest session |
| `entity_graph_weight` | `0.0` | Boost for sessions connected through shared entities; `0` disables |
| `entity_graph_hops` | `2` | Maximum graph traversal depth |
| `entity_graph_seed_limit` | `5` | Base retrieval seeds for graph expansion |
| `entity_graph_limit` | `10` | Maximum graph candidates retained per hop |
| `multilingual_fallback` | `false` | Enable the Indonesian semantic gate fallback |
| `multilingual_min_vector` | `0.36` | Vector floor for balanced semantic admission |
| `multilingual_min_match` | `0.37` | Match floor for balanced semantic admission |
| `multilingual_high_vector` | `0.40` | Vector floor for the high-vector admission band |
| `multilingual_high_vector_match` | `0.30` | Match floor for the high-vector admission band |
| `multilingual_lexical_floor` | `0.40` | Lexical coverage floor for the bilingual bridge |
| `multilingual_lexical_min_vector` | `0.30` | Vector floor for the bilingual bridge |
| `multilingual_candidate_match` | `0.20` | Candidate-stage match floor for Indonesian |
| `multilingual_candidate_vector` | `0.05` | Candidate-stage vector floor for Indonesian |

### Associative fact graph

Hybrid fact recall can follow a bounded neighbourhood over the existing
`fact_links` table. It is deterministic, local-only, and default-enabled; set
`associative_recall_enabled` to `false` to restore the previous behaviour.

| Key | Default | Description |
|---|---:|---|
| `associative_recall_enabled` | `true` | Enable bounded fact-link traversal during hybrid recall |
| `associative_hops` | `2` | Traversal depth, clamped to 1–2 |
| `associative_weight` | `0.12` | Cap on the post-fusion graph boost |
| `associative_hop_decay` | `0.5` | Per-hop score decay |
| `associative_cross_session_bonus` | `0.15` | Additive bonus when an edge bridges two sessions |
| `associative_max_seeds` | `5` | Top recall candidates used as graph seeds |
| `associative_max_edges` | `200` | Maximum active links scanned per recall |

Neighbors are scored with
`edge.weight * edge.confidence * relation_weight * hop_decay ** depth`, plus the
cross-session bonus where applicable. The score is applied as a bounded
post-fusion boost, and strongly connected neighbors can be added as graph-only
candidates. Existing scope/owner, trust, retired/quarantine, and harmful
feedback gates still apply. `hermes local-memory trace --json` reports each
neighbor's `graph_score`, `hop`, and `relation`.

The temporal parser understands common English and Indonesian expressions
(`last week`, `March 2023`, `minggu lalu`, `Maret lalu`, `2 weeks ago`, and
`kemarin`). It returns no window for duration questions such as "how many
months ago", so those queries do not trigger temporal candidate expansion.

Schema v13 adds nullable `occurred_at` and `learned_at` columns to events,
facts, session summaries, and turn chunks. `occurred_at` is when the underlying
event happened; `learned_at` is when local-memory stored it. Existing rows are
migrated idempotently and are never rewritten with invented historical times.

Schema v15 adds `facts.supersede_reason` plus
`observations.conflicts_with` / `conflict_reason` for reversible conflict
lineage. The migration is additive; existing facts, observations, and vectors
are preserved.

Schema v23 adds a nullable `observations.valid_to` column so extracted expiry
times survive the pending-observation queue. The migration is additive:
existing observations keep `NULL` and are never rewritten.

Schema v24 adds `memory_kind`, `provenance_kind`, `source_span_start`,
`source_span_end`, and `derived_from` to `facts`, plus `memory_kind` to
`observations`. The migration is additive: existing facts get `memory_kind =
'knowledge'` (except `user_pref` -> `instruction`) and a `provenance_kind`
backfilled from `source`, with no rows deleted or rewritten otherwise.

### Temporal intent and lineage

`search_hybrid` classifies each query as `general`, `historical`, `change`, or
`date_range`. Temporal scoring uses `occurred_at`, `learned_at`, `valid_from`,
and related timestamps. Invalid or out-of-range date expressions are ignored.

When a change query runs with `include_superseded=True` (or the tool's
`historical=True`), superseded predecessors are loaded through `superseded_by`
and marked with `supersession_of`. The predecessor still has to pass scope,
trust, quarantine, and harmful-feedback checks. `temporal_weight` (or
`temporal_arm_weight` from config) applies a bounded boost only when it is
greater than zero. `adaptive_weights=True` and CLI `--adaptive-weights` use
query-profile RRF weights as an opt-in experiment.

### Search diagnostics and token budget

`search_hybrid` and `local_memory_search` accept optional controls:

- `diagnostics`: adds per-result `signals` (rank positions and vector, BM25,
  RRF, anchor, graph, temporal, and match scores) and `evidence` (source,
  `source_kind` as `user`/`agent`/`other`, validity flags, validity dates,
  provenance ids, `memory_kind`, `provenance_kind`, `source_span_start`, and
  `source_span_end`).
- `memory_kind`: optional filter by `identity`, `knowledge`, `context`, or
  `instruction`. CLI equivalent is `--memory-kind`.
- `token_budget`: positive integer limit on estimated tokens across selected
  rows. Deduplication runs first and pinned rows are preserved where they fit.
  CLI equivalents are `--diagnostics` and `--token-budget N`.

Duplicates are removed after ranking. Near-duplicate checks require the same
token multiset and negation signature, so distinct long facts are not dropped
as duplicates. The lexical fallback for `--adaptive-weights` sets
`min_vector=0.0`, since lexical-only rows have no vector score.

## Embeddings

Semantic recall is opt-in. Without it, FTS5 remains fully functional.
`expose_operator_tools` (default `false`) adds `explain`/`improve`/`feedback`
and the read-only `health`/`review` operator tools to the agent tool list; the
CLI and TUI always expose the corresponding operations. `local_memory_health`
and `local_memory_review` never approve, reject, merge, or apply anything;
`local_memory_review action=list` accepts `limit` up to 5000.
`local_memory_feedback` writes stored retrieval feedback, and
`local_memory_improve` can write because its `dry_run` defaults to `false`.

Use the setup command rather than hand-editing JSON:

```bash
hermes local-memory setup --embedding=fts-only --yes
hermes local-memory setup --embedding=openai-compatible --preset=openai
hermes local-memory setup --embedding=openai-compatible --preset=gemini
hermes local-memory setup --embedding=openai-compatible --preset=ollama
hermes local-memory setup --embedding=huggingface   # consent required
```

### FTS5 only (default, zero download)

```json
{
  "semantic_recall": false,
  "embedding_provider": "none"
}
```

### OpenAI-compatible BYOK

```json
{
  "semantic_recall": true,
  "embedding_provider": "openai_compatible",
  "embedding_preset": "openai",
  "embedding_model": "text-embedding-3-small",
  "embedding_dimensions": 0,
  "embedding_base_url": "https://api.openai.com/v1",
  "embedding_api_key_env": "OPENAI_API_KEY"
}
```

Presets fill `embedding_base_url`, a suggested model, and
`embedding_api_key_env`: `openrouter`, `openai`, `gemini`, `voyage`, `cohere`,
`jina`, `mistral`, `together`, `fireworks`, `ollama`, `lmstudio`, and `custom`.

| Preset | Endpoint | Suggested model | Key env |
|---|---|---|---|
| `openrouter` | `https://openrouter.ai/api/v1` | `openai/text-embedding-3-small` | `OPENROUTER_API_KEY` |
| `openai` | `https://api.openai.com/v1` | `text-embedding-3-small` | `OPENAI_API_KEY` |
| `gemini` | `https://generativelanguage.googleapis.com/v1beta/openai` | `gemini-embedding-001` | `GEMINI_API_KEY` |
| `voyage` | `https://api.voyageai.com/v1` | `voyage-3.5` | `VOYAGE_API_KEY` |
| `cohere` | `https://api.cohere.ai/compatibility/v1` | `embed-v4.0` | `COHERE_API_KEY` |
| `jina` | `https://api.jina.ai/v1` | `jina-embeddings-v3` | `JINA_API_KEY` |
| `mistral` | `https://api.mistral.ai/v1` | `mistral-embed` | `MISTRAL_API_KEY` |
| `together` | `https://api.together.xyz/v1` | `BAAI/bge-large-en-v1.5` | `TOGETHER_API_KEY` |
| `ollama` | `http://127.0.0.1:11434/v1` | `nomic-embed-text` | keyless |

Explicit values always win. The plugin reads the named secret through Hermes's
profile-aware secret scope (`agent.secret_scope.get_secret`); it never reads
`.env` files or bare environment variables for credentials.
`embedding_dimensions: 0` lets the endpoint decide.
Ollama/LM Studio are keyless. A 4xx/5xx/network failure, an unset key, or the
interactive deadline falls back to FTS5 + temporal + graph without crashing;
the reason is visible in `trace` and `quality`.

### Local Hugging Face embeddings

Local embeddings use the optional `local-embeddings` extra (`torch`,
`transformers`, `sentence-transformers`); the base install and Hermes plugin
enablement stay lightweight and do not download that stack. Install the extra
in the Python environment that runs Hermes before selecting this mode:

```bash
# From a checkout / owner-managed environment
python -m pip install -e ".[local-embeddings]"

# Or from an installed distribution
python -m pip install "hermes-local-memory[local-embeddings]"
```

Hermes-managed installations prepare only the plugin's declared base
dependencies; the plugin manager does not select plugin-only extras. Local
embeddings therefore need the optional stack supplied by the environment that
runs Hermes (for example an owner-managed deployment). `doctor` and `setup`
report missing optional packages without installing anything; FTS5 and BYOK
modes remain available without them.

Most tested local profiles are ungated, open-weight SentenceTransformers
checkpoints. Gated models such as `google/embeddinggemma-300m` require
accepting the license on Hugging Face and predownloading the weights before
they can load offline. The model profile supplies the native dimension,
context cap, and prompt/prefix format. A generic fallback works for arbitrary
Hugging Face models, but its performance is unverified.

```bash
hermes local-memory setup --embedding=huggingface \
  --model=BAAI/bge-small-en-v1.5 --dimensions=384 --dtype=float32 --yes
hermes local-memory reindex --force
```

Config shape:

```json
{
  "semantic_recall": true,
  "embedding_provider": "huggingface",
  "embedding_model": "BAAI/bge-small-en-v1.5",
  "embedding_dimensions": 384,
  "embedding_device": "cpu",
  "embedding_dtype": "auto",
  "embedding_max_seq_length": 512,
  "embedding_local_files_only": true,
  "embedding_trust_remote_code": false,
  "embedding_local_batch_size": 8,
  "embedding_warmup": true
}
```

`embedding_dtype: auto` resolves to float32 on CPU and float16 on MPS, except
for profiles that cannot run float16 (EmbeddingGemma resolves to bfloat16 on
MPS). Use float32 explicitly on CPU-only hosts. `embedding_trust_remote_code`
defaults to false; enable it only after reviewing a model repository that
requires custom code.

Turn-chunk vectors are stored inline with the chunks and are model-aware: the
background backfill re-embeds chunks whose vector came from a previous model,
instead of only filling missing vectors, so switching models refreshes them
automatically. `stats --json` and `doctor --json` report chunk vector coverage
(`retrieval.chunk_embedding_coverage` and the embedding check details).

`embedding_warmup` (default `true`) preloads the local model in the background
right after the startup embedding backfill, so the first interactive recall is
not a cold start. It only loads cached local weights when
`embedding_local_files_only` is `true`: it never encodes text, makes no network
call, and does nothing when online model loading is enabled. Warmup failures
are logged and never fail recall or backfill; set it to `false` to keep model
loading fully lazy.

#### Tested model profiles

| Model | Dimensions | Native context | Prompt / prefix | Notes |
|---|---:|---:|---|---|
| `Qwen/Qwen3-Embedding-0.6B` | 1024 | 32K | `query` prompt | Multilingual; instruction-aware |
| `BAAI/bge-small-en-v1.5` | 384 | 512 | none | English; fast CPU baseline |
| `BAAI/bge-base-en-v1.5` | 768 | 512 | none | English; optional query instruction |
| `BAAI/bge-m3` | 1024 | 8192 | none | Multilingual; dense vectors only in this plugin |
| `google/embeddinggemma-300m` | 768 | 2048 | `query` / `document` prompts; prefixes as fallback | MRL; gated (Gemma license); requires bfloat16 or float32 |
| `Snowflake/snowflake-arctic-embed-l-v2.0` | 1024 | 8192 | `query` prompt | Multilingual long context |
| `nomic-ai/nomic-embed-text-v1.5` | 768 | 8192 | `search_query: ` / `search_document: ` | MRL; custom code may require trust flag on older stacks |
| `nomic-ai/nomic-embed-text-v2-moe` | 768 | 512 | `query` / `passage` prompts; prefixes as fallback | MRL; custom code may require trust flag on older stacks |
| `intfloat/multilingual-e5-small` | 384 | 512 | `query: ` / `passage: ` | Multilingual; tiny |

All listed models are ungated except `google/embeddinggemma-300m`, which is a
gated Gemma model: accept the license on Hugging Face, run `hf auth login`, and
predownload it before enabling `embedding_local_files_only`. The plugin does not
load GGUF artifacts directly; use a GGUF-capable server and the
OpenAI-compatible provider if needed.

#### Multi-model switching and cleanup

Vectors are keyed by model in `embeddings`; changing models does not rewrite
facts, history, or links. Old-model vectors are ignored by the active model.
`reindex --force` clears only the active model. To clear every stored model’s
vectors before rebuilding the active model:

```bash
hermes local-memory reindex --force --all-models
```

For evaluating models side by side, use a temporary `HERMES_HOME` and database
per model so old vectors and fingerprints cannot interfere. `doctor` now flags
incomplete Hugging Face downloads (`.incomplete` files or missing weight blobs)
and CPU float16 configurations.

### Dimension mismatch

The active `(provider, model, dimensions)` fingerprint is stored in the v20
`meta` table. If stored vectors disagree with the configured width, vector
scoring is skipped, FTS5 recall continues, and `doctor` reports
`dimension_mismatch` with the exact fix. Run
`hermes local-memory reindex --force` after changing dimensions; it rebuilds
the active model’s vectors and preserves facts, history, and links.
`reindex --force --all-models` clears vectors for every model before rebuilding
the active one. The schema remains unchanged.

## Extraction and consolidation

| Key | Default | Description |
|---|---:|---|
| `llm_extraction` | `false` | Use structured LLM extraction instead of rules |
| `llm_extraction_min_confidence` | `0.65` | Minimum extraction confidence |
| `llm_extraction_max_observations` | `8` | Maximum observations per turn |
| `llm_auto_accept` | `true` | Auto-accept high-confidence observations |
| `llm_auto_accept_min_confidence` | `0.85` | Auto-accept threshold |
| `mem0_resolution_enabled` | `true` | Use ADD/UPDATE/DELETE/NOOP resolution |
| `query_rewrite_on_empty` | `false` | Allow one LLM rewrite for `ask` when evidence is empty; runs through `PluginLlm` and the `local_memory_query_rewrite` auxiliary task |
| `consolidation_enabled` | `true` | Enable Dream-lite consolidation |
| `consolidation_interval_hours` | `24` | Consolidation cadence |
| `consolidation_merge_similarity` | `0.84` | Near-duplicate merge threshold |
| `consolidation_contradiction_similarity` | `0.72` | Contradiction candidate threshold |
| `consolidation_decay_enabled` | `false` | Decay stale low-value facts |
| `representation_enabled` | `true` | Build a peer profile representation |
| `representation_llm_enabled` | `false` | Use the auxiliary LLM for profiles |
| `representation_keep` | `10` | Profile versions retained |
| `representation_max_facts` | `12` | Facts per profile |
| `proactive_evolution_enabled` | `true` | Queue deterministic post-write fact evolution |
| `proactive_evolution_max_links` | `3` | Maximum new/reinforced links per evolved fact |
| `proactive_evolution_min_similarity` | `0.68` | Vector similarity floor for evolution candidates when semantic recall is available |
| `proactive_evolution_lexical_min_similarity` | `0.40` | Lexical similarity floor used when semantic vectors are unavailable (FTS5 candidates) |
| `proactive_evolution_refresh_summary` | `true` | Refresh summaries when older cross-session facts are refined or mitigated |

After a new active fact commits, `proactive_evolution_enabled` queues a
deterministic `evolve_fact` job through the shared post-write helper. It links
the new fact to a few same-owner, same-scope neighbours with typed relations
(`refines`, `supports`, `mitigates`, `related`) using vector similarity when
available and FTS5-ranked lexical candidates otherwise; it respects the
Zettelkasten degree cap and records the run in `fact_history`.
`hermes local-memory maintain --links-backfill --dry-run` previews the same
lexical backfill across active facts, and `--yes` creates only missing links so
repeated runs are idempotent.
If an older cross-session fact is refined or mitigated, a bounded
`refresh_summary` job rebuilds that session's extractive summary — no LLM or
network call is involved.

### Evolution coverage and observability

Provider, CLI, and core fact-create and supersede paths queue through one shared
helper, `core/evolution.py: enqueue_fact_evolution(store, fact_id, *,
config=None, session_id="", scope_id="")`. It checks
`proactive_evolution_enabled` (default `true`), queues one `evolve_fact` job for
each newly written fact only when it is active, non-pinned, and non-quarantined,
and preserves the payload `{fact_id, source_session_id, scope}`. Queueing
happens after the fact write commits; if it fails, the helper logs a warning and
returns `False`, and the write still succeeds. Evolution remains
background-only: no evolution links are generated inline, and the job handler's
`evolve_fact_links` still skips pinned, retired, and quarantined facts.

Covered paths:

- Provider: `_store_fact_with_conflict` (agent add, record outcome,
  auto-capture, built-in `MEMORY.md` add), `_tool_update`, `on_memory_write`
  replace, extraction and Mem0 resolution, and `_tool_import_builtin`.
- CLI: `add`, `record-outcome`, `resolve` (lesson promotion), `approve` (single
  id and `--all`), `import-builtin`, `review --merge --yes`, and `import`.
- Core/store: `store.record_outcome`, `store.promote_session_learning`,
  `core.extraction.ObservationResolver`/`approve_observation`,
  `core.resolution.apply_mem0_decisions` ADD/UPDATE,
  `core.builtin_import.import_builtin_memories`,
  `store.merge_pending_observation`, and `store.import_bundle` /
  `core.portability.import_export`.

`store.add_fact` is the low-level primitive: it queues only when given an
`evolution_config`; production callers pass their loaded config, and the
higher-level write helpers default to the enabled config when no mapping is
passed. The TUI uses `MemoryTUI.config` as its config source: direct add/edit,
the smoke helper, observation approval, session-learning promotion, and Review
actions pass `evolution_config` to `store.add_fact` or the shared helpers, so
`proactive_evolution_enabled: false` queues nothing and enabled/default config
queues one job per new active fact; pinned facts remain skipped.
`MemoryTUIApp` forwards its runtime config and `config_path` into `MemoryTUI`
and keeps both views aligned after load.

TUI Review details show `triage_group` and `classification` when present, plus
`exact duplicate of fact #<id>` when `duplicate_fact_id` exists; the queue
`actions` line, empty/partial coverage text, existing keybindings, and the
200-row Review cap are unchanged. TUI Health details include a compact
`Evolution` section with `evolve_fact` jobs (queued/running/done/failed), link
total and per-relation counts, `facts_with_history`, and the latest timestamp;
missing keys render as `-`, and existing health lines and cache behavior are
unchanged.

No jobs are queued for duplicates, no-ops, dry-runs, read-only commands,
rejected/pending/quarantined observations, already-retired imports or facts,
pinned facts, review conflict keep/coexist, consolidation contradiction
supersedes (retiring an older fact in favor of the existing winner), `restore`,
`unsupersede`, or explicit `maintain --links-backfill`. There is no automatic
mass backfill of older facts. `import --json` summaries and applied
`review --merge --yes --json` results include an `evolution_queued` count.

Observability is read-only and adds no schema or config keys (schema stays
v24):

```bash
hermes local-memory stats --json     # top-level evolution
hermes local-memory health --json    # evolution + job_health.evolve_fact
hermes local-memory status --json    # evolution via store.stats()
```

`store.evolution_health()` returns:

- `jobs` — `{queued, running, done, failed}` counts for `kind="evolve_fact"`.
- `links_by_relation` — active (`valid_to IS NULL`) `origin="evolution"` links
  grouped by relation; `related`, `refines`, `supports`, and `mitigates` are
  always present (zero-filled).
- `facts_with_history` — distinct fact ids with
  `fact_history.action="evolve"`; explicit `--links-backfill` also records this
  history.
- `latest_at` — latest of `latest_history_at` and `latest_job_finished_at`
  (`done` jobs only), or `null` when neither exists.
- `latest_history_at` and `latest_job_finished_at` — the two component
  timestamps.

`store.stats()` and `store.database_overview()` add top-level `evolution`;
`store.job_health()` adds nested `evolve_fact` status counts while preserving
its existing keys (`queued`, `running`, `done`, `failed`, `stale_running`,
`oldest_queued_age_seconds`). `local_memory_stats` (backward-compatible handler)
and `local_memory_health` (opt-in operator tool) expose `evolution`, and
`local_memory_stats` also carries `job_health.evolve_fact`. Existing JSON keys
and human output are unchanged.

### Maintenance triggers

The background `dream` and `consolidate` jobs are woken by a count-or-time
trigger evaluated when the provider initializes. A pending-job check runs
first, so an already queued job is never duplicated.

| Key | Default | Description |
|---|---:|---|
| `dream_interval_hours` | `24` | Dream cadence when the count trigger does not fire |
| `dream_trigger_pending_facts` | `25` | Enqueue dream early once this many active facts are new since the last successful dream run; `0` disables the count trigger |
| `dream_candidate_limit` | `200` | Maximum FTS5 lexical peer candidates recalled per fact in a dream pass; `0` falls back to the full active-fact peer scan |
| `consolidation_interval_hours` | `24` | Consolidation cadence when the count trigger does not fire |
| `consolidation_trigger_pending_observations` | `50` | Enqueue consolidation early once this many candidate observations are new since the last successful consolidation run; `0` disables the count trigger |

By default each fact processed by `dream` recalls at most
`dream_candidate_limit` same-owner, same-scope peers through the FTS5 index
before the existing link, contradiction, duplicate, pinned, negation, and
degree guards are applied. Setting the limit to `0` restores the full
active-fact peer scan. An unavailable FTS5 index (or a fact with no searchable
terms) falls back to that full scan for the affected fact. The dream result,
`pipeline_runs.details` from applied runs, and
`hermes local-memory dream --dry-run` (human and `--json` output) expose
`candidates_scanned` and `full_scan` so the two paths can be compared directly;
dry runs remain read-only and do not persist a stage row.

The count is computed from the last successful run: dream compares active
facts against its id cursor (the indexed primary-key watermark of the last
pass), and consolidation compares candidate observations against the last
successful run's start time. When a count trigger is enabled, the interval
path stays idle if nothing new is pending, so an idle profile does not wake
either job. Setting a threshold to `0` restores the interval-only schedule
(the pre-1.3 behavior) without the idle skip. A previously failed
consolidation run is retried on the next interval even with nothing new
pending. `hermes local-memory status --json` and
`hermes local-memory health --json` expose the latest reason under
`pipeline_runs.by_kind.<kind>.last_trigger_reason` (`count` or `interval`).

## Capture, retention, and backups

| Key | Default | Description |
|---|---:|---|
| `auto_capture` | `true` | Capture durable facts from user turns |
| `auto_capture_min_confidence` | `0.75` | Auto-capture confidence threshold |
| `session_summary_llm` | `true` | Use the auxiliary LLM for session summaries |
| `auto_backfill` | `true` | Import old sessions from `state.db` once |
| `purge_on_session_delete` | `false` | Purge archived turns when a session is deleted |
| `event_retention_days` | `0` | Delete old events; `0` keeps forever |
| `max_events` | `0` | Maximum archived events; `0` is unlimited |
| `auto_backup` | `true` | Create verified periodic backups |
| `backup_dir` | `backups/local-memory` | Backup directory |
| `backup_interval_hours` | `24` | Minimum hours between backups |
| `backup_keep` | `7` | Backup files retained |

Turn history is kept forever by default (`0`/`0`). Set
`event_retention_days` / `max_events` to bound it; the background maintenance
job then prunes proactively (summaries are preserved). Recommended bounds on a
local laptop are `90` days and `50000` events. For an explicit, reviewable pass
without changing config, use the dry-run-first maintenance command:

```bash
hermes local-memory maintain --events --older-than-days 90 --max-events 50000
hermes local-memory maintain --events --older-than-days 90 --max-events 50000 --yes
```

The same command previews or applies `--jobs` retention (finished job rows only,
newest `--keep` preserved) and `--provenance` cleanup (nulls provenance refs
whose fact/event was purged), revalidates observation conflicts with
`--observations`, backfills FTS-only evolution links with `--links-backfill`,
and runs the strictly read-only version/schema claim audit with
`--drift-audit` (which has no apply path). With `--observations`,
`--resolve-exact-duplicates` also resolves exact-duplicate candidate
observations (the flag requires `--observations`), accepting `--by ACTOR`
(default `cli-maintain`) and `--reason TEXT`. Dry-run remains the default and
`--dry-run` wins over `--yes`.

`maintain --observations --resolve-exact-duplicates` resolves only candidate
observations whose normalized text exactly matches an active fact in the
observation's own peer/workspace/scope boundary: status becomes `resolved`,
`resolved_fact_id` points at the existing active fact, and `resolved_by`,
`resolution_reason`, and `resolved_at` record the actor and reason (a custom
`--reason` is recorded with the active fact id appended as
`exact duplicate of active fact #<id>`). It never creates, supersedes, edits,
or deletes facts, never approves or rejects observations, and never writes
`conflict_resolutions` rows; conflict annotations on resolved duplicate
observations are cleared. Stale-annotation cleanup is unchanged, so
`maintain --observations --yes` without the new flag still clears stale
annotations only, and both behaviors run when requested together. Candidate
triage scans at most the newest 5000 observations and reports `partial` when
capped. The observations action reports a nested `duplicate_cleanup` section
and a `resolved_duplicates` count; human output shows eligible/resolved counts
and actor. For example:

```bash
# Preview exact-duplicate resolution without writing
hermes local-memory maintain --observations --resolve-exact-duplicates --dry-run
# Apply with an explicit audit actor and reason
hermes local-memory maintain --observations --resolve-exact-duplicates --yes \
  --by operator --reason "cleaned duplicate candidates"
```

### Stale fact archival

Dream, review, and `maintain --stale` share one deterministic stale predicate in
`core/stale.py` with fixed thresholds (there is no new config key): a fact is
stale when its category is not `user_pref`, `decision`, or `outcome`,
`recall_count` is `0`, age since `created_at` is at least 180 days, and
`importance` is below `0.35`. Pinned facts are never archived by the stale
pass. Review still shows pinned stale facts as stale items with only the
`inspect` action, and dream leaves pinned facts out of its report-only stale
candidates. The stale pass has no automatic trigger in dream, review loading,
background jobs, or startup; it soft-archives facts only when
`maintain --stale --yes` is invoked explicitly.

Preview the pass first (dry-run is the default and `--dry-run` wins over
`--yes`):

```bash
hermes local-memory maintain --stale --dry-run
hermes local-memory maintain --stale --dry-run --json
```

Each pass scans up to 5000 active facts (lowest ids first) and reports
`facts_scanned`, `facts_total`, and `partial` when the active set is larger,
instead of truncating silently. Eligible facts list ids with age, importance,
and a short reason; skipped facts are grouped by `pinned`, `protected_category`,
`too_young`, `recalled`, and `importance_too_high` in `skipped_counts` and
`skipped_ids_by_reason`. JSON is under `actions.stale` with `ok`, `thresholds`
(`age_days` 180, `min_importance` 0.35), `scan_limit`, `eligible`,
`eligible_ids`, `eligible_count`, `skipped`, `skipped_counts`, `skipped_total`,
`skipped_ids_by_reason`, `archived`, `archived_ids`, `archived_count`,
`skipped_at_apply`, `errors`, `actor`, `reason`, `would_archive`, and the
`dry_run`/`apply`/`applied`/`read_only` flags. Human output prints scan
coverage, eligible/archived counts, skip labels, pinned ids, one line per
eligible fact, and a `partial` marker when bounded.

Apply with an explicit actor and optional reason:

```bash
hermes local-memory maintain --stale --yes
hermes local-memory maintain --stale --yes --by operator --reason "quarterly cleanup"
```

Apply re-verifies eligibility under the store lock and a `BEGIN IMMEDIATE`
transaction immediately before each archive; facts that changed so they no
longer qualify appear in `skipped_at_apply`. Only eligible non-pinned facts are
archived, through the existing soft-forget path
(`forget_fact(hard=False, allow_pinned_override=False)`): `valid_to` is set (no
hard delete; the row stays recoverable), fact embeddings are deleted, and
`fact_history` records `action="forget"` with `{"reason": ..., "actor": ...}`
metadata (defaults `cli-maintain` and `stale archive`; a custom `--reason` is
redacted and recorded). Ordinary `forget` metadata is unchanged. Non-eligible
facts are untouched, repeated runs are idempotent, and schema v24 is unchanged.
Archived facts can be recovered with `hermes local-memory restore <fact_id>`,
which returns the fact to active status, writes `restore` history, and refreshes
its embedding when an embedder is configured (`embedding_queued`; otherwise the
restore reports `needs_embedding: true`).

`--by` and `--reason` are accepted only with `--stale` or the existing
`--observations --resolve-exact-duplicates` cleanup; other `maintain` selections
exit with code 2. Without `--stale`, `maintain` behavior is unchanged.

Nothing is deleted or modified unless `--yes` is passed.
Background overhead is bounded too: WAL connections cap the `-wal` sidecar
with a 500-page autocheckpoint and a 2 MiB `journal_size_limit`, the
maintenance job runs a passive checkpoint, and the job worker backs off from
`job_poll_interval` (default `1.0` s) to `job_idle_max_interval` (default `15`
s) while the queue is idle.

New backups are written with mode `0600` and a `<backup>.db.sha256` checksum
sidecar. `hermes local-memory backup --force` returns the digest and checksum
path; `hermes local-memory health` reports checksum verification status.
Existing manual backups are never rewritten or pruned.

Preview a restore without writing:

```bash
hermes local-memory backup --list
hermes local-memory backup --verify latest
hermes local-memory backup --restore latest
```

`--verify` checks the sidecar SHA-256, schema version, integrity, and fact
counts. A restore is a dry run until `--yes` is passed. To write a side copy
while leaving the live database untouched:

```bash
hermes local-memory backup --restore latest --to ./restored.db --yes
```

To replace the live database, close Hermes first and pass both flags:

```bash
hermes local-memory backup --restore latest --replace --yes
```

The replace path stages the backup, verifies the staged copy, creates a fresh
safety backup, refuses while any process holds the database file, and only then
swaps the file atomically. A failed verification or staging step never touches
the live database. Restore reasons such as
`live_database_open_close_hermes` and `safety_backup_failed` are reported as
JSON so scripts can distinguish a refusal from a completed restore.

## Operational commands

```bash
hermes local-memory improve --since 7d --dry-run --json
hermes local-memory improve --session <id> --budget 5
hermes local-memory resolve <lesson-id> --decision approve --by user \
  --reason "confirmed durable preference"
hermes local-memory trace "preferred editor" --json
hermes local-memory quality --since 7d --json   # legacy + current_mode metrics
hermes local-memory maintain --drift-audit --json  # read-only stale version claims
hermes local-memory maintain --stale --dry-run      # preview stale facts; --yes soft-archives eligible non-pinned facts
hermes local-memory health
hermes local-memory doctor
hermes local-memory doctor --fix --dry-run
hermes local-memory status
hermes local-memory reindex --target all
hermes local-memory backup --force
hermes local-memory consolidate --dry-run
hermes local-memory tui
```

`doctor` is read-only by default. It checks `PRAGMA foreign_key_check` plus
orphan `event_chunks`, verifies the configured local embedding backend can
import, and compares the release version in `plugin.yaml`, `pyproject.toml`,
`__init__.py`, and `CHANGELOG.md`. In human output it also performs a
best-effort, 1.5-second GitHub release check and shows an orange update notice
when a newer version exists. The check is cached briefly, never affects the
doctor exit code, and is silent when offline or rate-limited. Disable it with
`hermes local-memory doctor --no-update-check` or
`LOCAL_MEMORY_UPDATE_CHECK=0`.

`doctor --fix` repairs file permissions, missing backup checksums, and orphaned
v18/v19 side rows only. It never installs Python packages and never runs pip in
Hermes's environment. Hermes installs the plugin's declared base dependencies
(`textual`, `rich`, `numpy`) when the plugin is enabled. Local Hugging Face
embeddings need the optional `local-embeddings` extra (`torch`, `transformers`,
`sentence-transformers`), which is not downloaded by default; `doctor` reports
missing optional packages without installing them.

`doctor --fix-orphans` is the explicit repair for orphan `event_chunks` and
side rows. Normal `doctor` runs never remove them. Add `--dry-run` to preview
the orphan count without writing.
