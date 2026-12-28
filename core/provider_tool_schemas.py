"""LocalMemoryProvider mixin: Tool schema declarations and the default/operator surface."""

from __future__ import annotations

try:
    from .provider_common import (
        CATEGORIES,
        FACT_MEMORY_KINDS,
        OUTCOME_STATUSES,
        Any,
    )
except ImportError:  # direct import from the plugin directory
    from core.provider_common import (
        CATEGORIES,
        FACT_MEMORY_KINDS,
        OUTCOME_STATUSES,
        Any,
    )


class ProviderToolSchemasMixin:
    """Tool schema declarations and the default/operator surface."""


    def get_tool_schemas(self) -> list[dict[str, Any]]:
        """Expose the small, stable agent-facing surface.

        Advanced maintenance operations remain available through the CLI and
        the backward-compatible handlers below, but are intentionally not
        advertised as agent tools.
        """
        core = {
            "local_memory_add",
            "local_memory_record_outcome",
            "local_memory_search",
            "local_memory_search_sessions",
            "local_memory_search_events",
            "local_memory_update",
            "local_memory_forget",
        }
        if bool(getattr(self, "_config", {}).get("expose_operator_tools", False)):
            core.update(
                {
                    "local_memory_explain",
                    "local_memory_improve",
                    "local_memory_feedback",
                    "local_memory_health",
                    "local_memory_review",
                }
            )
        return [
            schema
            for schema in self._all_tool_schemas()
            if schema.get("name") in core
        ]

    def _all_tool_schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "local_memory_add",
                "description": (
                    "Store one durable fact in local memory. Use for stable user "
                    "preferences, decisions, constraints, project facts, or tool "
                    "setup. Use local_memory_update to edit/correct an existing "
                    "fact in place, local_memory_record_outcome for outcomes or "
                    "evidence, and add with supersedes_id only for a genuinely "
                    "new fact that replaces an old one. Do not store secrets or "
                    "small talk."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "text": {
                            "type": "string",
                            "description": "One short, self-contained fact in the user's language.",
                        },
                        "category": {
                            "type": "string",
                            "enum": sorted(CATEGORIES),
                            "default": "general",
                        },
                        "memory_kind": {
                            "type": "string",
                            "enum": list(FACT_MEMORY_KINDS),
                            "description": (
                                "Optional durable kind: identity (stable user facts), "
                                "knowledge (general facts and preferences), context "
                                "(temporary working state that expires), instruction "
                                "(standing behaviour rules)."
                            ),
                        },
                        "keywords": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional search keywords.",
                        },
                        "importance": {
                            "type": "number",
                            "minimum": 0,
                            "maximum": 1,
                            "default": 0.6,
                        },
                        "supersedes_id": {
                            "type": "integer",
                            "description": (
                                "ID of an old fact that this genuinely new fact "
                                "replaces. Do not use this to edit existing text; "
                                "use local_memory_update for corrections."
                            ),
                        },
                        "scope_id": {
                            "type": "string",
                            "description": (
                                "Omit to inherit/use the active/default scope. "
                                "Pass an explicit non-empty scope (for example "
                                "'git:...') only when intentional. Passing '' "
                                "explicitly targets Global: never pass '' just "
                                "to request the default."
                            ),
                        },
                        "reference_time": {
                            "type": "string",
                            "description": (
                                "Optional business valid_from timestamp "
                                "(ISO-8601 or YYYY-MM-DD); recorded_at remains "
                                "transaction time. Example: '2026-12-07' or "
                                "'2026-12-07T14:30:00Z'."
                            ),
                        },
                    },
                    "required": ["text"],
                },
            },
            {
                "name": "local_memory_record_outcome",
                "description": (
                    "Store a verified success, failure, or workaround lesson with "
                    "its evidence and optional same-scope outcome link. Use this "
                    "instead of add/update for outcomes; local_memory_update is "
                    "for correcting normal facts."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "text": {
                            "type": "string",
                            "description": "Short, self-contained outcome lesson.",
                        },
                        "outcome_status": {
                            "type": "string",
                            "enum": sorted(OUTCOME_STATUSES),
                        },
                        "evidence_exit_code": {
                            "type": "integer",
                            "description": "Optional command/test exit code.",
                        },
                        "evidence_summary": {
                            "type": "string",
                            "description": (
                                "Optional evidence summary; secrets are redacted "
                                "before storage."
                            ),
                        },
                        "verified_by": {
                            "type": "string",
                            "description": "command, test, user, or tool.",
                        },
                        "related_to": {
                            "type": "integer",
                            "description": "Optional same-scope fact id.",
                        },
                        "relation": {
                            "type": "string",
                            "enum": ["outcome_of", "mitigates"],
                            "description": "Optional relation override.",
                        },
                        "scope_id": {
                            "type": "string",
                            "description": (
                                "Omit to inherit/use the active/default scope. "
                                "Pass a non-empty scope only when intentional; "
                                "passing '' explicitly targets Global, not the "
                                "default. Do not pass '' just to inherit."
                            ),
                        },
                    },
                    "required": ["text", "outcome_status"],
                },
            },
            {
                "name": "local_memory_update",
                "description": (
                    "Edit/correct one active fact in place: retires the old fact, "
                    "keeps history, and embeds the corrected version. Use add with "
                    "supersedes_id only for a genuinely new replacement fact; use "
                    "local_memory_record_outcome for outcomes/evidence."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "fact_id": {
                            "type": "integer",
                            "description": "ID of the active fact to replace.",
                        },
                        "text": {
                            "type": "string",
                            "description": "Corrected, self-contained fact.",
                        },
                        "category": {
                            "type": "string",
                            "enum": sorted(CATEGORIES),
                            "description": "Optional new category.",
                        },
                        "memory_kind": {
                            "type": "string",
                            "enum": list(FACT_MEMORY_KINDS),
                            "description": (
                                "Optional new memory kind; keeps the current kind "
                                "when omitted."
                            ),
                        },
                        "keywords": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional new search keywords.",
                        },
                        "importance": {
                            "type": "number",
                            "minimum": 0,
                            "maximum": 1,
                            "description": "Optional new importance.",
                        },
                        "scope_id": {
                            "type": "string",
                            "description": (
                                "Omit to keep the fact's current scope. A non-empty "
                                "value explicitly moves scope. Passing '' targets "
                                "Global and requires allow_scope_move=true; never "
                                "pass '' just to request the default."
                            ),
                        },
                        "allow_scope_move": {
                            "type": "boolean",
                            "default": False,
                            "description": (
                                "Only set true when explicitly moving a fact to "
                                "scope_id='' (Global). Omit for normal edits."
                            ),
                        },
                        "reference_time": {
                            "type": "string",
                            "description": (
                                "Optional business valid_from timestamp for "
                                "out-of-order historical corrections. Example: "
                                "'2026-12-07' or '2026-12-07T14:30:00Z'."
                            ),
                        },
                    },
                    "required": ["fact_id", "text"],
                },
            },
            {
                "name": "local_memory_search",
                "description": (
                    "Search distilled ACTIVE facts with FTS5 lexical search, plus "
                    "semantic recall when enabled. "
                    "Use for preferences, projects, decisions, and constraints. For "
                    "high-level session summaries call local_memory_search_sessions; "
                    "for raw verbatim past wording call local_memory_search_events."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query."},
                        "limit": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 20,
                            "default": 5,
                        },
                        "diagnostics": {
                            "type": "boolean",
                            "default": False,
                            "description": (
                                "Attach per-result ranking signals and evidence "
                                "provenance/validity metadata."
                            ),
                        },
                        "token_budget": {
                            "type": "integer",
                            "minimum": 1,
                            "description": (
                                "Optional total token budget across selected "
                                "results; deduplication still applies first."
                            ),
                        },
                        "category": {
                            "type": "string",
                            "enum": sorted(CATEGORIES),
                            "description": "Optional category filter.",
                        },
                        "memory_kind": {
                            "type": "string",
                            "enum": list(FACT_MEMORY_KINDS),
                            "description": "Optional memory kind filter.",
                        },
                        "scope_id": {
                            "type": "string",
                            "description": (
                                "Omit to search Global + active scope. Pass a "
                                "non-empty exact scope to search just that scope; "
                                "passing '' targets Global only, not the default."
                            ),
                        },
                        "all_scopes": {
                            "type": "boolean",
                            "description": "Search every scope instead of Global + active.",
                            "default": False,
                        },
                        "historical": {
                            "type": "boolean",
                            "description": "Include superseded facts for past-state questions.",
                            "default": False,
                        },
                        "related_limit": {
                            "type": "integer",
                            "minimum": 0,
                            "maximum": 5,
                            "default": 0,
                            "description": (
                                "Attach up to N related fact links per result "
                                "(0 disables; max 5). Related entries carry "
                                "direction, relation, fact id, and a short snippet."
                            ),
                        },
                        "as_of": {
                            "type": "string",
                            "description": (
                                "Optional valid-time reconstruction (ISO-8601 or "
                                "YYYY-MM-DD) for facts true at that date. Example: "
                                "'2025-12-31'."
                            ),
                        },
                        "belief_as_of": {
                            "type": "string",
                            "description": (
                                "Optional system-time belief reconstruction "
                                "(ISO-8601 or YYYY-MM-DD) for what was believed at "
                                "that date. Example: '2026-01-15'."
                            ),
                        },
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "local_memory_search_events",
                "description": (
                    "Search the raw VERBATIM archive of past user and assistant turns. "
                    "Use for exact old wording or when a session summary is not enough; "
                    "for distilled active facts use local_memory_search instead."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query."},
                        "limit": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 20,
                            "default": 8,
                        },
                        "max_chars": {
                            "type": "integer",
                            "minimum": 100,
                            "maximum": 2000,
                            "default": 500,
                            "description": (
                                "Optional snippet length per event in characters "
                                "(100-2000, default 500). Raise it when the exact "
                                "wording matters."
                            ),
                        },
                        "session_id": {
                            "type": "string",
                            "description": "Optional session id filter.",
                        },
                        "role": {
                            "type": "string",
                            "enum": ["user", "assistant"],
                            "description": "Optional role filter.",
                        },
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "local_memory_search_sessions",
                "description": (
                    "Search HIGH-LEVEL summaries of past sessions. Use for what was "
                    "discussed, decided, or left unfinished; for exact wording use "
                    "local_memory_search_events, and for active facts use "
                    "local_memory_search."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query."},
                        "limit": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 10,
                            "default": 5,
                        },
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "local_memory_forget",
                "description": (
                    "Retire or hard-delete one local fact by id. Use this when the "
                    "user asks to forget/delete a fact; retire by default, and use "
                    "hard=true only when permanent deletion is explicit. With "
                    "purge_source=true and hard=true, also purge or redact the "
                    "linked source event, observations, and queued extraction "
                    "payloads. Hard-delete responses include source_event_id, "
                    "source_event_retained, source_event_shared, and "
                    "source_event_redacted so the event outcome is explicit."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "fact_id": {"type": "integer", "description": "Fact id to remove."},
                        "hard": {
                            "type": "boolean",
                            "default": False,
                            "description": "Permanently delete the row instead of retiring it.",
                        },
                        "purge_source": {
                            "type": "boolean",
                            "default": False,
                            "description": (
                                "With hard=true, purge or redact the linked source "
                                "event, observations, and queued extraction payloads."
                            ),
                        },
                    },
                    "required": ["fact_id"],
                },
            },
            {
                "name": "local_memory_restore",
                "description": (
                    "Restore a soft-deleted Trash fact by id and recreate its "
                    "missing embedding when semantic recall is configured."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "fact_id": {
                            "type": "integer",
                            "description": "Trashed fact id to restore.",
                        },
                    },
                    "required": ["fact_id"],
                },
            },
            {
                "name": "local_memory_inspect_fact",
                "description": (
                    "Inspect one fact's trust tier, pinned state, bi-temporal "
                    "timestamps, lineage chain, and linked source event/session."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "fact_id": {
                            "type": "integer",
                            "description": "Fact id to inspect.",
                        },
                    },
                    "required": ["fact_id"],
                },
            },
            {
                "name": "local_memory_list",
                "description": "List active local facts, newest first.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "category": {
                            "type": "string",
                            "enum": sorted(CATEGORIES),
                            "description": "Optional category filter.",
                        },
                        "limit": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 100,
                            "default": 20,
                        },
                    },
                },
            },
            {
                "name": "local_memory_purge_session",
                "description": (
                    "Delete the archived turns and summary for one session. "
                    "Durable facts stay unless include_facts is true, in which "
                    "case facts learned from that session's events are hard-deleted."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "session_id": {
                            "type": "string",
                            "description": "Session id to purge.",
                        },
                        "include_facts": {
                            "type": "boolean",
                            "default": False,
                            "description": "Also hard-delete facts linked to this session's events.",
                        },
                    },
                    "required": ["session_id"],
                },
            },
            {
                "name": "local_memory_stats",
                "description": "Show local memory database statistics.",
                "parameters": {"type": "object", "properties": {}},
            },
            {
                "name": "local_memory_observations",
                "description": (
                    "List staged observations from LLM extraction. Use status=candidate "
                    "to review what has not been resolved yet."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "status": {
                            "type": "string",
                            "enum": ["candidate", "accepted", "resolved", "rejected"],
                        },
                        "limit": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 100,
                            "default": 20,
                        },
                    },
                },
            },
            {
                "name": "local_memory_ask",
                "description": (
                    "Answer a question using local-memory evidence and cite the "
                    "facts/sessions used. Prefer this over guessing when the user "
                    "asks what you remember about them."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "question": {"type": "string"},
                        "limit": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 20,
                            "default": 8,
                        },
                    },
                    "required": ["question"],
                },
            },
            {
                "name": "local_memory_pending",
                "description": (
                    "List observations waiting for approval. These are extracted "
                    "facts below the auto-accept confidence threshold."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "limit": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 100,
                            "default": 20,
                        }
                    },
                },
            },
            {
                "name": "local_memory_approve",
                "description": (
                    "Approve one pending observation or all pending observations. "
                    "Approved observations become durable facts."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "integer", "description": "Observation id."},
                        "all": {"type": "boolean", "default": False},
                        "min_confidence": {
                            "type": "number",
                            "minimum": 0,
                            "maximum": 1,
                            "default": 0,
                        },
                    },
                },
            },
            {
                "name": "local_memory_reject",
                "description": "Reject one pending observation or all pending observations.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "integer", "description": "Observation id."},
                        "all": {"type": "boolean", "default": False},
                    },
                },
            },
            {
                "name": "local_memory_promote",
                "description": (
                    "Promote an approved fact into built-in MEMORY.md or USER.md. "
                    "The built-in write approval gate still applies."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "fact_id": {"type": "integer"},
                        "target": {
                            "type": "string",
                            "enum": ["auto", "memory", "user"],
                            "default": "auto",
                        },
                    },
                    "required": ["fact_id"],
                },
            },
            {
                "name": "local_memory_import_builtin",
                "description": (
                    "Import approved MEMORY.md and USER.md entries into local-memory. "
                    "Duplicates are skipped; use dry_run to preview."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "dry_run": {"type": "boolean", "default": False}
                    },
                },
            },
            {
                "name": "local_memory_consolidate",
                "description": (
                    "Run Dream-lite now: merge near-duplicates, resolve conservative "
                    "contradictions, and rebuild the peer representation. Use dry_run "
                    "to preview changes."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "dry_run": {"type": "boolean", "default": False}
                    },
                },
            },
            {
                "name": "local_memory_profile",
                "description": "Show the latest peer profile representation.",
                "parameters": {"type": "object", "properties": {}},
            },
            {
                "name": "local_memory_feedback",
                "description": (
                    "Record deterministic retrieval feedback for one fact "
                    "(helpful/unhelpful/harmful/stale) so hybrid recall ranking "
                    "and quality reports can calibrate. Operator-only."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "fact_id": {"type": "integer"},
                        "signal": {
                            "type": "string",
                            "enum": ["helpful", "unhelpful", "harmful", "stale"],
                        },
                        "query": {"type": "string", "default": ""},
                        "reason": {"type": "string", "default": ""},
                    },
                    "required": ["fact_id", "signal"],
                },
            },
            {
                "name": "local_memory_reindex",
                "description": (
                    "Build or refresh semantic embeddings for facts and session "
                    "summaries. Requires semantic_recall to be configured."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "target": {
                            "type": "string",
                            "enum": ["all", "facts", "summaries"],
                            "default": "all",
                        },
                        "force": {
                            "type": "boolean",
                            "default": False,
                            "description": (
                                "Delete existing vectors for the active model "
                                "before re-embedding. Use after changing an "
                                "embedding instruction."
                            ),
                        },
                    },
                },
            },
            {
                "name": "local_memory_explain",
                "description": (
                    "Return a deterministic query trace: channels, RRF scores, "
                    "gate reasons, packing, and embedding fallback. Operator-only."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "scope_id": {"type": "string", "default": ""},
                        "as_of": {"type": "string", "default": ""},
                        "belief_as_of": {"type": "string", "default": ""},
                        "top_k": {"type": "integer", "default": 5},
                        "fact_id": {"type": "integer"},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "local_memory_improve",
                "description": (
                    "Distill sessions into gated session_learnings. Operator-only; "
                    "candidates require review unless auto_accept is explicit."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "session": {"type": "string", "default": ""},
                        "since": {"type": "string", "default": ""},
                        "budget": {"type": "integer", "default": 5},
                        "auto_accept": {"type": "boolean", "default": False},
                        "dry_run": {"type": "boolean", "default": False},
                    },
                },
            },
            {
                "name": "local_memory_health",
                "description": (
                    "Read-only operator health snapshot: database metadata, "
                    "health invariants, retrieval/embedding coverage, review "
                    "queue counts, pending observation conflicts, and dangling "
                    "provenance. Never writes, approves, rejects, merges, or "
                    "applies anything. Operator-only."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "scope_id": {
                            "type": "string",
                            "description": (
                                "Optional exact scope filter for review counts; "
                                "omit to count every scope."
                            ),
                        },
                        "all_scopes": {
                            "type": "boolean",
                            "default": True,
                            "description": (
                                "Count review items across all scopes (default "
                                "true when no scope_id is supplied)."
                            ),
                        },
                    },
                },
            },
            {
                "name": "local_memory_review",
                "description": (
                    "Read-only review state: action=list returns the Review "
                    "Center queue with limit/scope filters; action=revalidate "
                    "classifies pending observations (triage, conflict "
                    "annotations, exact duplicates) in strictly dry-run mode. "
                    "Never approves, rejects, merges, or applies anything. "
                    "Operator-only."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["list", "revalidate"],
                            "default": "list",
                        },
                        "limit": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 5000,
                            "default": 60,
                        },
                        "scope_id": {
                            "type": "string",
                            "description": (
                                "Optional exact scope filter for action=list or revalidate."
                            ),
                        },
                        "all_scopes": {
                            "type": "boolean",
                            "default": False,
                            "description": (
                                "List across every scope instead of the "
                                "current scope context."
                            ),
                        },
                        "facts_limit": {
                            "type": "integer",
                            "minimum": 2,
                            "maximum": 2000,
                            "default": 500,
                        },
                        "max_pairs": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 500000,
                        },
                    },
                },
            },
        ]
