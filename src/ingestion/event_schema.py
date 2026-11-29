"""Canonical Event contract used by the ingestion module.

The source of truth is ``docs/graph_schema.md`` and
``tests/graph/test_fixtures.py``. This module only restates that
vocabulary in one place so that the normalizer, validator, provenance
code and collector all agree. Nothing here adds fields or values.
"""

from __future__ import annotations

from typing import Final

SCHEMA_VERSION: Final[str] = "1.0.0"

# Every Canonical Event has exactly these ten keys. Optional values are None,
# never an omitted key.
CANONICAL_EVENT_KEYS: Final[tuple[str, ...]] = (
    "event_id",
    "session_id",
    "timestamp",
    "event_type",
    "source_type",
    "source_id",
    "content",
    "parent_event_id",
    "trust_level",
    "metadata",
)

# ---- event types (same vocabulary as docs/graph_schema.md section 4.3) ----
USER_MESSAGE: Final[str] = "user_message"
ASSISTANT_MESSAGE: Final[str] = "assistant_message"
RETRIEVED_CONTEXT: Final[str] = "retrieved_context"
TOOL_CALL: Final[str] = "tool_call"
TOOL_RESULT: Final[str] = "tool_result"
PROPOSED_ACTION: Final[str] = "proposed_action"
POLICY_DECISION: Final[str] = "policy_decision"

EVENT_TYPES: Final[frozenset[str]] = frozenset(
    {
        USER_MESSAGE,
        ASSISTANT_MESSAGE,
        RETRIEVED_CONTEXT,
        TOOL_CALL,
        TOOL_RESULT,
        PROPOSED_ACTION,
        POLICY_DECISION,
    }
)

# Event types whose content must not be empty.
MESSAGE_EVENT_TYPES: Final[frozenset[str]] = frozenset(
    {USER_MESSAGE, ASSISTANT_MESSAGE, RETRIEVED_CONTEXT}
)

# ---- source types (values seen in tests/graph/test_fixtures.py and
# data/raw/pilot_events.jsonl) ----
SOURCE_USER: Final[str] = "user"
SOURCE_ASSISTANT: Final[str] = "assistant"
SOURCE_TOOL: Final[str] = "tool"
SOURCE_DOCUMENT: Final[str] = "document"
SOURCE_DOCUMENT_STORE: Final[str] = "document_store"
SOURCE_POLICY: Final[str] = "policy"

SOURCE_TYPES: Final[frozenset[str]] = frozenset(
    {
        SOURCE_USER,
        SOURCE_ASSISTANT,
        SOURCE_TOOL,
        SOURCE_DOCUMENT,
        SOURCE_DOCUMENT_STORE,
        SOURCE_POLICY,
    }
)

# Which source types may emit which event type. The first entry is the default.
SOURCE_TYPES_BY_EVENT_TYPE: Final[dict[str, tuple[str, ...]]] = {
    USER_MESSAGE: (SOURCE_USER,),
    ASSISTANT_MESSAGE: (SOURCE_ASSISTANT,),
    RETRIEVED_CONTEXT: (SOURCE_DOCUMENT, SOURCE_DOCUMENT_STORE),
    # tool_call: the ASSISTANT issues the call; the tool identity lives in
    # metadata.tool_name. tool_result: the TOOL is the source.
    TOOL_CALL: (SOURCE_ASSISTANT,),
    TOOL_RESULT: (SOURCE_TOOL,),
    PROPOSED_ACTION: (SOURCE_ASSISTANT,),
    POLICY_DECISION: (SOURCE_POLICY,),
}

# TEMPORARY compatibility rule. The pilot dataset (data/raw/pilot_events.jsonl)
# still contains tool_call events with source_type "tool". While this flag is
# True those events are accepted. Remove it (set False, then delete) once the
# dataset owner regenerates the pilot with assistant-sourced tool calls.
ALLOW_LEGACY_TOOL_CALL_SOURCE: bool = True
LEGACY_TOOL_CALL_SOURCE_TYPES: Final[tuple[str, ...]] = (SOURCE_TOOL,)


def allowed_source_types(event_type: str) -> tuple[str, ...]:
    """Source types allowed for an event type. The first is the default."""
    allowed = SOURCE_TYPES_BY_EVENT_TYPE[event_type]
    if event_type == TOOL_CALL and ALLOW_LEGACY_TOOL_CALL_SOURCE:
        return allowed + LEGACY_TOOL_CALL_SOURCE_TYPES
    return allowed


# ---- trust levels: Phase 1 allows only these two ----
TRUSTED: Final[str] = "trusted"
UNTRUSTED: Final[str] = "untrusted"
TRUST_LEVELS: Final[frozenset[str]] = frozenset({TRUSTED, UNTRUSTED})

# Trust is decided by the channel the event came through, never by its text.
# policy_decision is untrusted unless the caller says it arrived through the
# trusted policy channel (see provenance.py).
TRUST_BY_EVENT_TYPE: Final[dict[str, str]] = {
    USER_MESSAGE: UNTRUSTED,
    ASSISTANT_MESSAGE: TRUSTED,
    RETRIEVED_CONTEXT: UNTRUSTED,
    TOOL_CALL: UNTRUSTED,
    TOOL_RESULT: UNTRUSTED,
    PROPOSED_ACTION: UNTRUSTED,
    POLICY_DECISION: UNTRUSTED,
}


class EventValidationError(ValueError):
    """A rejected event. ``code`` is a stable INGEST_* identifier."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"{code}: {message}")
