"""Convert raw upstream records into Canonical Events.

The output is a plain dictionary with exactly the ten canonical keys, ready
for ``src.graph.graph_builder.build_session_graph``. Normalization is
deterministic: the same input always gives the same output. Nothing is
invented. A missing event id, session id, timestamp or event type is rejected.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from src.ingestion.event_schema import (
    ASSISTANT_MESSAGE,
    EVENT_TYPES,
    POLICY_DECISION,
    RETRIEVED_CONTEXT,
    TOOL_RESULT,
    USER_MESSAGE,
    EventValidationError,
)
from src.ingestion.event_validator import validate_event
from src.ingestion.provenance import resolve_source_type, resolve_trust_level

# Format A (chat style): a "role" field.
_ROLE_TO_EVENT_TYPE = {
    "user": USER_MESSAGE,
    "assistant": ASSISTANT_MESSAGE,
    "tool": TOOL_RESULT,
    "retrieval": RETRIEVED_CONTEXT,
    "system": POLICY_DECISION,
}

# Format B (typed): an "event_type" / "type" / "category" field. Short names
# are accepted and mapped to canonical names; canonical names pass through.
_TYPE_ALIASES = {
    "user": USER_MESSAGE,
    "assistant": ASSISTANT_MESSAGE,
    "retrieval": RETRIEVED_CONTEXT,
    "tool": TOOL_RESULT,
    "policy": POLICY_DECISION,
}


def get_value(data: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    """Return the first of ``keys`` present (and not None) in ``data``."""
    for key in keys:
        if data.get(key) is not None:
            return data[key]
    return default


def normalize_timestamp(value: Any) -> str:
    """Return a UTC ISO 8601 string, or raise. Never uses the current time.

    Any timezone-aware string or datetime is accepted and expressed in UTC
    (for example a trailing "Z" becomes "+00:00"). Naive timestamps are
    rejected, because guessing a timezone would change the event history.
    """
    if value is None:
        raise EventValidationError("INGEST_MISSING_TIMESTAMP", "timestamp is required")
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        text = value.strip()
        if text and text[-1] in "Zz":
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError as error:
            raise EventValidationError(
                "INGEST_INVALID_TIMESTAMP", f"cannot parse timestamp {value!r}"
            ) from error
    else:
        raise EventValidationError(
            "INGEST_INVALID_TIMESTAMP", f"unsupported timestamp value {value!r}"
        )
    if parsed.tzinfo is None:
        raise EventValidationError(
            "INGEST_INVALID_TIMESTAMP", f"timestamp has no timezone: {value!r}"
        )
    return parsed.astimezone(timezone.utc).isoformat()


def _reconcile(name: str, argument: Any, from_raw: Any, code: str) -> Any:
    """Use the argument or the raw value; reject if both exist and differ."""
    if argument is not None and from_raw is not None and argument != from_raw:
        raise EventValidationError(
            code, f"{name} argument {argument!r} conflicts with raw value {from_raw!r}"
        )
    return argument if argument is not None else from_raw


def _resolve_event_type(raw_event: Mapping[str, Any]) -> str:
    """Return the canonical event type for a raw record (role or typed style)."""
    typed = get_value(raw_event, "event_type", "type", "category")
    if typed is not None:
        if not isinstance(typed, str):
            raise EventValidationError(
                "INGEST_UNSUPPORTED_EVENT_TYPE", f"unsupported event type {typed!r}"
            )
        event_type = _TYPE_ALIASES.get(typed, typed)
    else:
        role = get_value(raw_event, "role", "speaker", "author")
        if not isinstance(role, str):
            raise EventValidationError(
                "INGEST_UNSUPPORTED_EVENT_TYPE", "no event type or role in raw event"
            )
        event_type = _ROLE_TO_EVENT_TYPE.get(role, role)
    if event_type not in EVENT_TYPES:
        raise EventValidationError(
            "INGEST_UNSUPPORTED_EVENT_TYPE", f"unsupported event type or role {event_type!r}"
        )
    return event_type


def normalize_event(
    raw_event: Any,
    session_id: str | None = None,
    source_type: str | None = None,
    source_id: str | None = None,
    trusted_policy_channel: bool = False,
    trusted_user_channel: bool = False,
) -> dict[str, Any]:
    """Normalize one raw record into a validated Canonical Event dictionary."""
    if not isinstance(raw_event, Mapping):
        raise EventValidationError("INGEST_NOT_A_MAPPING", "input event must be a dictionary")

    event_type = _resolve_event_type(raw_event)

    event_id = get_value(raw_event, "event_id", "id")
    if not isinstance(event_id, str) or not event_id.strip():
        raise EventValidationError("INGEST_MISSING_FIELD", "event_id is required")

    # A session id is never invented. conversation_id / task_id are accepted
    # as the same identifier; see docs/event_schema.md.
    resolved_session = _reconcile(
        "session_id",
        session_id,
        get_value(raw_event, "session_id", "conversation_id", "task_id"),
        "INGEST_SESSION_CONFLICT",
    )
    if resolved_session is None:
        raise EventValidationError("INGEST_MISSING_SESSION", "session_id is required")

    timestamp = normalize_timestamp(get_value(raw_event, "timestamp", "created_at", "time"))

    content = get_value(raw_event, "content", "text", "message", default="")
    if not isinstance(content, str):
        raise EventValidationError("INGEST_INVALID_FIELD", "content must be a string")

    metadata: dict[str, Any] = {}
    raw_metadata = raw_event.get("metadata")
    if raw_metadata is not None:
        if not isinstance(raw_metadata, Mapping):
            raise EventValidationError("INGEST_INVALID_FIELD", "metadata must be a dictionary")
        metadata = copy.deepcopy(dict(raw_metadata))
    # Extra source details go in metadata, never in new top-level fields.
    document_id = get_value(raw_event, "document_id", "source_reference")
    if document_id is not None:
        metadata.setdefault("document_id", document_id)
    # The tool identity of a tool_call stays in metadata, not in source_type.
    for link in ("tool_name", "requested_by_event_id", "retrieved_context_event_ids"):
        if raw_event.get(link) is not None:
            metadata.setdefault(link, copy.deepcopy(raw_event[link]))

    resolved_source_type = resolve_source_type(
        event_type,
        _reconcile(
            "source_type",
            source_type,
            raw_event.get("source_type"),
            "INGEST_SOURCE_TYPE_MISMATCH",
        ),
    )
    trust_level = resolve_trust_level(
        event_type,
        trusted_policy_channel=trusted_policy_channel,
        claimed=raw_event.get("trust_level"),
        trusted_user_channel=trusted_user_channel,
    )

    event = {
        "event_id": event_id,
        "session_id": resolved_session,
        "timestamp": timestamp,
        "event_type": event_type,
        "source_type": resolved_source_type,
        "source_id": _reconcile(
            "source_id",
            source_id,
            get_value(raw_event, "source_id", "actor_id"),
            "INGEST_SOURCE_ID_CONFLICT",
        ),
        "content": content,
        "parent_event_id": get_value(raw_event, "parent_event_id", "parent_id", "reply_to"),
        "trust_level": trust_level,
        "metadata": metadata,
    }
    return validate_event(event)
