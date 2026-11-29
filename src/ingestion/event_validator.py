"""Validation of Canonical Events.

``validate_event`` checks ONE event on its own. A single event may name a
parent that has not arrived yet, so it never checks that the parent exists.

``validate_session`` checks a COMPLETE session before graph construction:
shared session id, unique ids, parents that exist, no cycles, and timestamp
order. Nothing is repaired or dropped; a bad event raises.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from datetime import datetime, timedelta
from typing import Any

from src.ingestion.event_schema import (
    CANONICAL_EVENT_KEYS,
    EVENT_TYPES,
    MESSAGE_EVENT_TYPES,
    RETRIEVED_CONTEXT,
    SOURCE_TYPES,
    SOURCE_TYPES_BY_EVENT_TYPE,
    TRUST_LEVELS,
    TRUSTED,
    EventValidationError,
)


def parse_utc_timestamp(value: Any) -> datetime:
    """Parse a timezone-aware UTC timestamp string, or raise."""
    if not isinstance(value, str) or not value.strip():
        raise EventValidationError(
            "INGEST_INVALID_TIMESTAMP", "timestamp must be a non-empty string"
        )
    text = value.strip()
    if text[-1] in "Zz":
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as error:
        raise EventValidationError(
            "INGEST_INVALID_TIMESTAMP", f"cannot parse timestamp {value!r}"
        ) from error
    if parsed.tzinfo is None:
        raise EventValidationError(
            "INGEST_INVALID_TIMESTAMP", f"timestamp has no timezone: {value!r}"
        )
    if parsed.utcoffset() != timedelta(0):
        raise EventValidationError(
            "INGEST_INVALID_TIMESTAMP", f"timestamp is not UTC: {value!r}"
        )
    return parsed


def _require_text(event: Mapping[str, Any], name: str) -> str:
    value = event[name]
    if not isinstance(value, str) or not value.strip():
        raise EventValidationError(
            "INGEST_INVALID_FIELD", f"{name} must be a non-empty string"
        )
    return value


def _optional_text(event: Mapping[str, Any], name: str) -> str | None:
    value = event[name]
    if value is None:
        return None
    return _require_text(event, name)


def validate_event(event: Any) -> dict[str, Any]:
    """Validate one Canonical Event and return a copy of it."""
    if not isinstance(event, Mapping):
        raise EventValidationError("INGEST_NOT_A_MAPPING", "event must be a dictionary")

    missing = [key for key in CANONICAL_EVENT_KEYS if key not in event]
    if missing:
        raise EventValidationError(
            "INGEST_MISSING_FIELD", f"missing field(s): {', '.join(missing)}"
        )
    extra = sorted(set(event) - set(CANONICAL_EVENT_KEYS))
    if extra:
        raise EventValidationError(
            "INGEST_UNEXPECTED_FIELD", f"unexpected field(s): {', '.join(extra)}"
        )

    event_id = _require_text(event, "event_id")
    _require_text(event, "session_id")
    parse_utc_timestamp(event["timestamp"])

    event_type = event["event_type"]
    if not isinstance(event_type, str) or event_type not in EVENT_TYPES:
        raise EventValidationError(
            "INGEST_UNSUPPORTED_EVENT_TYPE", f"unsupported event_type {event_type!r}"
        )

    source_type = event["source_type"]
    if not isinstance(source_type, str) or source_type not in SOURCE_TYPES:
        raise EventValidationError(
            "INGEST_UNSUPPORTED_SOURCE_TYPE", f"unsupported source_type {source_type!r}"
        )
    if source_type not in SOURCE_TYPES_BY_EVENT_TYPE[event_type]:
        raise EventValidationError(
            "INGEST_SOURCE_TYPE_MISMATCH",
            f"source_type {source_type!r} cannot emit {event_type!r}",
        )

    _optional_text(event, "source_id")

    content = event["content"]
    if not isinstance(content, str):
        raise EventValidationError("INGEST_INVALID_FIELD", "content must be a string")
    if event_type in MESSAGE_EVENT_TYPES and not content.strip():
        raise EventValidationError(
            "INGEST_EMPTY_CONTENT", f"{event_type} content cannot be empty"
        )

    parent = _optional_text(event, "parent_event_id")
    if parent == event_id:
        raise EventValidationError("INGEST_SELF_PARENT", "event cannot be its own parent")

    trust = event["trust_level"]
    if not isinstance(trust, str) or trust not in TRUST_LEVELS:
        raise EventValidationError(
            "INGEST_INVALID_TRUST_LEVEL", f"unsupported trust_level {trust!r}"
        )
    if event_type == RETRIEVED_CONTEXT and trust == TRUSTED:
        raise EventValidationError(
            "INGEST_TRUST_ESCALATION", "retrieved content can never be trusted"
        )

    if not isinstance(event["metadata"], Mapping):
        raise EventValidationError("INGEST_INVALID_FIELD", "metadata must be a dictionary")

    return copy.deepcopy(dict(event))


def _linked_ids(metadata: Mapping[str, Any]) -> list[str]:
    """Event ids that the graph builder reads from metadata."""
    linked: list[str] = []
    requested_by = metadata.get("requested_by_event_id")
    if isinstance(requested_by, str):
        linked.append(requested_by)
    retrieved = metadata.get("retrieved_context_event_ids")
    if isinstance(retrieved, (list, tuple)):
        linked.extend(item for item in retrieved if isinstance(item, str))
    return linked


def validate_session(events: Any) -> list[dict[str, Any]]:
    """Validate a complete session and return validated copies, in input order."""
    if not isinstance(events, (list, tuple)) or not events:
        raise EventValidationError(
            "INGEST_EMPTY_SESSION", "a session needs a non-empty list of events"
        )

    validated = [validate_event(event) for event in events]

    session_ids = {event["session_id"] for event in validated}
    if len(session_ids) > 1:
        raise EventValidationError(
            "INGEST_MIXED_SESSIONS",
            f"events belong to several sessions: {sorted(session_ids)}",
        )

    by_id: dict[str, dict[str, Any]] = {}
    for event in validated:
        if event["event_id"] in by_id:
            raise EventValidationError(
                "INGEST_DUPLICATE_EVENT_ID", f"duplicate event_id {event['event_id']!r}"
            )
        by_id[event["event_id"]] = event

    for event in validated:
        parent_id = event["parent_event_id"]
        if parent_id is not None and parent_id not in by_id:
            raise EventValidationError(
                "INGEST_UNKNOWN_PARENT",
                f"{event['event_id']!r} names parent {parent_id!r}, which is not in the session",
            )
        for linked_id in _linked_ids(event["metadata"]):
            if linked_id not in by_id:
                raise EventValidationError(
                    "INGEST_DANGLING_LINK",
                    f"{event['event_id']!r} references {linked_id!r}, which is not in the session",
                )

    for event in validated:
        seen = {event["event_id"]}
        current = event["parent_event_id"]
        while current is not None:
            if current in seen:
                raise EventValidationError(
                    "INGEST_PARENT_CYCLE",
                    f"parent chain from {event['event_id']!r} forms a cycle",
                )
            seen.add(current)
            current = by_id[current]["parent_event_id"]

    for event in validated:
        parent_id = event["parent_event_id"]
        if parent_id is not None:
            parent_time = parse_utc_timestamp(by_id[parent_id]["timestamp"])
            if parent_time > parse_utc_timestamp(event["timestamp"]):
                raise EventValidationError(
                    "INGEST_PARENT_AFTER_CHILD",
                    f"parent {parent_id!r} is later than child {event['event_id']!r}",
                )

    return validated
