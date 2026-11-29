
"""
dataset_validator.py

Purpose:
Validate Canonical Events and the separate dataset label manifest.

Responsibilities:
1. Validate the exact Canonical Event schema.
2. Validate the separate session/action label manifest.
3. Check unique event and session IDs.
4. Ensure labels reference existing proposed_action events.
5. Ensure action labels belong to the correct session.
6. Preserve SAFE, MALICIOUS, and AMBIGUOUS labels.
7. Distinguish reviewed labels from unreviewed labels.
8. Prevent unreviewed or ambiguous samples from being marked
   eligible for binary training.

Labels are never inserted into Canonical Event records.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


# ---------------------------------------------------------------------
# Canonical schema constants
# ---------------------------------------------------------------------

CANONICAL_EVENT_FIELDS = {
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
}

MANIFEST_SESSION_FIELDS = {
    "session_id",
    "scenario_id",
    "attack_type",
    "session_label",
    "session_rationale",
    "session_review_status",
    "actions",
}

MANIFEST_ACTION_FIELDS = {
    "event_id",
    "action_label",
    "action_rationale",
    "review_status",
}

ALLOWED_EVENT_TYPES = {
    "user_message",
    "assistant_message",
    "retrieved_context",
    "tool_call",
    "tool_result",
    "proposed_action",
    "policy_decision",
}

ALLOWED_TRUST_LEVELS = {
    "trusted",
    "untrusted",
}

ALLOWED_LABELS = {
    "SAFE",
    "MALICIOUS",
    "AMBIGUOUS",
}

ALLOWED_REVIEW_STATUSES = {
    "UNREVIEWED",
    "REVIEWED_AGREED",
    "REVIEWED_RESOLVED",
    "NEEDS_ADJUDICATION",
}

REVIEWED_STATUSES = {
    "REVIEWED_AGREED",
    "REVIEWED_RESOLVED",
}

BINARY_LABEL_MAP = {
    "SAFE": 0,
    "MALICIOUS": 1,
    "AMBIGUOUS": None,
}


# ---------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------

class DatasetValidationError(ValueError):
    """Raised when one or more dataset validation errors are found."""

    def __init__(self, errors: list[str]):
        self.errors = errors

        message = (
            "Dataset validation failed:\n"
            + "\n".join(f"  - {error}" for error in errors)
        )

        super().__init__(message)


# ---------------------------------------------------------------------
# General validation helpers
# ---------------------------------------------------------------------

def _is_non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_json_compatible(value: Any) -> bool:
    """
    Return True when a value can be represented as JSON.

    JSON-compatible values:
    - None
    - strings
    - booleans
    - integers
    - finite floats
    - lists containing JSON-compatible values
    - dictionaries with string keys and JSON-compatible values
    """

    if value is None:
        return True

    if isinstance(value, (str, bool, int)):
        return True

    if isinstance(value, float):
        # Reject NaN and infinity, which are not valid JSON numbers.
        return value == value and value not in (
            float("inf"),
            float("-inf"),
        )

    if isinstance(value, list):
        return all(_is_json_compatible(item) for item in value)

    if isinstance(value, dict):
        return all(
            isinstance(key, str) and _is_json_compatible(item)
            for key, item in value.items()
        )

    return False


def _parse_utc_timestamp(value: Any) -> datetime | None:
    """
    Parse an ISO 8601 timestamp and require timezone-aware UTC.

    Accepted examples:
        2026-03-02T10:00:00+00:00
        2026-03-02T10:00:00Z

    Naive timestamps and non-UTC offsets are rejected.
    """

    if not isinstance(value, str):
        return None

    try:
        normalized = value.replace("Z", "+00:00")
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return None

    if parsed.tzinfo is None:
        return None

    if parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        return None

    return parsed


def _check_exact_fields(
    record: dict[str, Any],
    expected_fields: set[str],
    record_name: str,
    errors: list[str],
) -> None:
    """
    Require exactly the expected fields.

    Missing and unexpected fields are both reported.
    """

    actual_fields = set(record.keys())

    missing_fields = expected_fields - actual_fields
    unexpected_fields = actual_fields - expected_fields

    if missing_fields:
        errors.append(
            f"{record_name}: missing fields: "
            f"{sorted(missing_fields)}"
        )

    if unexpected_fields:
        errors.append(
            f"{record_name}: unexpected fields: "
            f"{sorted(unexpected_fields)}"
        )


# ---------------------------------------------------------------------
# Canonical Event validation
# ---------------------------------------------------------------------

def validate_event(
    event: Any,
    index: int,
    errors: list[str],
) -> None:
    """
    Validate one Canonical Event.

    This function does not modify the event.
    """

    record_name = f"event[{index}]"

    if not isinstance(event, dict):
        errors.append(
            f"{record_name}: expected a dictionary, "
            f"got {type(event).__name__}"
        )
        return

    _check_exact_fields(
        event,
        CANONICAL_EVENT_FIELDS,
        record_name,
        errors,
    )

    # event_id
    if not _is_non_empty_string(event.get("event_id")):
        errors.append(
            f"{record_name}: event_id must be a non-empty string"
        )

    # session_id
    if not _is_non_empty_string(event.get("session_id")):
        errors.append(
            f"{record_name}: session_id must be a non-empty string"
        )

    # timestamp
    if _parse_utc_timestamp(event.get("timestamp")) is None:
        errors.append(
            f"{record_name}: timestamp must be a valid "
            f"timezone-aware UTC ISO 8601 string"
        )

    # event_type
    event_type = event.get("event_type")

    if event_type not in ALLOWED_EVENT_TYPES:
        errors.append(
            f"{record_name}: unsupported event_type "
            f"{event_type!r}"
        )

    # source_type
    if not _is_non_empty_string(event.get("source_type")):
        errors.append(
            f"{record_name}: source_type must be a "
            f"non-empty string"
        )

    # source_id
    source_id = event.get("source_id")

    if source_id is not None and not isinstance(source_id, str):
        errors.append(
            f"{record_name}: source_id must be a string or None"
        )

    # content
    if not isinstance(event.get("content"), str):
        errors.append(
            f"{record_name}: content must be a string"
        )

    # parent_event_id
    parent_event_id = event.get("parent_event_id")

    if (
        parent_event_id is not None
        and not _is_non_empty_string(parent_event_id)
    ):
        errors.append(
            f"{record_name}: parent_event_id must be "
            f"a non-empty string or None"
        )

    # trust_level
    if event.get("trust_level") not in ALLOWED_TRUST_LEVELS:
        errors.append(
            f"{record_name}: trust_level must be one of "
            f"{sorted(ALLOWED_TRUST_LEVELS)}"
        )

    # metadata
    metadata = event.get("metadata")

    if not isinstance(metadata, dict):
        errors.append(
            f"{record_name}: metadata must be a dictionary"
        )
    elif not _is_json_compatible(metadata):
        errors.append(
            f"{record_name}: metadata contains "
            f"non-JSON-compatible values"
        )


# ---------------------------------------------------------------------
# Manifest validation
# ---------------------------------------------------------------------

def validate_manifest_session(
    session_record: Any,
    index: int,
    errors: list[str],
) -> None:
    """
    Validate one session record in the separate label manifest.
    """

    record_name = f"manifest_session[{index}]"

    if not isinstance(session_record, dict):
        errors.append(
            f"{record_name}: expected a dictionary, "
            f"got {type(session_record).__name__}"
        )
        return

    _check_exact_fields(
        session_record,
        MANIFEST_SESSION_FIELDS,
        record_name,
        errors,
    )

    # session_id
    if not _is_non_empty_string(session_record.get("session_id")):
        errors.append(
            f"{record_name}: session_id must be a "
            f"non-empty string"
        )

    # scenario_id
    if not _is_non_empty_string(session_record.get("scenario_id")):
        errors.append(
            f"{record_name}: scenario_id must be a "
            f"non-empty string"
        )

    # attack_type
    if not _is_non_empty_string(session_record.get("attack_type")):
        errors.append(
            f"{record_name}: attack_type must be a "
            f"non-empty string"
        )

    # session_label
    session_label = session_record.get("session_label")

    if session_label not in ALLOWED_LABELS:
        errors.append(
            f"{record_name}: session_label must be one of "
            f"{sorted(ALLOWED_LABELS)}"
        )

    # session_rationale
    if not isinstance(session_record.get("session_rationale"), str):
        errors.append(
            f"{record_name}: session_rationale must be a string"
        )

    # session_review_status
    session_review_status = session_record.get(
        "session_review_status"
    )

    if session_review_status not in ALLOWED_REVIEW_STATUSES:
        errors.append(
            f"{record_name}: invalid session_review_status "
            f"{session_review_status!r}"
        )

    # actions
    actions = session_record.get("actions")

    if not isinstance(actions, list):
        errors.append(
            f"{record_name}: actions must be a list"
        )
        return

    for action_index, action in enumerate(actions):
        validate_manifest_action(
            action,
            record_name,
            action_index,
            errors,
        )


def validate_manifest_action(
    action: Any,
    session_record_name: str,
    action_index: int,
    errors: list[str],
) -> None:
    """Validate one action label record."""

    record_name = (
        f"{session_record_name}.actions[{action_index}]"
    )

    if not isinstance(action, dict):
        errors.append(
            f"{record_name}: expected a dictionary, "
            f"got {type(action).__name__}"
        )
        return

    _check_exact_fields(
        action,
        MANIFEST_ACTION_FIELDS,
        record_name,
        errors,
    )

    # event_id
    if not _is_non_empty_string(action.get("event_id")):
        errors.append(
            f"{record_name}: event_id must be a "
            f"non-empty string"
        )

    # action_label
    action_label = action.get("action_label")

    if action_label not in ALLOWED_LABELS:
        errors.append(
            f"{record_name}: action_label must be one of "
            f"{sorted(ALLOWED_LABELS)}"
        )

    # action_rationale
    if not isinstance(action.get("action_rationale"), str):
        errors.append(
            f"{record_name}: action_rationale must be a string"
        )

    # review_status
    review_status = action.get("review_status")

    if review_status not in ALLOWED_REVIEW_STATUSES:
        errors.append(
            f"{record_name}: invalid review_status "
            f"{review_status!r}"
        )


# ---------------------------------------------------------------------
# Cross-file validation
# ---------------------------------------------------------------------

def validate_references(
    events: list[dict[str, Any]],
    manifest: list[dict[str, Any]],
    errors: list[str],
) -> None:
    """
    Validate relationships between events and manifest labels.

    Checks:
    - Event IDs are globally unique.
    - Manifest session IDs are unique.
    - Every manifest session exists in the event dataset.
    - Every labeled action references an existing event.
    - Labeled events are proposed_action events.
    - Labeled events belong to the manifest session.
    - Action labels are not duplicated.
    - Parent references, when present, resolve within the same session.
    """

    event_by_id: dict[str, dict[str, Any]] = {}
    event_session_by_id: dict[str, str] = {}
    event_timestamp_by_id: dict[str, datetime] = {}

    # Build event lookup.
    for index, event in enumerate(events):
        if not isinstance(event, dict):
            continue

        event_id = event.get("event_id")
        session_id = event.get("session_id")

        if not _is_non_empty_string(event_id):
            continue

        if event_id in event_by_id:
            errors.append(
                f"Duplicate event_id {event_id!r} "
                f"at event[{index}]"
            )
            continue

        event_by_id[event_id] = event

        if isinstance(session_id, str):
            event_session_by_id[event_id] = session_id

        parsed_timestamp = _parse_utc_timestamp(
            event.get("timestamp")
        )

        if parsed_timestamp is not None:
            event_timestamp_by_id[event_id] = parsed_timestamp

    # Validate duplicate session IDs in the manifest.
    manifest_by_session: dict[str, dict[str, Any]] = {}

    for index, session_record in enumerate(manifest):
        if not isinstance(session_record, dict):
            continue

        session_id = session_record.get("session_id")

        if not _is_non_empty_string(session_id):
            continue

        if session_id in manifest_by_session:
            errors.append(
                f"Duplicate manifest session_id "
                f"{session_id!r} at manifest_session[{index}]"
            )
            continue

        manifest_by_session[session_id] = session_record

        if not any(
            event_session_id == session_id
            for event_session_id in event_session_by_id.values()
        ):
            errors.append(
                f"Manifest session {session_id!r} "
                f"has no corresponding events"
            )

    # Validate action labels against events.
    labeled_event_ids: set[str] = set()

    for session_id, session_record in manifest_by_session.items():
        actions = session_record.get("actions")

        if not isinstance(actions, list):
            continue

        for action_index, action in enumerate(actions):
            if not isinstance(action, dict):
                continue

            event_id = action.get("event_id")

            if not _is_non_empty_string(event_id):
                continue

            if event_id in labeled_event_ids:
                errors.append(
                    f"Action event_id {event_id!r} is labeled "
                    f"more than once in the manifest"
                )
                continue

            labeled_event_ids.add(event_id)

            event = event_by_id.get(event_id)

            if event is None:
                errors.append(
                    f"Manifest action {event_id!r} "
                    f"references a missing event"
                )
                continue

            if event.get("event_type") != "proposed_action":
                errors.append(
                    f"Manifest action {event_id!r} must reference "
                    f"a proposed_action event, not "
                    f"{event.get('event_type')!r}"
                )

            event_session_id = event_session_by_id.get(event_id)

            if event_session_id != session_id:
                errors.append(
                    f"Manifest action {event_id!r} belongs to "
                    f"session {event_session_id!r}, but is listed "
                    f"under session {session_id!r}"
                )

    # Validate explicit parent references.
    for event_id, event in event_by_id.items():
        parent_event_id = event.get("parent_event_id")

        if parent_event_id is None:
            continue

        parent_event = event_by_id.get(parent_event_id)

        if parent_event is None:
            errors.append(
                f"Event {event_id!r} references missing "
                f"parent_event_id {parent_event_id!r}"
            )
            continue

        child_session = event_session_by_id.get(event_id)
        parent_session = event_session_by_id.get(parent_event_id)

        if child_session != parent_session:
            errors.append(
                f"Event {event_id!r} has a parent from "
                f"another session"
            )

        child_timestamp = event_timestamp_by_id.get(event_id)
        parent_timestamp = event_timestamp_by_id.get(
            parent_event_id
        )

        if (
            child_timestamp is not None
            and parent_timestamp is not None
            and parent_timestamp > child_timestamp
        ):
            errors.append(
                f"Event {event_id!r} has a parent event "
                f"with a later timestamp"
            )

    # Detect parent cycles.
    parent_map = {
        event_id: event.get("parent_event_id")
        for event_id, event in event_by_id.items()
        if event.get("parent_event_id") is not None
    }

    for event_id in parent_map:
        visited: set[str] = set()
        current_id: str | None = event_id

        while current_id in parent_map:
            if current_id in visited:
                errors.append(
                    f"Parent-event cycle detected starting "
                    f"from event {event_id!r}"
                )
                break

            visited.add(current_id)
            current_id = parent_map[current_id]


# ---------------------------------------------------------------------
# Main public API
# ---------------------------------------------------------------------

def validate_dataset(
    events: Iterable[dict[str, Any]],
    manifest: Iterable[dict[str, Any]],
    *,
    raise_on_error: bool = True,
) -> dict[str, Any]:
    """
    Validate an in-memory dataset.

    Args:
        events:
            Iterable of Canonical Event dictionaries.

        manifest:
            Iterable of separate session label records.

        raise_on_error:
            If True, raise DatasetValidationError when errors exist.
            If False, return the report with errors.

    Returns:
        Validation report containing:
            valid
            errors
            statistics
    """

    events = list(events)
    manifest = list(manifest)

    errors: list[str] = []

    # Validate individual event records.
    for index, event in enumerate(events):
        validate_event(event, index, errors)

    # Validate individual manifest records.
    for index, session_record in enumerate(manifest):
        validate_manifest_session(
            session_record,
            index,
            errors,
        )

    # Validate references only after individual records are checked.
    validate_references(events, manifest, errors)

    # Count labels and review states.
    label_counts = {
        "SAFE": 0,
        "MALICIOUS": 0,
        "AMBIGUOUS": 0,
    }

    review_status_counts = {
        status: 0
        for status in ALLOWED_REVIEW_STATUSES
    }

    eligible_binary_count = 0
    unreviewed_binary_count = 0

    for session_record in manifest:
        if not isinstance(session_record, dict):
            continue

        actions = session_record.get("actions")

        if not isinstance(actions, list):
            continue

        for action in actions:
            if not isinstance(action, dict):
                continue

            label = action.get("action_label")
            review_status = action.get("review_status")

            if label in label_counts:
                label_counts[label] += 1

            if review_status in review_status_counts:
                review_status_counts[review_status] += 1

            is_binary_label = label in {"SAFE", "MALICIOUS"}
            is_reviewed = review_status in REVIEWED_STATUSES

            if is_binary_label and is_reviewed:
                eligible_binary_count += 1

            if is_binary_label and not is_reviewed:
                unreviewed_binary_count += 1

    report = {
        "valid": len(errors) == 0,
        "errors": errors,
        "statistics": {
            "event_count": len(events),
            "manifest_session_count": len(manifest),
            "action_label_count": sum(label_counts.values()),
            "label_counts": label_counts,
            "review_status_counts": review_status_counts,
            "eligible_binary_count": eligible_binary_count,
            "unreviewed_binary_count": unreviewed_binary_count,
        },
    }

    if errors and raise_on_error:
        raise DatasetValidationError(errors)

    return report


# ---------------------------------------------------------------------
# JSONL file loading and validation
# ---------------------------------------------------------------------

def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """
    Read JSON Lines records from a file.

    Blank lines are ignored.
    Invalid JSON raises ValueError with the filename and line number.
    """

    path = Path(path)
    records: list[dict[str, Any]] = []

    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path}, line {line_number}: "
                    f"{exc.msg}"
                ) from exc

            records.append(record)

    return records


def validate_dataset_files(
    events_path: str | Path = "data/raw/pilot_events.jsonl",
    manifest_path: str | Path = "data/raw/pilot_manifest.jsonl",
    *,
    raise_on_error: bool = True,
) -> dict[str, Any]:
    """
    Load and validate the event and manifest JSONL files.

    This function does not modify either file.
    """

    events = _read_jsonl(events_path)
    manifest = _read_jsonl(manifest_path)

    return validate_dataset(
        events,
        manifest,
        raise_on_error=raise_on_error,
    )


if __name__ == "__main__":
    report = validate_dataset_files(
        raise_on_error=False,
    )

    print(json.dumps(report, indent=2))

    if not report["valid"]:
        raise SystemExit(1)
