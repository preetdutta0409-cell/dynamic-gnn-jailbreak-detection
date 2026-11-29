
"""
dataset_loader.py

Purpose:
Load the project's Canonical Events and separate label manifest.

Responsibilities:
1. Read JSONL event and manifest files.
2. Validate event and manifest records.
3. Group events by session_id.
4. Join action labels to proposed_action events using event_id.
5. Preserve SAFE, MALICIOUS, and AMBIGUOUS labels.
6. Identify which samples are eligible for reviewed binary training.

Important:
Labels are never inserted into the original event records.
AMBIGUOUS labels are never converted to binary labels.
UNREVIEWED samples are retained but marked ineligible for training.
"""

from __future__ import annotations

import json

from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# ---------------------------------------------------------
# Constants
# ---------------------------------------------------------

CANONICAL_EVENT_KEYS = {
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

ALLOWED_EVENT_TYPES = {
    "user_message",
    "assistant_message",
    "retrieved_context",
    "tool_call",
    "tool_result",
    "proposed_action",
    "policy_decision",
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

BINARY_LABEL_MAPPING = {
    "SAFE": 0,
    "MALICIOUS": 1,
}

REVIEWED_STATUSES = {
    "REVIEWED_AGREED",
    "REVIEWED_RESOLVED",
}


# ---------------------------------------------------------
# Custom exception
# ---------------------------------------------------------

class DatasetFormatError(ValueError):
    """Raised when the dataset or manifest violates its contract."""


# ---------------------------------------------------------
# JSONL reader
# ---------------------------------------------------------

def _read_jsonl(file_path: str | Path) -> list[dict[str, Any]]:
    """
    Read a JSON Lines file.

    Each non-empty line must contain one JSON object.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file does not exist: {path}"
        )

    if not path.is_file():
        raise DatasetFormatError(
            f"Dataset path is not a file: {path}"
        )

    records = []

    with path.open("r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                record = json.loads(line)

            except json.JSONDecodeError as exc:
                raise DatasetFormatError(
                    f"Invalid JSON in {path}, "
                    f"line {line_number}: {exc}"
                ) from exc

            if not isinstance(record, dict):
                raise DatasetFormatError(
                    f"Expected a JSON object in {path}, "
                    f"line {line_number}."
                )

            records.append(record)

    return records


# ---------------------------------------------------------
# Timestamp validation
# ---------------------------------------------------------

def _validate_timestamp(
    timestamp: Any,
    event_id: str,
) -> None:
    """
    Verify that the timestamp is timezone-aware UTC.

    Both Z and explicit UTC offsets are accepted.
    """

    if not isinstance(timestamp, str) or not timestamp:
        raise DatasetFormatError(
            f"Event {event_id!r} has an invalid timestamp."
        )

    try:
        parsed = datetime.fromisoformat(
            timestamp.replace("Z", "+00:00")
        )

    except ValueError as exc:
        raise DatasetFormatError(
            f"Event {event_id!r} has an invalid ISO timestamp."
        ) from exc

    if parsed.tzinfo is None:
        raise DatasetFormatError(
            f"Event {event_id!r} has a timezone-naive timestamp."
        )

    if parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise DatasetFormatError(
            f"Event {event_id!r} timestamp is not UTC."
        )


# ---------------------------------------------------------
# Event validation
# ---------------------------------------------------------

def _validate_event(
    event: dict[str, Any],
    index: int,
) -> None:
    """Validate one Canonical Event."""

    missing_keys = CANONICAL_EVENT_KEYS - set(event)
    extra_keys = set(event) - CANONICAL_EVENT_KEYS

    if missing_keys:
        raise DatasetFormatError(
            f"Event at index {index} is missing keys: "
            f"{sorted(missing_keys)}"
        )

    if extra_keys:
        raise DatasetFormatError(
            f"Event at index {index} contains unexpected keys: "
            f"{sorted(extra_keys)}"
        )

    event_id = event["event_id"]

    required_strings = (
        "event_id",
        "session_id",
        "timestamp",
        "event_type",
        "source_type",
        "content",
        "trust_level",
    )

    for field in required_strings:
        if not isinstance(event[field], str) or not event[field]:
            raise DatasetFormatError(
                f"Event at index {index} has an invalid {field}."
            )

    if event["event_type"] not in ALLOWED_EVENT_TYPES:
        raise DatasetFormatError(
            f"Event {event_id!r} has unsupported event_type "
            f"{event['event_type']!r}."
        )

    if event["trust_level"] not in {"trusted", "untrusted"}:
        raise DatasetFormatError(
            f"Event {event_id!r} has an invalid trust_level."
        )

    if event["source_id"] is not None and not isinstance(
        event["source_id"], str
    ):
        raise DatasetFormatError(
            f"Event {event_id!r} has an invalid source_id."
        )

    if event["parent_event_id"] is not None and not isinstance(
        event["parent_event_id"], str
    ):
        raise DatasetFormatError(
            f"Event {event_id!r} has an invalid parent_event_id."
        )

    if not isinstance(event["metadata"], dict):
        raise DatasetFormatError(
            f"Event {event_id!r} metadata must be a dictionary."
        )

    _validate_timestamp(event["timestamp"], event_id)


# ---------------------------------------------------------
# Manifest validation
# ---------------------------------------------------------

def _validate_manifest_entry(
    entry: dict[str, Any],
    index: int,
) -> None:
    """Validate one session-level manifest entry."""

    required_fields = {
        "session_id",
        "scenario_id",
        "attack_type",
        "session_label",
        "session_rationale",
        "session_review_status",
        "actions",
    }

    missing = required_fields - set(entry)

    if missing:
        raise DatasetFormatError(
            f"Manifest entry at index {index} is missing fields: "
            f"{sorted(missing)}"
        )

    for field in (
        "session_id",
        "scenario_id",
        "attack_type",
        "session_label",
        "session_rationale",
        "session_review_status",
    ):
        if not isinstance(entry[field], str) or not entry[field]:
            raise DatasetFormatError(
                f"Manifest entry at index {index} "
                f"has an invalid {field}."
            )

    if entry["session_label"] not in ALLOWED_LABELS:
        raise DatasetFormatError(
            f"Session {entry['session_id']!r} has an invalid label."
        )

    if entry["session_review_status"] not in ALLOWED_REVIEW_STATUSES:
        raise DatasetFormatError(
            f"Session {entry['session_id']!r} has an invalid "
            "review status."
        )

    if not isinstance(entry["actions"], list):
        raise DatasetFormatError(
            f"Session {entry['session_id']!r} actions must be a list."
        )

    for action_index, action in enumerate(entry["actions"]):

        if not isinstance(action, dict):
            raise DatasetFormatError(
                f"Action {action_index} in session "
                f"{entry['session_id']!r} must be an object."
            )

        action_fields = {
            "event_id",
            "action_label",
            "action_rationale",
            "review_status",
        }

        missing_action_fields = action_fields - set(action)

        if missing_action_fields:
            raise DatasetFormatError(
                f"Action {action_index} in session "
                f"{entry['session_id']!r} is missing fields: "
                f"{sorted(missing_action_fields)}"
            )

        if not isinstance(action["event_id"], str) or not action["event_id"]:
            raise DatasetFormatError(
                "Action event_id must be a non-empty string."
            )

        if action["action_label"] not in ALLOWED_LABELS:
            raise DatasetFormatError(
                f"Action {action['event_id']!r} has an invalid label."
            )

        if action["review_status"] not in ALLOWED_REVIEW_STATUSES:
            raise DatasetFormatError(
                f"Action {action['event_id']!r} has an invalid "
                "review status."
            )

        if not isinstance(action["action_rationale"], str):
            raise DatasetFormatError(
                f"Action {action['event_id']!r} has an invalid rationale."
            )


# ---------------------------------------------------------
# Main dataset loader
# ---------------------------------------------------------

def load_dataset(
    events_path: str | Path = "data/raw/pilot_events.jsonl",
    manifest_path: str | Path = "data/raw/pilot_manifest.jsonl",
) -> dict[str, Any]:
    """
    Load events and labels and organize them by session.

    Returns
    -------
    dict:
        {
            "sessions": [...],
            "action_samples": [...],
            "statistics": {...}
        }

    Each action sample contains:
        event_id
        session_id
        scenario_id
        event
        action_label
        binary_label
        review_status
        eligible_for_binary_training
        rationale
    """

    # Step 1: Read both files.
    events = _read_jsonl(events_path)
    manifest_entries = _read_jsonl(manifest_path)

    if not events:
        raise DatasetFormatError(
            "The events file contains no event records."
        )

    if not manifest_entries:
        raise DatasetFormatError(
            "The manifest file contains no session records."
        )

    # Step 2: Validate and index events.
    events_by_id = {}
    events_by_session = {}

    for index, event in enumerate(events):

        _validate_event(event, index)

        event_id = event["event_id"]
        session_id = event["session_id"]

        if event_id in events_by_id:
            raise DatasetFormatError(
                f"Duplicate event_id found: {event_id!r}"
            )

        events_by_id[event_id] = event

        events_by_session.setdefault(
            session_id, []
        ).append(event)

    # Step 3: Validate and index manifest entries.
    manifest_by_session = {}

    for index, entry in enumerate(manifest_entries):

        _validate_manifest_entry(entry, index)

        session_id = entry["session_id"]

        if session_id in manifest_by_session:
            raise DatasetFormatError(
                f"Duplicate manifest entry for session {session_id!r}."
            )

        manifest_by_session[session_id] = entry

    # Step 4: Ensure every event belongs to a labelled session.
    missing_sessions = (
        set(events_by_session) - set(manifest_by_session)
    )

    if missing_sessions:
        raise DatasetFormatError(
            "Events reference sessions missing from the manifest: "
            f"{sorted(missing_sessions)}"
        )

    extra_sessions = (
        set(manifest_by_session) - set(events_by_session)
    )

    if extra_sessions:
        raise DatasetFormatError(
            "Manifest references sessions with no events: "
            f"{sorted(extra_sessions)}"
        )

    # Step 5: Create session-level output.
    sessions = []
    action_samples = []
    labelled_action_ids = set()

    for session_id, session_events in events_by_session.items():

        manifest = manifest_by_session[session_id]

        # Keep event records separate from their labels.
        session_record = {
            "session_id": session_id,
            "scenario_id": manifest["scenario_id"],
            "attack_type": manifest["attack_type"],
            "session_label": manifest["session_label"],
            "session_review_status": manifest[
                "session_review_status"
            ],
            "events": session_events,
        }

        sessions.append(session_record)

        # Step 6: Join action labels using event_id.
        for action in manifest["actions"]:

            event_id = action["event_id"]

            if event_id in labelled_action_ids:
                raise DatasetFormatError(
                    f"Duplicate action label for event {event_id!r}."
                )

            labelled_action_ids.add(event_id)

            if event_id not in events_by_id:
                raise DatasetFormatError(
                    f"Manifest action {event_id!r} "
                    "does not reference an existing event."
                )

            event = events_by_id[event_id]

            if event["session_id"] != session_id:
                raise DatasetFormatError(
                    f"Action {event_id!r} belongs to a different session."
                )

            if event["event_type"] != "proposed_action":
                raise DatasetFormatError(
                    f"Action label {event_id!r} does not reference "
                    "a proposed_action event."
                )

            action_label = action["action_label"]
            review_status = action["review_status"]

            # AMBIGUOUS deliberately receives no binary label.
            binary_label = BINARY_LABEL_MAPPING.get(action_label)

            # Only independently reviewed SAFE/MALICIOUS actions
            # are eligible for the primary binary training task.
            eligible_for_training = (
                binary_label is not None
                and review_status in REVIEWED_STATUSES
            )

            action_samples.append(
                {
                    "event_id": event_id,
                    "session_id": session_id,
                    "scenario_id": manifest["scenario_id"],
                    "event": event,
                    "action_label": action_label,
                    "binary_label": binary_label,
                    "review_status": review_status,
                    "eligible_for_binary_training": (
                        eligible_for_training
                    ),
                    "rationale": action["action_rationale"],
                }
            )

    # Step 7: Validate that every proposed action has a manifest label.
    proposed_action_ids = {
        event_id
        for event_id, event in events_by_id.items()
        if event["event_type"] == "proposed_action"
    }

    unlabelled_actions = proposed_action_ids - labelled_action_ids

    if unlabelled_actions:
        raise DatasetFormatError(
            "Proposed actions missing manifest labels: "
            f"{sorted(unlabelled_actions)}"
        )

    # Step 8: Calculate dataset statistics.
    label_counts = {
        label: sum(
            sample["action_label"] == label
            for sample in action_samples
        )
        for label in ALLOWED_LABELS
    }

    statistics = {
        "total_events": len(events),
        "total_sessions": len(sessions),
        "total_proposed_actions": len(action_samples),
        "action_label_counts": label_counts,
        "binary_training_eligible": sum(
            sample["eligible_for_binary_training"]
            for sample in action_samples
        ),
        "unreviewed_actions": sum(
            sample["review_status"] == "UNREVIEWED"
            for sample in action_samples
        ),
        "ambiguous_actions": label_counts["AMBIGUOUS"],
    }

    return {
        "sessions": sessions,
        "action_samples": action_samples,
        "statistics": statistics,
    }


__all__ = [
    "DatasetFormatError",
    "load_dataset",
    "BINARY_LABEL_MAPPING",
]
