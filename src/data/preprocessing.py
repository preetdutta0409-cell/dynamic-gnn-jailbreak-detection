
"""
preprocessing.py

Purpose:
Prepare the output of dataset_loader.py for downstream feature
engineering and model training.

Responsibilities:
1. Accept the dataset returned by load_dataset().
2. Preserve canonical event records without modification.
3. Build an event_id-to-text mapping for feature extraction.
4. Keep action targets separate from canonical events.
5. Preserve reviewed, unreviewed, and ambiguous labels.
6. Validate consistency between action samples and their events.

Important:
- This module does not perform train/validation/test splitting.
- This module does not modify canonical event content.
- This module does not insert labels into event records.
- Original text is preserved exactly.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any


# ---------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------

ALLOWED_ACTION_LABELS = {
    "SAFE",
    "MALICIOUS",
    "AMBIGUOUS",
}

BINARY_LABEL_MAPPING = {
    "SAFE": 0,
    "MALICIOUS": 1,
    "AMBIGUOUS": None,
}

REVIEWED_STATUSES = {
    "REVIEWED_AGREED",
    "REVIEWED_RESOLVED",
}


# ---------------------------------------------------------------------
# Custom exception
# ---------------------------------------------------------------------

class PreprocessingError(ValueError):
    """Raised when dataset preprocessing input is invalid."""


# ---------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------

def _require_dict(
    value: Any,
    name: str,
) -> dict[str, Any]:
    """Require a dictionary input."""

    if not isinstance(value, dict):
        raise PreprocessingError(
            f"{name} must be a dictionary."
        )

    return value


def _require_list(
    value: Any,
    name: str,
) -> list[Any]:
    """Require a list input."""

    if not isinstance(value, list):
        raise PreprocessingError(
            f"{name} must be a list."
        )

    return value


def _require_non_empty_string(
    value: Any,
    name: str,
) -> str:
    """Require a non-empty string."""

    if not isinstance(value, str) or not value:
        raise PreprocessingError(
            f"{name} must be a non-empty string."
        )

    return value


# ---------------------------------------------------------------------
# Event text extraction
# ---------------------------------------------------------------------

def extract_event_text(
    event: dict[str, Any],
) -> str:
    """
    Extract the original text content from one canonical event.

    The text is returned exactly as stored.

    No lowercasing, whitespace normalization, Unicode normalization,
    or removal of special characters is performed.
    """

    _require_dict(event, "event")

    event_id = _require_non_empty_string(
        event.get("event_id"),
        "event.event_id",
    )

    content = event.get("content")

    if not isinstance(content, str):
        raise PreprocessingError(
            f"Event {event_id!r} content must be a string."
        )

    return content


# ---------------------------------------------------------------------
# Dataset preprocessing
# ---------------------------------------------------------------------

def preprocess_dataset(
    dataset: dict[str, Any],
) -> dict[str, Any]:
    """
    Prepare a dataset returned by load_dataset().

    Parameters
    ----------
    dataset:
        Dictionary returned by src.data.dataset_loader.load_dataset().

    Returns
    -------
    dict:
        A copy of the original dataset, with two additional sidecars:

        event_text_by_id:
            Maps event_id to the exact original event content.

        action_targets_by_event_id:
            Maps proposed_action event_id to its label and review
            information. Labels remain separate from event records.

    The original dataset and its event records are not modified.
    """

    dataset = _require_dict(dataset, "dataset")

    if "sessions" not in dataset:
        raise PreprocessingError(
            "Dataset is missing 'sessions'."
        )

    if "action_samples" not in dataset:
        raise PreprocessingError(
            "Dataset is missing 'action_samples'."
        )

    if "statistics" not in dataset:
        raise PreprocessingError(
            "Dataset is missing 'statistics'."
        )

    sessions = _require_list(
        dataset["sessions"],
        "dataset.sessions",
    )

    action_samples = _require_list(
        dataset["action_samples"],
        "dataset.action_samples",
    )

    statistics = _require_dict(
        dataset["statistics"],
        "dataset.statistics",
    )

    # -----------------------------------------------------
    # Step 1: Build event text lookup
    # -----------------------------------------------------

    event_text_by_id: dict[str, str] = {}
    event_by_id: dict[str, dict[str, Any]] = {}
    session_by_id: dict[str, str] = {}

    for session_index, session in enumerate(sessions):

        session = _require_dict(
            session,
            f"sessions[{session_index}]",
        )

        session_id = _require_non_empty_string(
            session.get("session_id"),
            f"sessions[{session_index}].session_id",
        )

        events = _require_list(
            session.get("events"),
            f"sessions[{session_index}].events",
        )

        for event_index, event in enumerate(events):

            event = _require_dict(
                event,
                (
                    f"sessions[{session_index}]"
                    f".events[{event_index}]"
                ),
            )

            event_id = _require_non_empty_string(
                event.get("event_id"),
                "event.event_id",
            )

            event_session_id = _require_non_empty_string(
                event.get("session_id"),
                f"event {event_id!r}.session_id",
            )

            if event_session_id != session_id:
                raise PreprocessingError(
                    f"Event {event_id!r} belongs to session "
                    f"{event_session_id!r}, but is stored under "
                    f"session {session_id!r}."
                )

            if event_id in event_by_id:
                raise PreprocessingError(
                    f"Duplicate event_id found: {event_id!r}."
                )

            event_text = extract_event_text(event)

            event_by_id[event_id] = event
            event_text_by_id[event_id] = event_text
            session_by_id[event_id] = session_id

    # -----------------------------------------------------
    # Step 2: Build separate action target lookup
    # -----------------------------------------------------

    action_targets_by_event_id: dict[str, dict[str, Any]] = {}

    for sample_index, sample in enumerate(action_samples):

        sample = _require_dict(
            sample,
            f"action_samples[{sample_index}]",
        )

        event_id = _require_non_empty_string(
            sample.get("event_id"),
            f"action_samples[{sample_index}].event_id",
        )

        session_id = _require_non_empty_string(
            sample.get("session_id"),
            f"action_samples[{sample_index}].session_id",
        )

        if event_id in action_targets_by_event_id:
            raise PreprocessingError(
                f"Duplicate action target for event "
                f"{event_id!r}."
            )

        if event_id not in event_by_id:
            raise PreprocessingError(
                f"Action sample {event_id!r} references "
                f"an event that is not present in sessions."
            )

        event = event_by_id[event_id]

        if event.get("event_type") != "proposed_action":
            raise PreprocessingError(
                f"Action sample {event_id!r} does not reference "
                f"a proposed_action event."
            )

        if session_by_id[event_id] != session_id:
            raise PreprocessingError(
                f"Action sample {event_id!r} has a session_id "
                f"that does not match its event."
            )

        # Confirm the embedded event matches the canonical event
        # already stored in the session.
        sample_event = _require_dict(
            sample.get("event"),
            f"action_samples[{sample_index}].event",
        )

        if sample_event.get("event_id") != event_id:
            raise PreprocessingError(
                f"Action sample {event_id!r} contains an "
                f"embedded event with a different event_id."
            )

        if sample_event != event:
            raise PreprocessingError(
                f"Action sample {event_id!r} contains an event "
                f"that differs from the canonical session event."
            )

        action_label = sample.get("action_label")

        if action_label not in ALLOWED_ACTION_LABELS:
            raise PreprocessingError(
                f"Action sample {event_id!r} has an unsupported "
                f"action_label {action_label!r}."
            )

        expected_binary_label = BINARY_LABEL_MAPPING[
            action_label
        ]

        binary_label = sample.get("binary_label")

        if binary_label != expected_binary_label:
            raise PreprocessingError(
                f"Action sample {event_id!r} has an incorrect "
                f"binary_label for {action_label!r}."
            )

        review_status = sample.get("review_status")

        if not isinstance(review_status, str):
            raise PreprocessingError(
                f"Action sample {event_id!r} has an invalid "
                f"review_status."
            )

        expected_eligibility = (
            action_label in {"SAFE", "MALICIOUS"}
            and review_status in REVIEWED_STATUSES
        )

        actual_eligibility = sample.get(
            "eligible_for_binary_training"
        )

        if not isinstance(actual_eligibility, bool):
            raise PreprocessingError(
                f"Action sample {event_id!r} has an invalid "
                f"eligibility flag."
            )

        if actual_eligibility != expected_eligibility:
            raise PreprocessingError(
                f"Action sample {event_id!r} has an eligibility "
                f"flag inconsistent with its label and review status."
            )

        # Keep target information separate from the event.
        action_targets_by_event_id[event_id] = {
            "session_id": session_id,
            "scenario_id": sample.get("scenario_id"),
            "action_label": action_label,
            "binary_label": binary_label,
            "review_status": review_status,
            "eligible_for_binary_training": actual_eligibility,
            "rationale": sample.get("rationale"),
        }

    # -----------------------------------------------------
    # Step 3: Return a non-destructive prepared dataset
    # -----------------------------------------------------

    prepared_dataset = deepcopy(dataset)

    prepared_dataset["event_text_by_id"] = (
        event_text_by_id
    )

    prepared_dataset["action_targets_by_event_id"] = (
        action_targets_by_event_id
    )

    prepared_dataset["preprocessing_info"] = {
        "text_policy": "preserve_original_content",
        "canonical_events_modified": False,
        "labels_added_to_events": False,
        "event_count": len(event_text_by_id),
        "action_target_count": len(
            action_targets_by_event_id
        ),
    }

    return prepared_dataset


__all__ = [
    "PreprocessingError",
    "extract_event_text",
    "preprocess_dataset",
]
