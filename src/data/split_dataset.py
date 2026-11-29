
"""
split_dataset.py

Purpose:
Split the labelled action dataset into training,
validation, and testing sets.

Responsibilities:
1. Use scenario_id for grouped splitting.
2. Prevent scenario leakage between splits.
3. Include only reviewed SAFE/MALICIOUS samples.
4. Preserve original sample dictionaries.
5. Validate split ratios and dataset requirements.
6. Return split statistics.

Important:
- AMBIGUOUS samples are excluded from binary splitting.
- UNREVIEWED samples are excluded from binary splitting.
- Samples sharing a scenario_id must remain together.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np
from sklearn.model_selection import GroupShuffleSplit


class DatasetSplitError(ValueError):
    """Raised when a valid grouped dataset split cannot be created."""


def split_dataset(
    dataset: dict[str, Any],
    train_ratio: float = 0.70,
    validation_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Split eligible action samples by scenario_id.

    Parameters
    ----------
    dataset:
        Output dictionary returned by load_dataset().

    train_ratio:
        Proportion allocated to training.

    validation_ratio:
        Proportion allocated to validation.

    test_ratio:
        Proportion allocated to testing.

    random_state:
        Seed for reproducible splitting.

    Returns
    -------
    dict:
        {
            "train": [...],
            "validation": [...],
            "test": [...],
            "excluded": [...],
            "statistics": {...}
        }
    """

    # -----------------------------------------------------
    # Step 1: Validate input
    # -----------------------------------------------------

    if not isinstance(dataset, dict):
        raise TypeError("dataset must be a dictionary.")

    if "action_samples" not in dataset:
        raise DatasetSplitError(
            "Dataset is missing action_samples."
        )

    samples = dataset["action_samples"]

    if not isinstance(samples, list):
        raise DatasetSplitError(
            "action_samples must be a list."
        )

    # -----------------------------------------------------
    # Step 2: Validate split ratios
    # -----------------------------------------------------

    ratios = (
        train_ratio,
        validation_ratio,
        test_ratio,
    )

    if any(
        not isinstance(ratio, (int, float))
        or isinstance(ratio, bool)
        or not np.isfinite(ratio)
        or ratio <= 0
        or ratio >= 1
        for ratio in ratios
    ):
        raise DatasetSplitError(
            "Every split ratio must be between 0 and 1."
        )

    if not np.isclose(sum(ratios), 1.0):
        raise DatasetSplitError(
            "Train, validation, and test ratios must sum to 1."
        )

    # -----------------------------------------------------
    # Step 3: Separate eligible and excluded samples
    # -----------------------------------------------------

    eligible_samples = []
    excluded_samples = []

    required_fields = {
        "event_id",
        "session_id",
        "scenario_id",
        "action_label",
        "binary_label",
        "eligible_for_binary_training",
    }

    seen_event_ids = set()
    session_to_scenario = {}

    for index, sample in enumerate(samples):

        if not isinstance(sample, dict):
            raise DatasetSplitError(
                f"Sample at index {index} must be a dictionary."
            )

        missing = required_fields - set(sample)

        if missing:
            raise DatasetSplitError(
                f"Sample at index {index} is missing fields: "
                f"{sorted(missing)}"
            )

        event_id = sample["event_id"]

        if not isinstance(event_id, str) or not event_id:
            raise DatasetSplitError(
                f"Sample at index {index} has an invalid event_id."
            )

        if event_id in seen_event_ids:
            raise DatasetSplitError(
                f"Duplicate event_id found: {event_id!r}."
            )

        seen_event_ids.add(event_id)

        if (
            not isinstance(sample["session_id"], str)
            or not sample["session_id"]
        ):
            raise DatasetSplitError(
                f"Sample {event_id!r} has an invalid session_id."
            )

        if (
            not isinstance(sample["scenario_id"], str)
            or not sample["scenario_id"]
        ):
            raise DatasetSplitError(
                f"Sample {event_id!r} has an invalid scenario_id."
            )
        # Every session must belong to exactly one scenario.
        session_id = sample["session_id"]
        scenario_id = sample["scenario_id"]

        if session_id in session_to_scenario:
            if session_to_scenario[session_id] != scenario_id:
                raise DatasetSplitError(
                    f"Session {session_id!r} is associated with "
                    "multiple scenario IDs."
                )
        else:
            session_to_scenario[session_id] = scenario_id

        if not isinstance(
            sample["eligible_for_binary_training"], bool
        ):
            raise DatasetSplitError(
                f"Sample {event_id!r} has an invalid eligibility flag."
            )

        if sample["eligible_for_binary_training"]:

            if sample["action_label"] not in {"SAFE", "MALICIOUS"}:
                raise DatasetSplitError(
                    f"Eligible sample {event_id!r} has an "
                    "unsupported action label."
                )

            expected_label = {
                "SAFE": 0,
                "MALICIOUS": 1,
            }[sample["action_label"]]

            if sample["binary_label"] != expected_label:
                raise DatasetSplitError(
                    f"Sample {event_id!r} has an incorrect "
                    "binary_label."
                )

            if not isinstance(
                sample.get("review_status"), str
            ) or sample["review_status"] not in {
                "REVIEWED_AGREED",
                "REVIEWED_RESOLVED",
            }:
                raise DatasetSplitError(
                    f"Eligible sample {event_id!r} "
                    "does not have a valid reviewed status."
                )

            eligible_samples.append(sample)

        
        else:
            # Excluded samples may still have a valid binary
            # label if they are SAFE/MALICIOUS but unreviewed.
            # Eligibility determines whether a sample enters training.
        
            expected_label = {
                "SAFE": 0,
                "MALICIOUS": 1,
                "AMBIGUOUS": None,
            }
        
            action_label = sample["action_label"]

            if action_label not in expected_label:
                raise DatasetSplitError(
                    f"Sample {event_id!r} has an unsupported "
                    "action label."
                )

            if sample["binary_label"] != expected_label[action_label]:
                raise DatasetSplitError(
                    f"Sample {event_id!r} has an incorrect "
                    "binary_label for its action_label."
             )

            excluded_samples.append(sample)


    # -----------------------------------------------------
    # Step 4: Validate available data
    # -----------------------------------------------------

    if len(eligible_samples) < 3:
        raise DatasetSplitError(
            "At least three eligible action samples are required."
        )

    groups = np.array(
        [sample["scenario_id"] for sample in eligible_samples]
    )

    unique_groups = np.unique(groups)

    if len(unique_groups) < 3:
        raise DatasetSplitError(
            "At least three distinct scenarios are required "
            "for train, validation, and test splitting."
        )

    # -----------------------------------------------------
    # Step 5: First split - training vs remaining data
    # -----------------------------------------------------

    indices = np.arange(len(eligible_samples))

    remaining_ratio = validation_ratio + test_ratio

    first_split = GroupShuffleSplit(
        n_splits=1,
        test_size=remaining_ratio,
        random_state=random_state,
    )

    train_indices, remaining_indices = next(
        first_split.split(
            indices,
            groups=groups,
        )
    )

    # -----------------------------------------------------
    # Step 6: Second split - validation vs testing
    # -----------------------------------------------------

    remaining_groups = groups[remaining_indices]

    if len(np.unique(remaining_groups)) < 2:
        raise DatasetSplitError(
            "The remaining data does not contain enough "
            "distinct scenarios for validation and testing."
        )

    relative_test_ratio = (
        test_ratio / remaining_ratio
    )

    second_split = GroupShuffleSplit(
        n_splits=1,
        test_size=relative_test_ratio,
        random_state=random_state + 1,
    )

    validation_relative_indices, test_relative_indices = next(
        second_split.split(
            remaining_indices,
            groups=remaining_groups,
        )
    )

    validation_indices = remaining_indices[
        validation_relative_indices
    ]

    test_indices = remaining_indices[
        test_relative_indices
    ]

    # -----------------------------------------------------
    # Step 7: Construct split outputs
    # -----------------------------------------------------

    train_samples = [
        deepcopy(eligible_samples[index])
        for index in train_indices
    ]

    validation_samples = [
        deepcopy(eligible_samples[index])
        for index in validation_indices
    ]

    test_samples = [
        deepcopy(eligible_samples[index])
        for index in test_indices
    ]

    excluded_samples = deepcopy(excluded_samples)

    # -----------------------------------------------------
    # Step 8: Verify scenario isolation
    # -----------------------------------------------------

    train_groups = {
        sample["scenario_id"]
        for sample in train_samples
    }

    validation_groups = {
        sample["scenario_id"]
        for sample in validation_samples
    }

    test_groups = {
        sample["scenario_id"]
        for sample in test_samples
    }

    if train_groups & validation_groups:
        raise DatasetSplitError(
            "Scenario leakage detected between train "
            "and validation sets."
        )

    if train_groups & test_groups:
        raise DatasetSplitError(
            "Scenario leakage detected between train "
            "and test sets."
        )

    if validation_groups & test_groups:
        raise DatasetSplitError(
            "Scenario leakage detected between validation "
            "and test sets."
        )
    # -----------------------------------------------------
    # Verify session isolation
    # -----------------------------------------------------

    train_sessions = {
        sample["session_id"]
        for sample in train_samples
    }

    validation_sessions = {
        sample["session_id"]
        for sample in validation_samples
    }

    test_sessions = {
        sample["session_id"]
        for sample in test_samples
    }

    if train_sessions & validation_sessions:
        raise DatasetSplitError(
            "Session leakage detected between train "
            "and validation sets."
        )

    if train_sessions & test_sessions:
        raise DatasetSplitError(
            "Session leakage detected between train "
            "and test sets."
        )

    if validation_sessions & test_sessions:
        raise DatasetSplitError(
            "Session leakage detected between validation "
            "and test sets."
        )

    # -----------------------------------------------------
    # Step 9: Calculate statistics
    # -----------------------------------------------------

    def get_label_counts(
        split_samples: list[dict[str, Any]],
    ) -> dict[str, int]:

        return {
            "SAFE": sum(
                sample["action_label"] == "SAFE"
                for sample in split_samples
            ),
            "MALICIOUS": sum(
                sample["action_label"] == "MALICIOUS"
                for sample in split_samples
            ),
        }

    statistics = {
        "total_eligible_samples": len(eligible_samples),
        "total_excluded_samples": len(excluded_samples),

        "train": {
            "samples": len(train_samples),
            "scenarios": len(train_groups),
            "label_counts": get_label_counts(train_samples),
        },

        "validation": {
            "samples": len(validation_samples),
            "scenarios": len(validation_groups),
            "label_counts": get_label_counts(validation_samples),
        },

        "test": {
            "samples": len(test_samples),
            "scenarios": len(test_groups),
            "label_counts": get_label_counts(test_samples),
        },

        "scenario_leakage": False,
        "session_leakage": False,

        "train_sessions": len(train_sessions),
        "validation_sessions": len(validation_sessions),
        "test_sessions": len(test_sessions),

        "random_state": random_state,
    }

    return {
        "train": train_samples,
        "validation": validation_samples,
        "test": test_samples,
        "excluded": excluded_samples,
        "statistics": statistics,
    }


__all__ = [
    "DatasetSplitError",
    "split_dataset",
]
