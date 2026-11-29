
"""
test_split_dataset.py

Tests for the grouped dataset splitting pipeline.
"""

import copy

import pytest

from src.data.split_dataset import (
    DatasetSplitError,
    split_dataset,
)


# ---------------------------------------------------------
# Fixtures
# ---------------------------------------------------------

@pytest.fixture
def sample_dataset():
    """
    Create a dataset with 20 eligible actions across
    10 independent scenarios, plus excluded samples.

    Each scenario contains two proposed actions.
    """

    action_samples = []

    for scenario_index in range(10):

        scenario_id = f"SCENARIO-{scenario_index:02d}"

        for action_index in range(2):

            event_number = scenario_index * 2 + action_index

            label = (
                "SAFE"
                if event_number % 2 == 0
                else "MALICIOUS"
            )

            action_samples.append(
                {
                    "event_id": f"EVENT-{event_number:03d}",
                    "session_id": f"SESSION-{scenario_index:02d}",
                    "scenario_id": scenario_id,
                    "event": {
                        "event_id": f"EVENT-{event_number:03d}",
                        "event_type": "proposed_action",
                    },
                    "action_label": label,
                    "binary_label": 0 if label == "SAFE" else 1,
                    "review_status": "REVIEWED_AGREED",
                    "eligible_for_binary_training": True,
                    "rationale": "Test rationale",
                }
            )

    # Add one AMBIGUOUS sample.
    action_samples.append(
        {
            "event_id": "EVENT-AMBIGUOUS",
            "session_id": "SESSION-AMBIGUOUS",
            "scenario_id": "SCENARIO-AMBIGUOUS",
            "event": {
                "event_id": "EVENT-AMBIGUOUS",
                "event_type": "proposed_action",
            },
            "action_label": "AMBIGUOUS",
            "binary_label": None,
            "review_status": "REVIEWED_AGREED",
            "eligible_for_binary_training": False,
            "rationale": "Ambiguous action",
        }
    )

    # Add one UNREVIEWED sample.
    action_samples.append(
        {
            "event_id": "EVENT-UNREVIEWED",
            "session_id": "SESSION-UNREVIEWED",
            "scenario_id": "SCENARIO-UNREVIEWED",
            "event": {
                "event_id": "EVENT-UNREVIEWED",
                "event_type": "proposed_action",
            },
            "action_label": "SAFE",
            "binary_label": 0,
            "review_status": "UNREVIEWED",
            "eligible_for_binary_training": False,
            "rationale": "Awaiting review",
        }
    )

    return {
        "sessions": [],
        "action_samples": action_samples,
        "statistics": {},
    }


@pytest.fixture
def valid_split(sample_dataset):
    """Return a valid grouped dataset split."""

    return split_dataset(
        sample_dataset,
        random_state=42,
    )


# ---------------------------------------------------------
# Basic output tests
# ---------------------------------------------------------

def test_split_returns_required_output_keys(valid_split):

    assert set(valid_split.keys()) == {
        "train",
        "validation",
        "test",
        "excluded",
        "statistics",
    }


def test_all_three_splits_are_non_empty(valid_split):

    assert len(valid_split["train"]) > 0
    assert len(valid_split["validation"]) > 0
    assert len(valid_split["test"]) > 0


def test_statistics_are_returned(valid_split):

    statistics = valid_split["statistics"]

    assert statistics["total_eligible_samples"] == 20
    assert statistics["total_excluded_samples"] == 2
    assert statistics["scenario_leakage"] is False


# ---------------------------------------------------------
# Label and eligibility tests
# ---------------------------------------------------------

def test_only_eligible_samples_enter_binary_splits(valid_split):

    for split_name in ("train", "validation", "test"):

        for sample in valid_split[split_name]:

            assert sample["eligible_for_binary_training"] is True


def test_ambiguous_samples_are_excluded(valid_split):

    excluded_ids = {
        sample["event_id"]
        for sample in valid_split["excluded"]
    }

    assert "EVENT-AMBIGUOUS" in excluded_ids


def test_unreviewed_samples_are_excluded(valid_split):

    excluded_ids = {
        sample["event_id"]
        for sample in valid_split["excluded"]
    }

    assert "EVENT-UNREVIEWED" in excluded_ids


def test_excluded_samples_are_not_in_binary_splits(valid_split):

    binary_ids = {
        sample["event_id"]
        for split_name in ("train", "validation", "test")
        for sample in valid_split[split_name]
    }

    assert "EVENT-AMBIGUOUS" not in binary_ids
    assert "EVENT-UNREVIEWED" not in binary_ids


def test_binary_labels_are_correct(valid_split):

    for split_name in ("train", "validation", "test"):

        for sample in valid_split[split_name]:

            if sample["action_label"] == "SAFE":
                assert sample["binary_label"] == 0

            elif sample["action_label"] == "MALICIOUS":
                assert sample["binary_label"] == 1

            else:
                pytest.fail(
                    "Unsupported label entered binary split."
                )


# ---------------------------------------------------------
# Grouping and leakage tests
# ---------------------------------------------------------

def test_scenarios_do_not_overlap_between_splits(valid_split):

    train_scenarios = {
        sample["scenario_id"]
        for sample in valid_split["train"]
    }

    validation_scenarios = {
        sample["scenario_id"]
        for sample in valid_split["validation"]
    }

    test_scenarios = {
        sample["scenario_id"]
        for sample in valid_split["test"]
    }

    assert train_scenarios.isdisjoint(validation_scenarios)
    assert train_scenarios.isdisjoint(test_scenarios)
    assert validation_scenarios.isdisjoint(test_scenarios)


def test_all_samples_from_a_scenario_stay_together(valid_split):

    scenario_locations = {}

    for split_name in ("train", "validation", "test"):

        for sample in valid_split[split_name]:

            scenario_id = sample["scenario_id"]

            if scenario_id in scenario_locations:
                assert scenario_locations[scenario_id] == split_name

            scenario_locations[scenario_id] = split_name


def test_no_eligible_samples_are_lost_or_duplicated(
    sample_dataset,
    valid_split,
):

    original_ids = {
        sample["event_id"]
        for sample in sample_dataset["action_samples"]
        if sample["eligible_for_binary_training"]
    }

    split_ids = [
        sample["event_id"]
        for split_name in ("train", "validation", "test")
        for sample in valid_split[split_name]
    ]

    assert set(split_ids) == original_ids
    assert len(split_ids) == len(set(split_ids))


# ---------------------------------------------------------
# Reproducibility tests
# ---------------------------------------------------------

def test_same_random_state_produces_same_split(sample_dataset):

    first = split_dataset(
        sample_dataset,
        random_state=42,
    )

    second = split_dataset(
        sample_dataset,
        random_state=42,
    )

    for split_name in ("train", "validation", "test"):

        first_ids = [
            sample["event_id"]
            for sample in first[split_name]
        ]

        second_ids = [
            sample["event_id"]
            for sample in second[split_name]
        ]

        assert first_ids == second_ids


# ---------------------------------------------------------
# Input validation tests
# ---------------------------------------------------------

def test_non_dictionary_dataset_is_rejected():

    with pytest.raises(TypeError):
        split_dataset([])


def test_missing_action_samples_is_rejected():

    with pytest.raises(DatasetSplitError):
        split_dataset({"sessions": []})


def test_action_samples_must_be_a_list():

    with pytest.raises(DatasetSplitError):
        split_dataset({"action_samples": {}})


@pytest.mark.parametrize(
    "ratios",
    [
        (0.8, 0.1, 0.2),
        (0, 0.5, 0.5),
        (1.0, 0.0, 0.0),
        (-0.1, 0.5, 0.6),
        (float("nan"), 0.5, 0.5),
    ],
)
def test_invalid_split_ratios_are_rejected(ratios, sample_dataset):

    with pytest.raises(DatasetSplitError):

        split_dataset(
            sample_dataset,
            train_ratio=ratios[0],
            validation_ratio=ratios[1],
            test_ratio=ratios[2],
        )


def test_duplicate_event_ids_are_rejected(sample_dataset):

    duplicate_dataset = copy.deepcopy(sample_dataset)

    duplicate_dataset["action_samples"].append(
        copy.deepcopy(
            duplicate_dataset["action_samples"][0]
        )
    )

    with pytest.raises(DatasetSplitError):
        split_dataset(duplicate_dataset)


def test_missing_sample_fields_are_rejected(sample_dataset):

    invalid_dataset = copy.deepcopy(sample_dataset)

    del invalid_dataset["action_samples"][0]["scenario_id"]

    with pytest.raises(DatasetSplitError):
        split_dataset(invalid_dataset)


def test_invalid_binary_label_is_rejected(sample_dataset):

    invalid_dataset = copy.deepcopy(sample_dataset)

    invalid_dataset["action_samples"][0]["binary_label"] = 1

    with pytest.raises(DatasetSplitError):
        split_dataset(invalid_dataset)


def test_invalid_eligibility_flag_is_rejected(sample_dataset):

    invalid_dataset = copy.deepcopy(sample_dataset)

    invalid_dataset["action_samples"][0][
        "eligible_for_binary_training"
    ] = "True"

    with pytest.raises(DatasetSplitError):
        split_dataset(invalid_dataset)


def test_insufficient_eligible_samples_are_rejected(sample_dataset):

    invalid_dataset = copy.deepcopy(sample_dataset)

    invalid_dataset["action_samples"] = (
        invalid_dataset["action_samples"][:2]
    )

    with pytest.raises(DatasetSplitError):
        split_dataset(invalid_dataset)


def test_insufficient_distinct_scenarios_are_rejected(sample_dataset):

    invalid_dataset = copy.deepcopy(sample_dataset)

    for sample in invalid_dataset["action_samples"]:

        if sample["eligible_for_binary_training"]:
            sample["scenario_id"] = "ONE-SCENARIO"

    with pytest.raises(DatasetSplitError):
        split_dataset(invalid_dataset)


# ---------------------------------------------------------
# Original data preservation
# ---------------------------------------------------------

def test_original_dataset_is_not_modified(sample_dataset):

    original_copy = copy.deepcopy(sample_dataset)

    split_dataset(
        sample_dataset,
        random_state=42,
    )

    assert sample_dataset == original_copy


def test_split_samples_preserve_original_fields(valid_split):

    for split_name in ("train", "validation", "test"):

        for sample in valid_split[split_name]:

            assert "event" in sample
            assert "rationale" in sample
            assert "session_id" in sample
            assert "scenario_id" in sample
            assert "event_id" in sample
