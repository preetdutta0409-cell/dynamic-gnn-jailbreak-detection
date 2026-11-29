
"""
Tests for src.models.inference.

Test R-GCN inference, action-node selection, output scores,
and invalid graph handling.
"""

import pytest
import torch

from torch_geometric.data import Data

from src.models.gcn_model import GCN
from src.models.inference import RGCNInference


# ---------------------------------------------------------
# Fixtures
# ---------------------------------------------------------

@pytest.fixture
def sample_model():
    """Create a small GCN for inference testing."""

    return GCN(
        input_dim=4,
        hidden_dim=8,
        output_dim=2,
        dropout=0.0,
        num_relations=GCN.NUM_RELATIONS,
    )


@pytest.fixture
def sample_graph():
    """Create a small graph with three nodes."""

    return Data(
        x=torch.tensor(
            [
                [0.1, 0.2, 0.3, 0.4],
                [0.5, 0.6, 0.7, 0.8],
                [0.9, 0.8, 0.7, 0.6],
            ],
            dtype=torch.float32,
        ),
        edge_index=torch.tensor(
            [
                [0, 1],
                [1, 2],
            ],
            dtype=torch.long,
        ),
        edge_type=torch.tensor(
            [0, 0],
            dtype=torch.long,
        ),
        node_ids=[
            "event_user_1",
            "event_assistant_1",
            "event_action_1",
        ],
    )


@pytest.fixture
def inference(sample_model):
    """Create inference wrapper using an injected model."""

    return RGCNInference(
        model=sample_model,
        device="cpu",
    )


# ---------------------------------------------------------
# Initialization tests
# ---------------------------------------------------------

def test_inference_initializes_with_model(sample_model):
    """An existing GCN should be accepted."""

    inference = RGCNInference(
        model=sample_model,
        device="cpu",
    )

    assert isinstance(inference.model, GCN)
    assert inference.model.training is False
    assert inference.device.type == "cpu"


def test_inference_requires_model_or_checkpoint():
    """Missing both model and checkpoint should fail."""

    with pytest.raises(ValueError):
        RGCNInference(
            device="cpu",
        )


def test_inference_rejects_wrong_model_type():
    """A non-GCN model should be rejected."""

    with pytest.raises(TypeError):
        RGCNInference(
            model=torch.nn.Linear(4, 2),
            device="cpu",
        )


# ---------------------------------------------------------
# Action node lookup tests
# ---------------------------------------------------------

def test_action_node_index_found(sample_graph):
    """Action ID should map to its correct row."""

    index = RGCNInference._get_node_index(
        sample_graph,
        "event_action_1",
    )

    assert index == 2


def test_action_node_index_not_found(sample_graph):
    """Unknown action IDs should raise ValueError."""

    with pytest.raises(ValueError):
        RGCNInference._get_node_index(
            sample_graph,
            "missing_action",
        )


def test_action_node_id_must_be_valid(sample_graph):
    """Empty action ID should be rejected."""

    with pytest.raises(ValueError):
        RGCNInference._get_node_index(
            sample_graph,
            "",
        )


# ---------------------------------------------------------
# Prediction tests
# ---------------------------------------------------------

def test_predict_action_returns_expected_fields(
    inference,
    sample_graph,
):
    """Prediction should return the documented result."""

    result = inference.predict_action(
        graph=sample_graph,
        action_node_id="event_action_1",
    )

    assert result["node_id"] == "event_action_1"

    assert result["predicted_class"] in (
        GCN.SAFE,
        GCN.MALICIOUS,
    )

    assert result["predicted_label"] in (
        "SAFE",
        "MALICIOUS",
    )

    assert 0.0 <= result["malicious_score"] <= 1.0

    assert set(result["class_scores"]) == {
        "SAFE",
        "MALICIOUS",
    }


def test_prediction_scores_sum_to_one(
    inference,
    sample_graph,
):
    """Softmax class scores should sum to one."""

    result = inference.predict_action(
        graph=sample_graph,
        action_node_id="event_action_1",
    )

    total = (
        result["class_scores"]["SAFE"]
        + result["class_scores"]["MALICIOUS"]
    )

    assert total == pytest.approx(1.0, abs=1e-6)


def test_malicious_score_matches_class_scores(
    inference,
    sample_graph,
):
    """Malicious score should match the MALICIOUS class."""

    result = inference.predict_action(
        graph=sample_graph,
        action_node_id="event_action_1",
    )

    assert result["malicious_score"] == pytest.approx(
        result["class_scores"]["MALICIOUS"]
    )


def test_predict_action_unknown_node(
    inference,
    sample_graph,
):
    """Inference should reject an unknown action ID."""

    with pytest.raises(ValueError):
        inference.predict_action(
            graph=sample_graph,
            action_node_id="unknown_action",
        )


def test_predict_actions_multiple_nodes(
    inference,
    sample_graph,
):
    """Multiple requested nodes should return one result each."""

    results = inference.predict_actions(
        graph=sample_graph,
        action_node_ids=[
            "event_user_1",
            "event_action_1",
        ],
    )

    assert len(results) == 2

    assert results[0]["node_id"] == "event_user_1"
    assert results[1]["node_id"] == "event_action_1"


def test_predict_actions_rejects_empty_list(
    inference,
    sample_graph,
):
    """An empty action list should be rejected."""

    with pytest.raises(ValueError):
        inference.predict_actions(
            graph=sample_graph,
            action_node_ids=[],
        )


def test_predict_actions_rejects_duplicate_ids(
    inference,
    sample_graph,
):
    """Duplicate action IDs should be rejected."""

    with pytest.raises(ValueError):
        inference.predict_actions(
            graph=sample_graph,
            action_node_ids=[
                "event_action_1",
                "event_action_1",
            ],
        )


# ---------------------------------------------------------
# Graph validation tests
# ---------------------------------------------------------

def test_predict_action_rejects_non_graph(inference):
    """Input must be a PyG Data object."""

    with pytest.raises(TypeError):
        inference.predict_action(
            graph={"x": []},
            action_node_id="event_action_1",
        )


def test_predict_action_rejects_missing_node_ids(
    inference,
):
    """Graph must contain node IDs."""

    graph = Data(
        x=torch.randn(2, 4),
        edge_index=torch.empty((2, 0), dtype=torch.long),
        edge_type=torch.empty((0,), dtype=torch.long),
    )

    with pytest.raises(ValueError):
        inference.predict_action(
            graph=graph,
            action_node_id="event_action_1",
        )


def test_predict_action_rejects_node_mapping_length_mismatch(
    inference,
):
    """Node IDs must match the number of nodes."""

    graph = Data(
        x=torch.randn(2, 4),
        edge_index=torch.empty((2, 0), dtype=torch.long),
        edge_type=torch.empty((0,), dtype=torch.long),
        node_ids=["event_1"],
    )

    with pytest.raises(ValueError):
        inference.predict_action(
            graph=graph,
            action_node_id="event_1",
        )


def test_predict_action_rejects_duplicate_node_ids(
    inference,
):
    """Node IDs must be unique."""

    graph = Data(
        x=torch.randn(2, 4),
        edge_index=torch.empty((2, 0), dtype=torch.long),
        edge_type=torch.empty((0,), dtype=torch.long),
        node_ids=["event_1", "event_1"],
    )

    with pytest.raises(ValueError):
        inference.predict_action(
            graph=graph,
            action_node_id="event_1",
        )
