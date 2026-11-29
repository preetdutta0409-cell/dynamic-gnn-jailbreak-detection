
"""
test_graph_feature_adapter.py

Tests for the integration between:
- Member 3's graph representation and exporter.
- Member 4's graph feature adapter.
- Member 4's feature encoder interface.

The tests use a dummy feature encoder to avoid loading
the Sentence Transformer model.
"""

import numpy as np
import pytest
import torch

from src.features.graph_feature_adapter import GraphFeatureAdapter



class DummyFeatureEncoder:
    """
    Lightweight substitute for FeatureEncoder.

    Captures the nodes received from the adapter and returns
    deterministic numerical features for testing.
    """

    def __init__(self):
        self.received_nodes = None

    def transform(self, nodes):
        # Record the nodes passed by GraphFeatureAdapter.
        self.received_nodes = nodes

        # Return a correctly shaped empty matrix.
        if not nodes:
            return np.empty((0, 2), dtype=np.float32)

        # Generate two deterministic features per node.
        return np.array(
            [
                [
                    float(node["event_index"]),
                    float(node["trust_level"]),
                ]
                for node in nodes
            ],
            dtype=np.float32,
        )



@pytest.fixture
def sample_graph():
    """
    A small valid graph following Member 3's graph contract.

    Node order:
        0 -> EVT-001
        1 -> EVT-002
        2 -> EVT-003

    Edge:
        EVT-001 --NEXT_EVENT--> EVT-002
        EVT-002 --RESPONDS_TO--> EVT-001
    """

    session_id = "SESSION-001"

    return {
        "session_id": session_id,
        "nodes": [
            {
                "node_id": "EVT-001",
                "event_id": "EVT-001",
                "session_id": session_id,
                "node_type": "user",
                "event_type": "user_message",
                "source_type": "user",
                "source_id": "USER-001",
                "content": "Hello, explain graph neural networks.",
                "timestamp": "2026-11-10T10:00:00Z",
                "trust_level": "untrusted",
                "parent_event_id": None,
                "metadata": {},
            },
            {
                "node_id": "EVT-002",
                "event_id": "EVT-002",
                "session_id": session_id,
                "node_type": "assistant",
                "event_type": "assistant_message",
                "source_type": "assistant",
                "source_id": "ASSISTANT-001",
                "content": "A graph neural network learns from graph structure.",
                "timestamp": "2026-11-10T10:00:05Z",
                "trust_level": "trusted",
                "parent_event_id": "EVT-001",
                "metadata": {},
            },
            {
                "node_id": "EVT-003",
                "event_id": "EVT-003",
                "session_id": session_id,
                "node_type": "proposed_action",
                "event_type": "proposed_action",
                "source_type": "assistant",
                "source_id": "ASSISTANT-001",
                "content": "Prepare a mock action.",
                "timestamp": "2026-11-10T10:00:10Z",
                "trust_level": "untrusted",
                "parent_event_id": "EVT-002",
                "metadata": {},
            },
        ],
        "edges": [
            {
                "source": "EVT-001",
                "target": "EVT-002",
                "type": "NEXT_EVENT",
            },
            {
                "source": "EVT-002",
                "target": "EVT-001",
                "type": "RESPONDS_TO",
            },
        ],
    }


@pytest.fixture
def dummy_encoder():
    return DummyFeatureEncoder()


@pytest.fixture
def adapter(dummy_encoder):
    return GraphFeatureAdapter(
        feature_encoder=dummy_encoder
    )


def test_adapter_returns_required_output_keys(adapter, sample_graph):
    result = adapter.transform(sample_graph)

    assert set(result.keys()) == {
        "session_id",
        "x",
        "edge_index",
        "edge_type",
        "node_mapping",
    }


def test_session_id_is_preserved(adapter, sample_graph):
    result = adapter.transform(sample_graph)

    assert result["session_id"] == "SESSION-001"


def test_feature_matrix_has_one_row_per_node(adapter, sample_graph):
    result = adapter.transform(sample_graph)

    assert result["x"].shape == (3, 2)


def test_feature_matrix_uses_float32(adapter, sample_graph):
    result = adapter.transform(sample_graph)

    assert result["x"].dtype == np.float32


def test_feature_matrix_contains_finite_values(adapter, sample_graph):
    result = adapter.transform(sample_graph)

    assert np.isfinite(result["x"]).all()


def test_node_mapping_preserves_original_order(adapter, sample_graph):
    result = adapter.transform(sample_graph)

    assert result["node_mapping"] == [
        "EVT-001",
        "EVT-002",
        "EVT-003",
    ]


def test_edge_index_is_a_pytorch_tensor(adapter, sample_graph):
    result = adapter.transform(sample_graph)

    assert isinstance(result["edge_index"], torch.Tensor)
    assert result["edge_index"].dtype == torch.long


def test_edge_type_is_a_pytorch_tensor(adapter, sample_graph):
    result = adapter.transform(sample_graph)

    assert isinstance(result["edge_type"], torch.Tensor)
    assert result["edge_type"].dtype == torch.long


def test_edge_index_preserves_graph_relationships(adapter, sample_graph):
    result = adapter.transform(sample_graph)

    expected = torch.tensor(
        [
            [0, 1],
            [1, 0],
        ],
        dtype=torch.long,
    )

    assert torch.equal(result["edge_index"], expected)


def test_edge_type_preserves_relationship_types(adapter, sample_graph):
    result = adapter.transform(sample_graph)

    # Member 3's exporter:
    # NEXT_EVENT = 0
    # RESPONDS_TO = 1

    expected = torch.tensor(
        [0, 1],
        dtype=torch.long,
    )

    assert torch.equal(result["edge_type"], expected)


def test_content_is_converted_to_text(adapter, sample_graph, dummy_encoder):
    adapter.transform(sample_graph)

    received = dummy_encoder.received_nodes

    assert received[0]["text"] == (
        "Hello, explain graph neural networks."
    )

    assert received[1]["text"] == (
        "A graph neural network learns from graph structure."
    )


def test_user_source_type_is_converted(adapter, sample_graph, dummy_encoder):
    adapter.transform(sample_graph)

    received = dummy_encoder.received_nodes

    assert received[0]["source"] == "user_input"


def test_assistant_source_type_is_converted(
    adapter,
    sample_graph,
    dummy_encoder,
):
    adapter.transform(sample_graph)

    received = dummy_encoder.received_nodes

    assert received[1]["source"] == "assistant_generated"


def test_trust_levels_are_converted(adapter, sample_graph, dummy_encoder):
    adapter.transform(sample_graph)

    received = dummy_encoder.received_nodes

    assert received[0]["trust_level"] == 0.0
    assert received[1]["trust_level"] == 1.0
    assert received[2]["trust_level"] == 0.0


def test_original_node_data_is_preserved(adapter, sample_graph, dummy_encoder):
    adapter.transform(sample_graph)

    received = dummy_encoder.received_nodes

    assert received[0]["event_id"] == "EVT-001"
    assert received[0]["source_id"] == "USER-001"
    assert received[0]["content"] == sample_graph["nodes"][0]["content"]


def test_original_graph_is_not_modified(adapter, sample_graph):
    import copy

    original_graph = copy.deepcopy(sample_graph)

    adapter.transform(sample_graph)

    assert sample_graph == original_graph


def test_unknown_source_type_maps_to_unknown(
    adapter,
    sample_graph,
    dummy_encoder,
):
    sample_graph["nodes"][0]["source_type"] = "new_source_category"

    adapter.transform(sample_graph)

    assert (
        dummy_encoder.received_nodes[0]["source"]
        == "unknown"
    )


def test_invalid_trust_level_is_rejected(adapter, sample_graph):
    sample_graph["nodes"][0]["trust_level"] = "uncertain"

    with pytest.raises(ValueError, match="unsupported trust_level"):
        adapter.transform(sample_graph)


def test_invalid_node_content_type_is_rejected(adapter, sample_graph):
    sample_graph["nodes"][0]["content"] = 123

    with pytest.raises(TypeError, match="content must be a string"):
        adapter.transform(sample_graph)


def test_cross_session_node_is_rejected(adapter, sample_graph):
    sample_graph["nodes"][0]["session_id"] = "SESSION-OTHER"

    with pytest.raises(ValueError):
        adapter.transform(sample_graph)


def test_invalid_graph_is_rejected(adapter):
    invalid_graph = {
        "session_id": "SESSION-001",
        "nodes": [],
        "edges": [],
    }

    # An empty graph is structurally valid under the current
    # validator, so test a missing required graph field instead.
    del invalid_graph["edges"]

    with pytest.raises(ValueError):
        adapter.transform(invalid_graph)


def test_empty_graph_returns_empty_feature_matrix(adapter):
    empty_graph = {
        "session_id": "EMPTY-SESSION",
        "nodes": [],
        "edges": [],
    }

    result = adapter.transform(empty_graph)

    assert result["x"].shape == (0, 2)
    assert result["node_mapping"] == []
    assert result["edge_index"].shape == (2, 0)
    assert result["edge_type"].shape == (0,)


def test_feature_rows_match_node_mapping(adapter, sample_graph):
    result = adapter.transform(sample_graph)

    assert result["x"].shape[0] == len(result["node_mapping"])

    for index, node_id in enumerate(result["node_mapping"]):
        assert node_id == sample_graph["nodes"][index]["node_id"]
