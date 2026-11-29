
"""
graph_feature_adapter.py

Purpose:
Connect Member 3's validated graph representation with Member 4's
existing feature encoder and graph exporter.

Responsibilities:
- Validate the graph dictionary.
- Convert canonical event fields into the feature encoder's input format.
- Generate combined text and structured node features.
- Export graph connectivity into PyTorch Geometric tensors.
- Preserve node ordering across features and graph topology.

This module does not:
- Build or modify graph relationships.
- Generate labels.
- Train a model.
- Make SAFE/MALICIOUS decisions.
"""

from typing import Any, Dict, Mapping

import numpy as np

from src.features.feature_encoder import FeatureEncoder
from src.graph.exporter import export_to_pyg_format
from src.graph.graph_validator import validate_graph


class GraphFeatureAdapter:
    """
    Adapts Member 3's graph dictionary for Member 4's GNN pipeline.

    Expected graph format:
        {
            "session_id": str,
            "nodes": list[dict],
            "edges": list[dict]
        }

    Returned format:
        {
            "session_id": str,
            "x": numpy.ndarray,
            "edge_index": torch.Tensor,
            "edge_type": torch.Tensor,
            "node_mapping": list[str]
        }
    """

    # Explicit mapping from canonical source_type values to the
    # provenance categories accepted by NodeFeatureExtractor.
    SOURCE_TYPE_MAPPING = {
        "user": "user_input",
        "user_input": "user_input",

        "assistant": "assistant_generated",
        "assistant_generated": "assistant_generated",

        "document": "retrieved_document",
        "document_store": "retrieved_document",
        "retrieved_context": "retrieved_document",
        "retrieved_document": "retrieved_document",

        "tool": "tool_output",
        "tool_output": "tool_output",

        "system": "system_policy",
        "policy": "system_policy",
        "system_policy": "system_policy",
    }

    # Trust represents the trust level of the event's source.
    # It is NOT the SAFE/MALICIOUS classification label.
    TRUST_MAPPING = {
        "trusted": 1.0,
        "untrusted": 0.0,
    }

    def __init__(
        self,
        feature_encoder: Any = None,
    ) -> None:
        """
        Initialize the adapter.

        An existing FeatureEncoder can be injected for testing
        or reuse. Otherwise, the default encoder is created.
        """

        if feature_encoder is None:
            feature_encoder = FeatureEncoder()

        if not callable(getattr(feature_encoder, "transform", None)):
            raise TypeError(
                "feature_encoder must provide a callable transform() method."
            )

        self.feature_encoder = feature_encoder

    @classmethod
    def _convert_node(
        cls,
        node: Mapping[str, Any],
        position: int,
        session_id: str,
    ) -> Dict[str, Any]:
        """
        Convert one canonical graph node into Member 4's
        expected feature-encoder input format.

        Original node information is preserved in the copied
        dictionary. Only the fields required by the encoder
        are added or adapted.
        """

        if not isinstance(node, Mapping):
            raise TypeError(
                f"Node at position {position} must be a mapping."
            )

        node_id = node.get("node_id")

        if not isinstance(node_id, str) or not node_id:
            raise ValueError(
                f"Node at position {position} has an invalid node_id."
            )

        node_type = node.get("node_type")

        if not isinstance(node_type, str) or not node_type:
            raise ValueError(
                f"Node {node_id!r} has an invalid node_type."
            )

        # Canonical Event content becomes the text input.
        content = node.get("content")

        if content is None:
            content = ""

        if not isinstance(content, str):
            raise TypeError(
                f"Node {node_id!r} content must be a string or None."
            )

        # Convert source_type into the provenance category
        # expected by NodeFeatureExtractor.
        source_type = node.get("source_type")

        if source_type is None or source_type == "":
            source = "unknown"
        else:
            if not isinstance(source_type, str):
                raise TypeError(
                    f"Node {node_id!r} source_type must be a string."
                )

            source = cls.SOURCE_TYPE_MAPPING.get(
                source_type.strip().lower(),
                "unknown",
            )

        # Convert canonical trust strings to the numeric scale
        # expected by NodeFeatureExtractor.
        trust_level = node.get("trust_level")

        if trust_level is None:
            numeric_trust = None
        else:
            if not isinstance(trust_level, str):
                raise TypeError(
                    f"Node {node_id!r} trust_level must be a string."
                )

            trust_value = trust_level.strip().lower()

            if trust_value not in cls.TRUST_MAPPING:
                raise ValueError(
                    f"Node {node_id!r} has unsupported trust_level "
                    f"{trust_level!r}. Expected 'trusted' or 'untrusted'."
                )

            numeric_trust = cls.TRUST_MAPPING[trust_value]

        # Preserve all original fields without modifying Member 3's node.
        adapted_node = dict(node)

        # Fields required by Member 4's NodeFeatureExtractor
        # and FeatureEncoder.
        adapted_node["text"] = content
        adapted_node["source"] = source
        adapted_node["trust_level"] = numeric_trust

        # The graph builder preserves its input node order.
        # Use that same order as the event index when one is absent.
        if adapted_node.get("event_index") is None:
            adapted_node["event_index"] = position

        # Ensure every feature row belongs to the graph's session.
        if adapted_node.get("session_id") != session_id:
            raise ValueError(
                f"Node {node_id!r} does not belong to graph session "
                f"{session_id!r}."
            )

        return adapted_node

    def transform(
        self,
        graph: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Convert a validated graph into model-ready features and topology.

        Parameters
        ----------
        graph:
            Complete graph dictionary produced by
            src.graph.graph_builder.build_session_graph().

        Returns
        -------
        dict:
            session_id:
                Original graph session identifier.

            x:
                Combined node feature matrix.

            edge_index:
                PyTorch Geometric connectivity tensor.

            edge_type:
                Integer edge relationship tensor.

            node_mapping:
                Maps each feature row index to its original node_id.
        """

        if not isinstance(graph, dict):
            raise TypeError("graph must be a dictionary.")

        # Step 1: Validate Member 3's graph.
        validate_graph(graph)

        session_id = graph["session_id"]
        original_nodes = graph["nodes"]

        # Step 2: Convert nodes without modifying the original graph.
        adapted_nodes = [
            self._convert_node(
                node=node,
                position=index,
                session_id=session_id,
            )
            for index, node in enumerate(original_nodes)
        ]

        # Step 3: Generate the combined feature matrix.
        x = self.feature_encoder.transform(adapted_nodes)

        x = np.asarray(x, dtype=np.float32)

        if x.ndim != 2:
            raise ValueError(
                f"Feature matrix must be two-dimensional. Got {x.shape}."
            )

        if x.shape[0] != len(original_nodes):
            raise ValueError(
                "Feature matrix row count does not match graph node count."
            )

        if not np.isfinite(x).all():
            raise ValueError(
                "Feature matrix contains NaN or infinite values."
            )

        # Step 4: Export graph connectivity using Member 3's exporter.
        pyg_graph = export_to_pyg_format(graph)

        node_mapping = pyg_graph["node_mapping"]

        # Step 5: Verify that feature rows and graph indices
        # refer to exactly the same nodes in exactly the same order.
        expected_node_mapping = [
            node["node_id"] for node in original_nodes
        ]

        if node_mapping != expected_node_mapping:
            raise ValueError(
                "Node ordering mismatch between feature matrix "
                "and graph topology."
            )

        # Step 6: Return the complete model input.
        return {
            "session_id": session_id,
            "x": x,
            "edge_index": pyg_graph["edge_index"],
            "edge_type": pyg_graph["edge_type"],
            "node_mapping": node_mapping,
        }


__all__ = ["GraphFeatureAdapter"]
