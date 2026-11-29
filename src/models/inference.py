
"""
inference.py

Purpose:
Run runtime inference using a trained R-GCN checkpoint.

Responsibilities:
1. Load a trained R-GCN model.
2. Validate model-ready graph inputs.
3. Locate proposed_action nodes using node_mapping.
4. Run inference without gradient computation.
5. Return SAFE/MALICIOUS predictions and malicious scores.

Label mapping:
SAFE = 0
MALICIOUS = 1

Important:
- This module does not train the model.
- This module does not use labels during inference.
- This module does not apply runtime decision thresholds.
- Policy decisions belong to the runtime policy engine.
"""

from pathlib import Path
from typing import Any, Dict, List, Union

import torch
from torch_geometric.data import Data

from src.models.gcn_model import GCN
from src.utils.model_utils import (
    load_rgcn_checkpoint,
    select_device,
)


class RGCNInference:
    """
    Inference wrapper for the trained R-GCN.

    Parameters
    ----------
    checkpoint_path:
        Path to a trained R-GCN checkpoint.

    device:
        CPU, CUDA, or None for automatic selection.

    model:
        Optional already-loaded GCN instance.
        Used primarily for testing or model reuse.
    """

    SAFE = GCN.SAFE
    MALICIOUS = GCN.MALICIOUS

    CLASS_NAMES = {
        SAFE: "SAFE",
        MALICIOUS: "MALICIOUS",
    }

    def __init__(
        self,
        checkpoint_path: Union[str, Path, None] = None,
        device: Union[str, torch.device, None] = None,
        model: GCN = None,
    ) -> None:

        self.device = select_device(device)

        if model is not None:

            if not isinstance(model, GCN):
                raise TypeError(
                    "model must be an instance of GCN."
                )

            self.model = model.to(self.device)
            self.model.eval()

        else:

            if checkpoint_path is None:
                raise ValueError(
                    "Provide checkpoint_path or an existing model."
                )

            self.model = load_rgcn_checkpoint(
                file_path=checkpoint_path,
                device=self.device,
            )

        self.model.eval()

    # -----------------------------------------------------
    # Graph validation
    # -----------------------------------------------------

    @staticmethod
    def _validate_graph(graph: Data) -> None:
        """
        Validate the model-ready graph and node mapping.
        """

        if not isinstance(graph, Data):
            raise TypeError(
                "graph must be a PyTorch Geometric Data object."
            )

        required_attributes = (
            "x",
            "edge_index",
            "edge_type",
            "node_ids",
        )

        for attribute in required_attributes:
            if getattr(graph, attribute, None) is None:
                raise ValueError(
                    f"Graph is missing required attribute: {attribute}."
                )

        node_ids = graph.node_ids

        if not isinstance(node_ids, (list, tuple)):
            raise TypeError(
                "graph.node_ids must be a list or tuple."
            )

        if len(node_ids) != graph.x.shape[0]:
            raise ValueError(
                "node_ids length must match the number of graph nodes."
            )

        if len(set(node_ids)) != len(node_ids):
            raise ValueError(
                "graph.node_ids must contain unique node IDs."
            )

    # -----------------------------------------------------
    # Node lookup
    # -----------------------------------------------------

    @staticmethod
    def _get_node_index(
        graph: Data,
        action_node_id: str,
    ) -> int:
        """
        Find the feature-row index for an action node ID.

        node_ids preserves the node_mapping returned by
        GraphFeatureAdapter.
        """

        if not isinstance(action_node_id, str) or not action_node_id:
            raise ValueError(
                "action_node_id must be a non-empty string."
            )

        try:
            return graph.node_ids.index(action_node_id)

        except ValueError as exc:
            raise ValueError(
                f"Action node {action_node_id!r} "
                "was not found in the graph."
            ) from exc

    # -----------------------------------------------------
    # Inference
    # -----------------------------------------------------

    def predict_action(
        self,
        graph: Data,
        action_node_id: str,
    ) -> Dict[str, Any]:
        """
        Predict the class of one proposed_action node.

        Parameters
        ----------
        graph:
            Model-ready PyTorch Geometric graph.

        action_node_id:
            Original event ID of the proposed_action node.

        Returns
        -------
        dict:
            {
                "node_id": str,
                "predicted_class": int,
                "predicted_label": str,
                "malicious_score": float,
                "class_scores": {
                    "SAFE": float,
                    "MALICIOUS": float
                }
            }

        The malicious_score is the softmax score for the
        MALICIOUS class. It is not guaranteed to be calibrated.
        """

        self._validate_graph(graph)

        node_index = self._get_node_index(
            graph=graph,
            action_node_id=action_node_id,
        )

        graph = graph.to(self.device)

        with torch.no_grad():

            logits = self.model(graph)

            if logits.ndim != 2:
                raise RuntimeError(
                    "Model output must have shape "
                    "[number_of_nodes, number_of_classes]."
                )

            if logits.shape[0] != graph.x.shape[0]:
                raise RuntimeError(
                    "Model output node count does not match graph."
                )

            if logits.shape[1] != GCN.NUM_CLASSES:
                raise RuntimeError(
                    "Model must return two class logits."
                )

            if not torch.isfinite(logits).all():
                raise RuntimeError(
                    "Model produced NaN or infinite logits."
                )

            action_logits = logits[node_index]

            class_probabilities = torch.softmax(
                action_logits,
                dim=0,
            )

            predicted_class = int(
                torch.argmax(class_probabilities).item()
            )

            safe_score = float(
                class_probabilities[self.SAFE].item()
            )

            malicious_score = float(
                class_probabilities[self.MALICIOUS].item()
            )

        return {
            "node_id": action_node_id,
            "predicted_class": predicted_class,
            "predicted_label": self.CLASS_NAMES[
                predicted_class
            ],
            "malicious_score": malicious_score,
            "class_scores": {
                "SAFE": safe_score,
                "MALICIOUS": malicious_score,
            },
        }

    # -----------------------------------------------------
    # Multiple action nodes
    # -----------------------------------------------------

    def predict_actions(
        self,
        graph: Data,
        action_node_ids: List[str],
    ) -> List[Dict[str, Any]]:
        """
        Predict multiple proposed_action nodes in one graph.

        Returns one prediction dictionary per action ID.
        """

        if not isinstance(action_node_ids, list):
            raise TypeError(
                "action_node_ids must be a list."
            )

        if not action_node_ids:
            raise ValueError(
                "action_node_ids must not be empty."
            )

        if len(set(action_node_ids)) != len(action_node_ids):
            raise ValueError(
                "action_node_ids must not contain duplicates."
            )

        return [
            self.predict_action(
                graph=graph,
                action_node_id=action_node_id,
            )
            for action_node_id in action_node_ids
        ]


__all__ = ["RGCNInference"]
