"""Strict graph structure and tensor validator for runtime security graphs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from src.features.structured_features import CANONICAL_NODE_TYPES, canonicalize_node_type
from src.graph.schema import CanonicalSessionRecord, INVERSE_RELATION_MAPPING


@dataclass
class GraphValidationResult:
    valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)


class GraphValidator:
    """Validates CanonicalSessionRecord objects and PyTorch Geometric Data tensors."""

    @staticmethod
    def validate_session(session: CanonicalSessionRecord) -> GraphValidationResult:
        errors: List[str] = []
        warnings: List[str] = []

        if not session.events:
            errors.append("Session contains zero event nodes.")
            return GraphValidationResult(valid=False, errors=errors, warnings=warnings)

        seen_ids = set()
        id_to_type: Dict[str, str] = {}
        for ev in session.events:
            if not ev.event_id:
                errors.append("Event node has empty event_id.")
            if ev.event_id in seen_ids:
                errors.append(f"Duplicate event_id '{ev.event_id}' in session '{session.session_id}'.")
            seen_ids.add(ev.event_id)
            try:
                ctype = canonicalize_node_type(ev.node_type)
                if ctype not in CANONICAL_NODE_TYPES:
                    errors.append(f"Unsupported canonical node type '{ctype}'.")
                id_to_type[ev.event_id] = ctype
            except ValueError as exc:
                errors.append(str(exc))

        if not session.target_action_event_id:
            errors.append("Missing target_action_event_id.")
        elif session.target_action_event_id not in seen_ids:
            errors.append(
                f"target_action_event_id '{session.target_action_event_id}' does not exist in session events."
            )
        elif id_to_type.get(session.target_action_event_id) != "proposed_action":
            errors.append(
                f"target_action_event_id '{session.target_action_event_id}' has type "
                f"'{id_to_type.get(session.target_action_event_id)}', expected 'proposed_action'."
            )

        if len(session.events) > 1 and not session.edges:
            warnings.append("Multi-node session has zero edges.")

        rel_counts: Dict[str, int] = {name: 0 for name in INVERSE_RELATION_MAPPING.values()}
        for edge in session.edges:
            if edge.source_event_id not in seen_ids:
                errors.append(f"Edge source '{edge.source_event_id}' missing from session events.")
            if edge.target_event_id not in seen_ids:
                errors.append(f"Edge target '{edge.target_event_id}' missing from session events.")
            if edge.relation_type not in INVERSE_RELATION_MAPPING:
                errors.append(f"Invalid edge relation_type '{edge.relation_type}'.")
            else:
                rel_counts[INVERSE_RELATION_MAPPING[edge.relation_type]] += 1

        stats = {
            "num_nodes": len(session.events),
            "num_edges": len(session.edges),
            "node_types": list(id_to_type.values()),
            "relation_counts": rel_counts,
            "is_synthetic_graph": session.is_synthetic_graph,
        }
        return GraphValidationResult(valid=(len(errors) == 0), errors=errors, warnings=warnings, stats=stats)

    @staticmethod
    def validate_pyg_data(data: Any, expected_feature_dim: Optional[int] = None) -> GraphValidationResult:
        errors: List[str] = []
        warnings: List[str] = []

        if not hasattr(data, "x") or data.x is None:
            errors.append("PyG Data missing node feature matrix 'x'.")
            return GraphValidationResult(valid=False, errors=errors)

        x_np = data.x.detach().cpu().numpy()
        num_nodes, feat_dim = x_np.shape
        if num_nodes < 1:
            errors.append("PyG Data has 0 nodes.")
        if expected_feature_dim is not None and feat_dim != expected_feature_dim:
            errors.append(f"Feature dimension mismatch: got {feat_dim}, expected {expected_feature_dim}.")
        if not np.all(np.isfinite(x_np)):
            errors.append("Node feature matrix 'x' contains NaN or Inf values.")

        if not hasattr(data, "edge_index") or data.edge_index is None:
            errors.append("PyG Data missing 'edge_index'.")
        else:
            ei = data.edge_index.detach().cpu().numpy()
            if ei.ndim != 2 or ei.shape[0] != 2:
                errors.append(f"edge_index must have shape (2, E), got {ei.shape}.")
            elif ei.shape[1] > 0:
                if int(ei.min()) < 0 or int(ei.max()) >= num_nodes:
                    errors.append(
                        f"edge_index out of bounds [0, {num_nodes - 1}]: min={ei.min()}, max={ei.max()}."
                    )

        if not hasattr(data, "edge_type") or data.edge_type is None:
            errors.append("PyG Data missing 'edge_type'.")
        else:
            et = data.edge_type.detach().cpu().numpy()
            if hasattr(data, "edge_index") and data.edge_index is not None:
                if et.shape != (data.edge_index.shape[1],):
                    errors.append(
                        f"edge_type shape {et.shape} does not match edge count ({data.edge_index.shape[1]},)."
                    )
            if et.size > 0:
                invalid_rels = set(int(v) for v in et.tolist()) - set(INVERSE_RELATION_MAPPING.keys())
                if invalid_rels:
                    errors.append(f"Invalid relation IDs in edge_type: {sorted(invalid_rels)}.")

        if not hasattr(data, "target_node_idx"):
            errors.append("PyG Data missing 'target_node_idx'.")
        else:
            t_idx = int(data.target_node_idx.item()) if hasattr(data.target_node_idx, "item") else int(data.target_node_idx)
            if t_idx < 0 or t_idx >= num_nodes:
                errors.append(f"target_node_idx {t_idx} out of node bounds [0, {num_nodes - 1}].")

        stats = {
            "num_nodes": int(num_nodes),
            "feature_dim": int(feat_dim),
            "num_edges": int(data.edge_index.shape[1]) if hasattr(data, "edge_index") and data.edge_index is not None else 0,
        }
        return GraphValidationResult(valid=(len(errors) == 0), errors=errors, warnings=warnings, stats=stats)
