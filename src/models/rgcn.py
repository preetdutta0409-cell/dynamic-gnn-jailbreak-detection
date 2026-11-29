"""Relational Graph Convolutional Network (R-GCN) for node-level runtime action classification."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import RGCNConv

from src.graph.schema import INVERSE_LABEL_MAPPING, NUM_RELATIONS


class RuntimeRGCN(nn.Module):
    """
    Relational Graph Convolutional Network using PyTorch Geometric's `RGCNConv`.

    Evaluates runtime session graphs across 4 typed relations:
      0: NEXT_EVENT
      1: RESPONDS_TO
      2: RETRIEVED_FROM
      3: REQUESTS_TOOL

    Produces node-level SAFE/MALICIOUS logits `[N, 2]`, from which the target
    `proposed_action` node logits are selected and converted via softmax.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        output_dim: int = 2,
        num_relations: int = NUM_RELATIONS,
        num_layers: int = 2,
        num_bases: Optional[int] = 4,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_relations = num_relations
        self.num_layers = max(1, num_layers)
        self.num_bases = min(num_bases, num_relations) if num_bases else None
        self.dropout = dropout

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(self.num_layers):
            self.convs.append(
                RGCNConv(
                    in_channels=hidden_dim,
                    out_channels=hidden_dim,
                    num_relations=num_relations,
                    num_bases=self.num_bases,
                )
            )
            self.norms.append(nn.LayerNorm(hidden_dim))

        # Combine self-projected features + multi-hop relational context for robust node classification
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
    ) -> torch.Tensor:
        """Return node-level logits of shape `[num_nodes, output_dim]`."""
        h0 = self.input_proj(x)
        h = h0
        for conv, norm in zip(self.convs, self.norms):
            if edge_index.numel() > 0:
                h_rel = conv(h, edge_index, edge_type)
            else:
                h_rel = h
            h = norm(h + F.gelu(h_rel))
            h = F.dropout(h, p=self.dropout, training=self.training)

        combined = torch.cat([h0, h], dim=-1)
        logits = self.classifier(combined)
        return logits

    @torch.no_grad()
    def predict_proposed_action(
        self,
        data: Data,
        device: Optional[torch.device] = None,
    ) -> Dict[str, object]:
        """
        Run node-level R-GCN inference and extract softmax probabilities
        for the designated `proposed_action` node.
        """
        self.eval()
        dev = device or next(self.parameters()).device
        x = data.x.to(dev)
        edge_index = data.edge_index.to(dev)
        edge_type = data.edge_type.to(dev)

        logits = self.forward(x, edge_index, edge_type)
        target_idx = int(data.target_node_idx.item()) if hasattr(data.target_node_idx, "item") else int(data.target_node_idx)

        target_logits = logits[target_idx]
        probs = F.softmax(target_logits, dim=-1).detach().cpu().numpy()
        safe_prob = float(probs[0])
        malicious_prob = float(probs[1])
        pred_idx = int(1 if malicious_prob >= 0.5 else 0)

        return {
            "available": True,
            "architecture": "RuntimeRGCN",
            "target_node_idx": target_idx,
            "target_event_id": getattr(data, "target_event_id", f"node_{target_idx}"),
            "logits": [round(float(v), 5) for v in target_logits.detach().cpu().tolist()],
            "safe_probability": round(safe_prob, 5),
            "malicious_probability": round(malicious_prob, 5),
            "predicted_label": INVERSE_LABEL_MAPPING[pred_idx],
            "confidence": round(max(safe_prob, malicious_prob), 5),
        }
