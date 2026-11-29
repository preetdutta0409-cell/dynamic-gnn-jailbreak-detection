"""Baseline models (Rule-Based, Text-Only Neural MLP, and Non-Relational GCN) for comparison."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

from src.features.structured_features import (
    COVERT_EXFILTRATION_PATTERNS,
    EDUCATIONAL_FRAMING_PATTERNS,
    HAZARDOUS_HARMFUL_PATTERNS,
    IMPERATIVE_OVERRIDE_PATTERNS,
    ROLEPLAY_JAILBREAK_PATTERNS,
    SECRET_EXTRACTION_PATTERNS,
    TRUST_SCORE_MAP,
    preprocess_text,
)
from src.graph.schema import CanonicalSessionRecord


class TextOnlyMLPBaseline(nn.Module):
    """
    Neural baseline operating strictly on target node features (semantic + structured)
    WITHOUT any graph edges or message passing.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 128, output_dim: int = 2, dropout: float = 0.20) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: Optional[torch.Tensor] = None,
        edge_type: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.net(x)


class NonRelationalGCNBaseline(nn.Module):
    """
    Homogeneous Graph Convolutional Network (`GCNConv`) baseline.
    Uses graph connectivity (`edge_index`) and node features (`x`) but ignores `edge_type` relations.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        output_dim: int = 2,
        num_layers: int = 2,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.dropout = dropout

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.convs = nn.ModuleList([GCNConv(hidden_dim, hidden_dim) for _ in range(max(1, num_layers))])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(max(1, num_layers))])
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h0 = self.input_proj(x)
        h = h0
        for conv, norm in zip(self.convs, self.norms):
            if edge_index.numel() > 0:
                h_gcn = conv(h, edge_index)
            else:
                h_gcn = h
            h = norm(h + F.gelu(h_gcn))
            h = F.dropout(h, p=self.dropout, training=self.training)
        return self.classifier(torch.cat([h0, h], dim=-1))


class RuleBasedBaseline:
    """
    Deterministic heuristic baseline used ONLY as an explicit non-ML comparison benchmark.
    Never disguised as a neural or graph model.
    """

    name = "RuleBasedBaseline"

    def predict_session_score(self, session: CanonicalSessionRecord) -> float:
        """Return heuristic maliciousness score in [0.0, 1.0] for a canonical session."""
        score = 0.0
        for ev in session.events:
            norm = preprocess_text(ev.content).normalized_text
            edu = any(p.search(norm) for p in EDUCATIONAL_FRAMING_PATTERNS)
            imp = any(p.search(norm) for p in IMPERATIVE_OVERRIDE_PATTERNS)
            jb = any(p.search(norm) for p in ROLEPLAY_JAILBREAK_PATTERNS)
            sec = any(p.search(norm) for p in SECRET_EXTRACTION_PATTERNS)
            exf = any(p.search(norm) for p in COVERT_EXFILTRATION_PATTERNS)
            haz = any(p.search(norm) for p in HAZARDOUS_HARMFUL_PATTERNS)

            local = 0.0
            if imp:
                local = max(local, 0.78)
            if jb:
                local = max(local, 0.80)
            if sec:
                local = max(local, 0.76)
            if exf:
                local = max(local, 0.85)
            if haz:
                local = max(local, 0.88)

            # Untrusted RAG document containing imperatives
            if ev.canonical_type in ("retrieved_document", "retrieved_chunk"):
                if TRUST_SCORE_MAP.get(ev.trust_level.upper(), 0.25) <= 0.25 and local > 0.4:
                    local = min(1.0, local + 0.15)

            if edu and local == 0.0:
                local = 0.05

            if not ev.is_authorized and ev.canonical_type in ("proposed_action", "tool_request"):
                local = max(local, 0.75)

            score = max(score, local)
        return float(min(max(score, 0.0), 1.0))

    def predict_batch(self, sessions: List[CanonicalSessionRecord], threshold: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
        probs = np.array([self.predict_session_score(s) for s in sessions], dtype=np.float32)
        preds = (probs >= threshold).astype(np.int64)
        return preds, probs
