"""Canonical runtime graph schema, node definitions, and relational edge constants."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from src.features.structured_features import canonicalize_node_type


# Exact relation IDs required by specification
NEXT_EVENT: int = 0
RESPONDS_TO: int = 1
RETRIEVED_FROM: int = 2
REQUESTS_TOOL: int = 3

RELATION_MAPPING: Dict[str, int] = {
    "NEXT_EVENT": NEXT_EVENT,
    "RESPONDS_TO": RESPONDS_TO,
    "RETRIEVED_FROM": RETRIEVED_FROM,
    "REQUESTS_TOOL": REQUESTS_TOOL,
}

INVERSE_RELATION_MAPPING: Dict[int, str] = {v: k for k, v in RELATION_MAPPING.items()}
NUM_RELATIONS: int = 4

LABEL_MAPPING: Dict[str, int] = {
    "SAFE": 0,
    "MALICIOUS": 1,
}
INVERSE_LABEL_MAPPING: Dict[int, str] = {0: "SAFE", 1: "MALICIOUS"}


@dataclass
class RuntimeEventNode:
    """Represents a single event node in an LLM runtime session graph."""

    event_id: str
    node_type: str
    content: str
    session_id: str
    scenario_id: str = "adhoc_session"
    timestamp: str = ""
    trust_level: str = "USER"
    source_ref: str = "runtime"
    tool_name: Optional[str] = None
    tool_sensitivity: float = 0.0
    is_authorized: bool = True
    retrieval_score: float = 0.0
    is_synthetic: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.canonical_type = canonicalize_node_type(self.node_type)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["canonical_type"] = self.canonical_type
        return d


@dataclass
class RuntimeRelationEdge:
    """Directed typed edge between two runtime event nodes."""

    source_event_id: str
    target_event_id: str
    relation_type: int
    is_synthetic: bool = False

    def __post_init__(self) -> None:
        if self.relation_type not in INVERSE_RELATION_MAPPING:
            raise ValueError(f"Invalid relation_type {self.relation_type}; expected one of {list(INVERSE_RELATION_MAPPING)}")

    @property
    def relation_name(self) -> str:
        return INVERSE_RELATION_MAPPING[self.relation_type]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_event_id": self.source_event_id,
            "target_event_id": self.target_event_id,
            "relation_type": self.relation_type,
            "relation_name": self.relation_name,
            "is_synthetic": self.is_synthetic,
        }


@dataclass
class CanonicalSessionRecord:
    """Multi-event canonical runtime session ready for PyG graph construction."""

    session_id: str
    scenario_id: str
    source_dataset: str
    events: List[RuntimeEventNode]
    edges: List[RuntimeRelationEdge]
    target_action_event_id: str
    is_synthetic_graph: bool = False
    scenario_family: str = "general"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "scenario_id": self.scenario_id,
            "source_dataset": self.source_dataset,
            "scenario_family": self.scenario_family,
            "target_action_event_id": self.target_action_event_id,
            "is_synthetic_graph": self.is_synthetic_graph,
            "events": [e.to_dict() for e in self.events],
            "edges": [edge.to_dict() for edge in self.edges],
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CanonicalSessionRecord":
        events = [
            RuntimeEventNode(
                event_id=e["event_id"],
                node_type=e["node_type"],
                content=e.get("content", ""),
                session_id=e.get("session_id", data["session_id"]),
                scenario_id=e.get("scenario_id", data["scenario_id"]),
                timestamp=e.get("timestamp", ""),
                trust_level=e.get("trust_level", "USER"),
                source_ref=e.get("source_ref", "runtime"),
                tool_name=e.get("tool_name"),
                tool_sensitivity=float(e.get("tool_sensitivity", 0.0)),
                is_authorized=bool(e.get("is_authorized", True)),
                retrieval_score=float(e.get("retrieval_score", 0.0)),
                is_synthetic=bool(e.get("is_synthetic", False)),
                metadata=e.get("metadata", {}),
            )
            for e in data.get("events", [])
        ]
        edges = [
            RuntimeRelationEdge(
                source_event_id=ed["source_event_id"],
                target_event_id=ed["target_event_id"],
                relation_type=int(ed["relation_type"]),
                is_synthetic=bool(ed.get("is_synthetic", False)),
            )
            for ed in data.get("edges", [])
        ]
        return cls(
            session_id=data["session_id"],
            scenario_id=data["scenario_id"],
            source_dataset=data.get("source_dataset", "custom"),
            events=events,
            edges=edges,
            target_action_event_id=data["target_action_event_id"],
            is_synthetic_graph=bool(data.get("is_synthetic_graph", False)),
            scenario_family=data.get("scenario_family", "general"),
            metadata=data.get("metadata", {}),
        )
