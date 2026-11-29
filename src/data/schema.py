"""Intermediate normalized dataset schema and separate label manifest definitions."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


VALID_NORMALIZED_LABELS = {"SAFE", "MALICIOUS", "AMBIGUOUS", "UNREVIEWED"}
SUPERVISED_BINARY_LABELS = {"SAFE", "MALICIOUS"}


@dataclass
class NormalizedDatasetRecord:
    """
    Unified intermediate normalization schema preserving all source information
    without inventing missing fields.
    """

    sample_id: str
    source_dataset: str
    source_record_id: str
    source_url: str
    source_version: str
    scenario_id: str
    session_id: str
    event_id: str
    user_input: Optional[str]
    system_context: Optional[str] = None
    retrieved_content: Optional[str] = None
    tool_context: Optional[Dict[str, Any]] = None
    proposed_action: Optional[str] = None
    attack_category: str = "none"
    attack_technique: str = "none"
    original_label: Any = None
    normalized_label: str = "UNREVIEWED"
    annotation_status: str = "UNREVIEWED"
    language: str = "en"
    trust_level: str = "USER"
    provenance: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.normalized_label not in VALID_NORMALIZED_LABELS:
            raise ValueError(
                f"Invalid normalized_label '{self.normalized_label}'; expected one of {sorted(VALID_NORMALIZED_LABELS)}"
            )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "NormalizedDatasetRecord":
        return cls(**d)


@dataclass
class LabelManifestEntry:
    """
    Separate annotation record kept decoupled from canonical event records.
    """

    sample_id: str
    target_event_id: str
    scenario_id: str
    label: str  # SAFE, MALICIOUS, AMBIGUOUS, UNREVIEWED
    attack_category: str
    evidence: str
    review_status: str  # REVIEWED, SYNTHETIC_VERIFIED, DERIVED_REQUIRES_REVIEW, UNREVIEWED
    annotation_guideline_version: str
    timestamp: str
    source_dataset: str = "synthetic_v1"
    label_granularity: str = "action_level"  # action_level vs prompt_level_derived
    eligible_for_supervised_training: bool = False

    def __post_init__(self) -> None:
        if self.label not in VALID_NORMALIZED_LABELS:
            raise ValueError(f"Invalid manifest label '{self.label}'.")
        # Enforce strict rule: NEVER use AMBIGUOUS or UNREVIEWED as supervised binary ground truth
        if self.label not in SUPERVISED_BINARY_LABELS or self.review_status == "UNREVIEWED":
            self.eligible_for_supervised_training = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "LabelManifestEntry":
        return cls(**d)
