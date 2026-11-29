"""Models package: R-GCN, neural/rule baselines, and checkpoint management."""

from src.models.baselines import NonRelationalGCNBaseline, RuleBasedBaseline, TextOnlyMLPBaseline
from src.models.checkpoint import CheckpointManager, LoadedModelBundle, REQUIRED_METADATA_KEYS
from src.models.rgcn import RuntimeRGCN

__all__ = [
    "RuntimeRGCN",
    "NonRelationalGCNBaseline",
    "TextOnlyMLPBaseline",
    "RuleBasedBaseline",
    "CheckpointManager",
    "LoadedModelBundle",
    "REQUIRED_METADATA_KEYS",
]
