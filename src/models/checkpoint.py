"""Checkpoint persistence and compatibility verification for RuntimeRGCN and neural baselines."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch

from src.graph.schema import LABEL_MAPPING, NUM_RELATIONS, RELATION_MAPPING
from src.models.baselines import NonRelationalGCNBaseline, TextOnlyMLPBaseline
from src.models.rgcn import RuntimeRGCN


REQUIRED_METADATA_KEYS = {
    "architecture",
    "input_dim",
    "hidden_dim",
    "output_dim",
    "num_relations",
    "relation_mapping",
    "label_mapping",
    "encoder_version",
    "training_dataset_version",
    "training_config",
    "random_seed",
    "validation_metrics",
    "model_version",
}


@dataclass
class LoadedModelBundle:
    loaded: bool
    compatible: bool
    model: Optional[torch.nn.Module]
    metadata: Dict[str, Any]
    status_message: str


class CheckpointManager:
    """Handles saving and strictly validated loading of R-GCN and baseline checkpoints."""

    @staticmethod
    def save_checkpoint(
        model: torch.nn.Module,
        path: Path,
        architecture: str,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        encoder_version: str,
        training_dataset_version: str,
        training_config: Dict[str, Any],
        random_seed: int,
        validation_metrics: Dict[str, Any],
        model_version: str = "rgcn-runtime-v1.0.0",
        num_relations: int = NUM_RELATIONS,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata: Dict[str, Any] = {
            "architecture": architecture,
            "input_dim": int(input_dim),
            "hidden_dim": int(hidden_dim),
            "output_dim": int(output_dim),
            "num_relations": int(num_relations),
            "relation_mapping": dict(RELATION_MAPPING),
            "label_mapping": dict(LABEL_MAPPING),
            "encoder_version": str(encoder_version),
            "training_dataset_version": str(training_dataset_version),
            "training_config": dict(training_config),
            "random_seed": int(random_seed),
            "validation_metrics": dict(validation_metrics),
            "model_version": str(model_version),
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        if extra_metadata:
            metadata.update(extra_metadata)

        payload = {
            "metadata": metadata,
            "state_dict": model.state_dict(),
        }
        torch.save(payload, path)
        return path

    @staticmethod
    def load_checkpoint(
        path: Path,
        expected_input_dim: Optional[int] = None,
        expected_encoder_version: Optional[str] = None,
        strict_encoder_match: bool = True,
        device: Optional[torch.device] = None,
    ) -> LoadedModelBundle:
        """
        Load and validate a model checkpoint.
        Never fabricates predictions if missing or incompatible; returns explicit status.
        """
        if not path.exists():
            return LoadedModelBundle(
                loaded=False,
                compatible=False,
                model=None,
                metadata={},
                status_message=f"Checkpoint file not found at {path}.",
            )

        dev = device or torch.device("cpu")
        try:
            payload = torch.load(path, map_location=dev, weights_only=False)
        except Exception as exc:
            return LoadedModelBundle(
                loaded=False,
                compatible=False,
                model=None,
                metadata={},
                status_message=f"Failed to deserialize checkpoint '{path}': {type(exc).__name__}: {exc}",
            )

        if not isinstance(payload, dict) or "metadata" not in payload or "state_dict" not in payload:
            return LoadedModelBundle(
                loaded=False,
                compatible=False,
                model=None,
                metadata={},
                status_message="Incompatible checkpoint format: missing 'metadata' or 'state_dict'.",
            )

        meta = payload["metadata"]
        missing_keys = REQUIRED_METADATA_KEYS - set(meta.keys())
        if missing_keys:
            return LoadedModelBundle(
                loaded=False,
                compatible=False,
                model=None,
                metadata=meta,
                status_message=f"Incompatible checkpoint metadata; missing keys: {sorted(missing_keys)}",
            )

        if expected_input_dim is not None and int(meta["input_dim"]) != int(expected_input_dim):
            return LoadedModelBundle(
                loaded=False,
                compatible=False,
                model=None,
                metadata=meta,
                status_message=(
                    f"Incompatible input_dim: checkpoint expects {meta['input_dim']}, "
                    f"runtime encoder produces {expected_input_dim}."
                ),
            )

        if strict_encoder_match and expected_encoder_version is not None:
            if str(meta["encoder_version"]) != str(expected_encoder_version):
                return LoadedModelBundle(
                    loaded=False,
                    compatible=False,
                    model=None,
                    metadata=meta,
                    status_message=(
                        f"Incompatible encoder_version: checkpoint trained with '{meta['encoder_version']}', "
                        f"active encoder is '{expected_encoder_version}'."
                    ),
                )

        if dict(meta["relation_mapping"]) != dict(RELATION_MAPPING):
            return LoadedModelBundle(
                loaded=False,
                compatible=False,
                model=None,
                metadata=meta,
                status_message=(
                    f"Incompatible relation_mapping: checkpoint={meta['relation_mapping']} vs expected={RELATION_MAPPING}"
                ),
            )

        arch = str(meta["architecture"])
        t_cfg = meta.get("training_config", {})
        num_layers = int(t_cfg.get("num_layers", 2))
        dropout = float(t_cfg.get("dropout", 0.20))
        num_bases = t_cfg.get("num_bases", 4)

        try:
            if arch == "RuntimeRGCN":
                model: torch.nn.Module = RuntimeRGCN(
                    input_dim=int(meta["input_dim"]),
                    hidden_dim=int(meta["hidden_dim"]),
                    output_dim=int(meta["output_dim"]),
                    num_relations=int(meta["num_relations"]),
                    num_layers=num_layers,
                    num_bases=int(num_bases) if num_bases is not None else None,
                    dropout=dropout,
                )
            elif arch == "NonRelationalGCNBaseline":
                model = NonRelationalGCNBaseline(
                    input_dim=int(meta["input_dim"]),
                    hidden_dim=int(meta["hidden_dim"]),
                    output_dim=int(meta["output_dim"]),
                    num_layers=num_layers,
                    dropout=dropout,
                )
            elif arch == "TextOnlyMLPBaseline":
                model = TextOnlyMLPBaseline(
                    input_dim=int(meta["input_dim"]),
                    hidden_dim=int(meta["hidden_dim"]),
                    output_dim=int(meta["output_dim"]),
                    dropout=dropout,
                )
            else:
                return LoadedModelBundle(
                    loaded=False,
                    compatible=False,
                    model=None,
                    metadata=meta,
                    status_message=f"Unsupported checkpoint architecture '{arch}'.",
                )

            model.load_state_dict(payload["state_dict"], strict=True)
            model.to(dev)
            model.eval()
        except Exception as exc:
            return LoadedModelBundle(
                loaded=False,
                compatible=False,
                model=None,
                metadata=meta,
                status_message=f"State dict incompatible with {arch}: {type(exc).__name__}: {exc}",
            )

        return LoadedModelBundle(
            loaded=True,
            compatible=True,
            model=model,
            metadata=meta,
            status_message=f"Loaded verified {arch} checkpoint ({meta['model_version']}).",
        )
