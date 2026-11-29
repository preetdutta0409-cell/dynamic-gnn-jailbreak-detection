
"""
model_utils.py

Purpose:
Provide shared utilities for R-GCN model loading and
computation device selection.

Responsibilities:
1. Select CPU or CUDA safely.
2. Validate the saved R-GCN checkpoint format.
3. Validate model architecture and label/relation mappings.
4. Reconstruct the existing GCN architecture.
5. Load trained model weights.
6. Return the model in evaluation mode.

Checkpoint format:
Compatible with the checkpoint saved by src/models/train.py.
"""

from pathlib import Path
from typing import Union

import torch

from src.models.gcn_model import GCN


# ---------------------------------------------------------
# Constants
# ---------------------------------------------------------

LABEL_MAPPING = {
    "SAFE": 0,
    "MALICIOUS": 1,
}

EDGE_TYPE_MAPPING = GCN.EDGE_TYPE_MAPPING

REQUIRED_CHECKPOINT_KEYS = {
    "model_state_dict",
    "input_dim",
    "hidden_dim",
    "output_dim",
    "dropout",
    "num_relations",
    "edge_type_mapping",
    "label_mapping",
    "best_epoch",
    "best_validation_loss",
    "random_state",
}


# ---------------------------------------------------------
# Device selection
# ---------------------------------------------------------

def select_device(
    device: Union[str, torch.device, None] = None,
) -> torch.device:
    """
    Select the computation device.

    If device is None:
        Use CUDA when available.
        Otherwise use CPU.

    Explicitly requested unavailable CUDA raises an error.
    """

    if device is None:
        selected_device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        selected_device = torch.device(device)

    if selected_device.type not in {"cpu", "cuda"}:
        raise ValueError(
            "Only CPU and CUDA devices are supported."
        )

    if selected_device.type == "cuda":

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested, but it is not available."
            )

        if selected_device.index is not None:
            if selected_device.index >= torch.cuda.device_count():
                raise RuntimeError(
                    f"CUDA device index {selected_device.index} "
                    "is not available."
                )

    return selected_device


# ---------------------------------------------------------
# Checkpoint validation
# ---------------------------------------------------------

def _validate_checkpoint(
    checkpoint: object,
) -> dict:
    """
    Validate checkpoint structure and metadata.
    """

    if not isinstance(checkpoint, dict):
        raise ValueError(
            "Invalid R-GCN checkpoint format."
        )

    missing_keys = (
        REQUIRED_CHECKPOINT_KEYS - checkpoint.keys()
    )

    if missing_keys:
        raise ValueError(
            "R-GCN checkpoint is missing required fields: "
            f"{sorted(missing_keys)}"
        )

    if checkpoint["label_mapping"] != LABEL_MAPPING:
        raise ValueError(
            "Checkpoint label mapping does not match "
            "SAFE/MALICIOUS classification."
        )

    if checkpoint["edge_type_mapping"] != EDGE_TYPE_MAPPING:
        raise ValueError(
            "Checkpoint edge type mapping does not match "
            "the current graph schema."
        )

    for key in (
        "input_dim",
        "hidden_dim",
        "output_dim",
        "num_relations",
        "best_epoch",
    ):
        value = checkpoint[key]

        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or value <= 0
        ):
            raise ValueError(
                f"Checkpoint field {key!r} must be "
                "a positive integer."
            )

    if checkpoint["output_dim"] != GCN.NUM_CLASSES:
        raise ValueError(
            "Checkpoint output_dim must be 2."
        )

    if checkpoint["num_relations"] != GCN.NUM_RELATIONS:
        raise ValueError(
            "Checkpoint relation count does not match "
            "the current GCN architecture."
        )

    dropout = checkpoint["dropout"]

    if (
        not isinstance(dropout, (int, float))
        or isinstance(dropout, bool)
        or not 0.0 <= dropout < 1.0
    ):
        raise ValueError(
            "Checkpoint dropout must be in the range [0, 1)."
        )

    validation_loss = checkpoint["best_validation_loss"]

    if (
        not isinstance(validation_loss, (int, float))
        or isinstance(validation_loss, bool)
        or not torch.isfinite(
            torch.tensor(float(validation_loss))
        ).item()
        or validation_loss < 0
    ):
        raise ValueError(
            "Checkpoint validation loss is invalid."
        )

    state_dict = checkpoint["model_state_dict"]

    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError(
            "Checkpoint model_state_dict is invalid."
        )

    if not all(
        isinstance(value, torch.Tensor)
        for value in state_dict.values()
    ):
        raise ValueError(
            "Checkpoint state_dict must contain tensors only."
        )

    return checkpoint


# ---------------------------------------------------------
# R-GCN checkpoint loading
# ---------------------------------------------------------

def load_rgcn_checkpoint(
    file_path: Union[str, Path],
    device: Union[str, torch.device, None] = None,
) -> GCN:
    """
    Load a trained R-GCN checkpoint.

    Parameters
    ----------
    file_path:
        Path to the checkpoint saved by train.py.

    device:
        "cpu", "cuda", or a torch.device.
        If None, automatically select CUDA or CPU.

    Returns
    -------
    GCN:
        Model with trained weights loaded and evaluation
        mode enabled.
    """

    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(
            f"R-GCN checkpoint not found: {file_path}"
        )

    selected_device = select_device(device)

    # weights_only=True avoids unrestricted pickle loading.
    checkpoint = torch.load(
        file_path,
        map_location=selected_device,
        weights_only=True,
    )

    checkpoint = _validate_checkpoint(checkpoint)

    # Reconstruct the exact architecture used during training.
    model = GCN(
        input_dim=checkpoint["input_dim"],
        hidden_dim=checkpoint["hidden_dim"],
        output_dim=checkpoint["output_dim"],
        dropout=checkpoint["dropout"],
        num_relations=checkpoint["num_relations"],
    )

    # Load trained parameters.
    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model = model.to(selected_device)

    # Disable dropout and prepare for inference.
    model.eval()

    return model


__all__ = [
    "select_device",
    "load_rgcn_checkpoint",
]
