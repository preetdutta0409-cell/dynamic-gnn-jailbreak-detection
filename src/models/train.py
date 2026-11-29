
"""
train.py

Purpose:
Train the Relational Graph Convolutional Network (R-GCN)
for node-level SAFE / MALICIOUS action classification.

Pipeline:
1. Load canonical events and their separate label manifest.
2. Split eligible action samples by scenario_id.
3. Build one complete graph per session.
4. Generate node features and export graph relationships.
5. Map reviewed action labels to proposed_action node indices.
6. Train the R-GCN using training graphs.
7. Select the best model using validation loss.
8. Save the best model checkpoint.

Important:
- Labels are never included in node input features.
- Only eligible, reviewed SAFE/MALICIOUS actions contribute to loss.
- All events in a session remain in the same graph.
- The test split is not used for training or model selection.
"""

from __future__ import annotations

import random
import yaml

from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
)
from torch import nn
from torch.optim import AdamW
from torch_geometric.data import Data

from src.data.dataset_loader import load_dataset
from src.data.split_dataset import split_dataset
from src.features.graph_feature_adapter import GraphFeatureAdapter
from src.graph.graph_builder import build_session_graph
from src.models.gcn_model import GCN


# ---------------------------------------------------------
# Constants
# ---------------------------------------------------------

DEFAULT_EVENTS_PATH = "data/raw/pilot_events.jsonl"
DEFAULT_MANIFEST_PATH = "data/raw/pilot_manifest.jsonl"
DEFAULT_CHECKPOINT_PATH = "models/checkpoints/best_rgcn.pt"
DEFAULT_MODEL_CONFIG_PATH = "configs/model_config.yaml"

LABEL_MAPPING = {
    "SAFE": 0,
    "MALICIOUS": 1,
}


# ---------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------

def set_seed(seed: int = 42) -> None:
    """
    Set random seeds for reproducible experiments.

    Note:
    Exact reproducibility can still depend on the hardware
    and operations used by the underlying libraries.
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------
# Session graph preparation
# ---------------------------------------------------------

def _prepare_split_graphs(
    split_samples: list[dict[str, Any]],
    sessions: list[dict[str, Any]],
    feature_adapter: GraphFeatureAdapter,
) -> list[dict[str, Any]]:
    """
    Prepare one model-ready graph for every session represented
    in the supplied split.

    Every graph retains all events in its session. Labels are
    stored separately as target indices and target labels.

    Returns
    -------
    list:
        Each item contains:
            graph          : PyTorch Geometric Data object
            target_indices : indices of labelled action nodes
            labels         : SAFE/MALICIOUS labels
            session_id     : original session identifier
    """

    if not isinstance(split_samples, list):
        raise TypeError("split_samples must be a list.")

    if not isinstance(sessions, list):
        raise TypeError("sessions must be a list.")

    # Group eligible action samples by session.
    samples_by_session = defaultdict(list)

    for sample in split_samples:
        session_id = sample["session_id"]
        samples_by_session[session_id].append(sample)

    # Index complete session records.
    sessions_by_id = {}

    for session in sessions:
        session_id = session["session_id"]

        if session_id in sessions_by_id:
            raise ValueError(
                f"Duplicate session record found: {session_id!r}."
            )

        sessions_by_id[session_id] = session

    prepared_graphs = []

    # Build one graph per session.
    for session_id, action_samples in samples_by_session.items():

        if session_id not in sessions_by_id:
            raise ValueError(
                f"Session {session_id!r} was not found "
                "in the loaded dataset."
            )

        session_record = sessions_by_id[session_id]
        events = session_record["events"]

        # Step 1: Build the complete session graph.
        graph_dict = build_session_graph(events)

        if graph_dict["session_id"] != session_id:
            raise ValueError(
                f"Graph builder returned an unexpected session ID "
                f"for {session_id!r}."
            )

        # Step 2: Generate features and export graph topology.
        adapted = feature_adapter.transform(graph_dict)

        node_mapping = adapted["node_mapping"]

        # Map original event IDs to feature-row indices.
        node_index_by_id = {
            node_id: index
            for index, node_id in enumerate(node_mapping)
        }

        # Confirm node types using the original graph.
        node_type_by_id = {
            node["node_id"]: node["node_type"]
            for node in graph_dict["nodes"]
        }

        target_indices = []
        target_labels = []
        seen_target_ids = set()

        # Step 3: Map action labels to proposed_action nodes.
        for sample in action_samples:

            event_id = sample["event_id"]

            if event_id in seen_target_ids:
                raise ValueError(
                    f"Duplicate target action {event_id!r} "
                    f"found in session {session_id!r}."
                )

            seen_target_ids.add(event_id)

            if event_id not in node_index_by_id:
                raise ValueError(
                    f"Action event {event_id!r} was not found "
                    "in the graph's node mapping."
                )

            if node_type_by_id.get(event_id) != "proposed_action":
                raise ValueError(
                    f"Target event {event_id!r} is not a "
                    "proposed_action node."
                )

            label = sample["binary_label"]

            if label not in (0, 1):
                raise ValueError(
                    f"Action {event_id!r} has an invalid "
                    "binary training label."
                )

            target_indices.append(node_index_by_id[event_id])
            target_labels.append(label)

        # Step 4: Construct the PyTorch Geometric Data object.
        graph_data = Data(
            x=torch.as_tensor(
                adapted["x"],
                dtype=torch.float32,
            ),
            edge_index=adapted["edge_index"].to(
                dtype=torch.long
            ),
            edge_type=adapted["edge_type"].to(
                dtype=torch.long
            ),
            node_ids=list(node_mapping),
        )

        prepared_graphs.append(
            {
                "graph": graph_data,
                "target_indices": torch.tensor(
                    target_indices,
                    dtype=torch.long,
                ),
                "labels": torch.tensor(
                    target_labels,
                    dtype=torch.long,
                ),
                "session_id": session_id,
            }
        )

    if not prepared_graphs:
        raise ValueError(
            "No session graphs could be prepared for this split."
        )

    return prepared_graphs


# ---------------------------------------------------------
# Training and evaluation helpers
# ---------------------------------------------------------

def _run_epoch(
    model: GCN,
    graphs: list[dict[str, Any]],
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
    """
    Run one training or evaluation epoch.

    If optimizer is supplied:
        Model parameters are updated.

    If optimizer is None:
        The model is evaluated without parameter updates.

    Loss is calculated only for labelled proposed_action nodes.
    """

    is_training = optimizer is not None

    if is_training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_targets = 0

    all_labels = []
    all_predictions = []

    for item in graphs:

        graph = item["graph"].to(device)

        target_indices = item["target_indices"].to(device)
        labels = item["labels"].to(device)

        if target_indices.numel() == 0:
            continue

        if is_training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(is_training):

            # Predict logits for every node in the session graph.
            logits = model(graph)

            # Select only labelled proposed_action nodes.
            action_logits = logits[target_indices]

            # Calculate loss only on eligible SAFE/MALICIOUS nodes.
            loss = criterion(action_logits, labels)

            if is_training:
                loss.backward()
                optimizer.step()

        number_of_targets = labels.numel()

        total_loss += loss.item() * number_of_targets
        total_targets += number_of_targets

        predictions = action_logits.argmax(dim=1)

        all_labels.extend(labels.detach().cpu().tolist())
        all_predictions.extend(
            predictions.detach().cpu().tolist()
        )

    if total_targets == 0:
        raise ValueError(
            "No labelled action nodes were processed in this epoch."
        )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            all_labels,
            all_predictions,
            average="binary",
            zero_division=0,
        )
    )

    return {
        "loss": total_loss / total_targets,
        "accuracy": accuracy_score(
            all_labels,
            all_predictions,
        ),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


# ---------------------------------------------------------
# Main training function
# ---------------------------------------------------------

def train_model(
    events_path: str | Path = DEFAULT_EVENTS_PATH,
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
    epochs: int = 100,
    learning_rate: float = 0.001,
    weight_decay: float = 0.0001,
    hidden_dim: int = 64,
    dropout: float = 0.3,
    patience: int = 15,
    random_state: int = 42,
    device: str | None = None,
    expected_input_dim: int | None = None,
) -> dict[str, Any]:
    """
    Load data, prepare session graphs, and train the R-GCN.

    The validation split controls early stopping and model
    selection. The test split is deliberately not evaluated here.

    Returns
    -------
    dict:
        model:
            Trained model with its best validation checkpoint loaded.

        history:
            Per-epoch training and validation metrics.

        best_epoch:
            Epoch with the lowest validation loss.

        best_validation_loss:
            Lowest validation loss.

        checkpoint_path:
            Location where the best model was saved.

        split_statistics:
            Statistics returned by split_dataset().
    """

    # -----------------------------------------------------
    # Step 1: Validate training parameters
    # -----------------------------------------------------

    if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs <= 0:
        raise ValueError("epochs must be a positive integer.")

    if not isinstance(patience, int) or isinstance(patience, bool) or patience <= 0:
        raise ValueError("patience must be a positive integer.")

    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")

    if weight_decay < 0:
        raise ValueError("weight_decay cannot be negative.")

    if hidden_dim <= 0:
        raise ValueError("hidden_dim must be positive.")

    if not 0.0 <= dropout < 1.0:
        raise ValueError("dropout must be in the range [0, 1).")

    if expected_input_dim is not None:
        if (
            not isinstance(expected_input_dim, int)
            or isinstance(expected_input_dim, bool)
            or expected_input_dim <= 0
        ):
            raise ValueError(
                "expected_input_dim must be a positive integer."
            )

    set_seed(random_state)

    # -----------------------------------------------------
    # Step 2: Select computation device
    # -----------------------------------------------------

    if device is None:
        selected_device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        selected_device = torch.device(device)

    if selected_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested, but it is not available."
        )

    # -----------------------------------------------------
    # Step 3: Load dataset
    # -----------------------------------------------------

    dataset = load_dataset(
        events_path=events_path,
        manifest_path=manifest_path,
    )

    print("\nDataset loaded successfully.")
    print(f"Total events: {dataset['statistics']['total_events']}")
    print(f"Total sessions: {dataset['statistics']['total_sessions']}")
    print(
        "Eligible actions: "
        f"{dataset['statistics']['binary_training_eligible']}"
    )

    # -----------------------------------------------------
    # Step 4: Split eligible action samples
    # -----------------------------------------------------

    splits = split_dataset(
        dataset,
        random_state=random_state,
    )

    split_statistics = splits["statistics"]

    if split_statistics["scenario_leakage"]:
        raise RuntimeError("Scenario leakage detected.")

    if split_statistics["session_leakage"]:
        raise RuntimeError("Session leakage detected.")

    print("\nDataset split completed.")
    print(f"Training actions: {len(splits['train'])}")
    print(f"Validation actions: {len(splits['validation'])}")
    print(f"Test actions held out: {len(splits['test'])}")

    # -----------------------------------------------------
    # Step 5: Initialize feature adapter
    # -----------------------------------------------------

    feature_adapter = GraphFeatureAdapter()

    input_dim = (
        feature_adapter.feature_encoder.get_output_dimension()
    )

    if expected_input_dim is not None:
        if input_dim != expected_input_dim:
            raise ValueError(
                "Configured input_dim does not match the "
                f"feature encoder output. Configured: "
                f"{expected_input_dim}, actual: {input_dim}."
            )

    print(f"\nInput feature dimension: {input_dim}")

    # -----------------------------------------------------
    # Step 6: Prepare training and validation graphs
    # -----------------------------------------------------

    train_graphs = _prepare_split_graphs(
        split_samples=splits["train"],
        sessions=dataset["sessions"],
        feature_adapter=feature_adapter,
    )

    validation_graphs = _prepare_split_graphs(
        split_samples=splits["validation"],
        sessions=dataset["sessions"],
        feature_adapter=feature_adapter,
    )

    print(f"Training session graphs: {len(train_graphs)}")
    print(f"Validation session graphs: {len(validation_graphs)}")

    # The test graphs are intentionally not constructed here.
    # Their labels and features remain unused during model selection.

    # -----------------------------------------------------
    # Step 7: Initialize R-GCN
    # -----------------------------------------------------

    model = GCN(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        output_dim=2,
        dropout=dropout,
    ).to(selected_device)

    criterion = nn.CrossEntropyLoss()

    optimizer = AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    # -----------------------------------------------------
    # Step 8: Training loop with early stopping
    # -----------------------------------------------------

    history = []

    best_validation_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    checkpoint_file = Path(checkpoint_path)
    checkpoint_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    for epoch in range(1, epochs + 1):

        train_metrics = _run_epoch(
            model=model,
            graphs=train_graphs,
            criterion=criterion,
            device=selected_device,
            optimizer=optimizer,
        )

        validation_metrics = _run_epoch(
            model=model,
            graphs=validation_graphs,
            criterion=criterion,
            device=selected_device,
            optimizer=None,
        )

        epoch_record = {
            "epoch": epoch,
            "train": train_metrics,
            "validation": validation_metrics,
        }

        history.append(epoch_record)

        print(
            f"Epoch {epoch:03d}/{epochs} | "
            f"Train Loss: {train_metrics['loss']:.4f} | "
            f"Validation Loss: {validation_metrics['loss']:.4f} | "
            f"Validation F1: {validation_metrics['f1']:.4f}"
        )

        # Select the model with the lowest validation loss.
        if validation_metrics["loss"] < best_validation_loss:

            best_validation_loss = validation_metrics["loss"]
            best_epoch = epoch
            epochs_without_improvement = 0

            best_state = deepcopy(model.state_dict())

            # Save model weights and reproducibility metadata.
            torch.save(
                {
                    "model_state_dict": best_state,
                    "input_dim": input_dim,
                    "hidden_dim": hidden_dim,
                    "output_dim": 2,
                    "dropout": dropout,
                    "num_relations": model.num_relations,
                    "edge_type_mapping": GCN.EDGE_TYPE_MAPPING,
                    "label_mapping": LABEL_MAPPING,
                    "best_epoch": best_epoch,
                    "best_validation_loss": best_validation_loss,
                    "random_state": random_state,
                },
                checkpoint_file,
            )

        else:
            epochs_without_improvement += 1

        # Stop when validation loss has stopped improving.
        if epochs_without_improvement >= patience:
            print(
                f"\nEarly stopping at epoch {epoch}. "
                f"Best epoch: {best_epoch}."
            )
            break

    # -----------------------------------------------------
    # Step 9: Restore the best validation checkpoint
    # -----------------------------------------------------

    if best_epoch == 0:
        raise RuntimeError(
            "Training did not produce a valid model checkpoint."
        )

    model.load_state_dict(best_state)
    model.eval()

    print("\nTraining completed.")
    print(f"Best epoch: {best_epoch}")
    print(
        f"Best validation loss: "
        f"{best_validation_loss:.4f}"
    )
    print(f"Checkpoint saved to: {checkpoint_file}")

    # -----------------------------------------------------
    # Step 10: Return training results
    # -----------------------------------------------------

    return {
        "model": model,
        "history": history,
        "best_epoch": best_epoch,
        "best_validation_loss": best_validation_loss,
        "checkpoint_path": str(checkpoint_file),
        "split_statistics": split_statistics,
        "test_samples_held_out": len(splits["test"]),
        "device": str(selected_device),
    }


# ---------------------------------------------------------
# Model configuration
# ---------------------------------------------------------

def load_model_config(
    config_path: str | Path = DEFAULT_MODEL_CONFIG_PATH,
) -> dict[str, Any]:
    """
    Load and validate the model configuration YAML file.

    This function validates the configuration structure and
    the settings used by train_model_from_config().
    """

    config_file = Path(config_path)

    if not config_file.is_file():
        raise FileNotFoundError(
            f"Model configuration file not found: {config_file}"
        )

    with config_file.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(
            "Model configuration must contain a YAML mapping."
        )

    required_sections = (
        "model",
        "training",
        "data",
        "checkpoint",
        "device",
    )

    for section in required_sections:
        if not isinstance(config.get(section), dict):
            raise ValueError(
                f"Missing or invalid configuration section: {section}"
            )

    model_config = config["model"]
    training_config = config["training"]
    data_config = config["data"]
    checkpoint_config = config["checkpoint"]
    device_config = config["device"]

    # -----------------------------------------------------
    # Validate model architecture
    # -----------------------------------------------------

    if model_config.get("name") != "rgcn":
        raise ValueError(
            "model.name must be 'rgcn'."
        )

    input_dim = model_config.get("input_dim")
    hidden_dim = model_config.get("hidden_dim")
    output_dim = model_config.get("output_dim")
    dropout = model_config.get("dropout")
    num_relations = model_config.get("num_relations")

    if (
        not isinstance(input_dim, int)
        or isinstance(input_dim, bool)
        or input_dim <= 0
    ):
        raise ValueError(
            "model.input_dim must be a positive integer."
        )

    if (
        not isinstance(hidden_dim, int)
        or isinstance(hidden_dim, bool)
        or hidden_dim <= 0
    ):
        raise ValueError(
            "model.hidden_dim must be a positive integer."
        )

    if output_dim != GCN.NUM_CLASSES:
        raise ValueError(
            "model.output_dim must match the number of classes."
        )

    if num_relations != GCN.NUM_RELATIONS:
        raise ValueError(
            "model.num_relations does not match the graph relation mapping."
        )

    if (
        not isinstance(dropout, (int, float))
        or isinstance(dropout, bool)
        or not 0.0 <= dropout < 1.0
    ):
        raise ValueError(
            "model.dropout must be in the range [0, 1)."
        )

    # -----------------------------------------------------
    # Validate training settings
    # -----------------------------------------------------

    for key in ("epochs", "patience", "random_state"):
        value = training_config.get(key)

        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(
                f"training.{key} must be an integer."
            )

    if training_config["epochs"] <= 0:
        raise ValueError(
            "training.epochs must be positive."
        )

    if training_config["patience"] <= 0:
        raise ValueError(
            "training.patience must be positive."
        )

    for key in ("learning_rate", "weight_decay"):
        value = training_config.get(key)

        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
        ):
            raise ValueError(
                f"training.{key} must be numeric."
            )

    if training_config["learning_rate"] <= 0:
        raise ValueError(
            "training.learning_rate must be positive."
        )

    if training_config["weight_decay"] < 0:
        raise ValueError(
            "training.weight_decay cannot be negative."
        )

    # -----------------------------------------------------
    # Validate data paths
    # -----------------------------------------------------

    for key in ("events_path", "manifest_path"):
        value = data_config.get(key)

        if not isinstance(value, str) or not value:
            raise ValueError(
                f"data.{key} must be a non-empty path."
            )

    # -----------------------------------------------------
    # Validate checkpoint path
    # -----------------------------------------------------

    checkpoint_path = checkpoint_config.get("save_path")

    if not isinstance(checkpoint_path, str) or not checkpoint_path:
        raise ValueError(
            "checkpoint.save_path must be a non-empty path."
        )

    # -----------------------------------------------------
    # Validate device
    # -----------------------------------------------------

    device_name = device_config.get("name", "auto")

    if device_name not in ("auto", "cpu", "cuda"):
        raise ValueError(
            "device.name must be 'auto', 'cpu', or 'cuda'."
        )

    return config


def train_model_from_config(
    config_path: str | Path = DEFAULT_MODEL_CONFIG_PATH,
) -> dict[str, Any]:
    """
    Load model_config.yaml and run training using its settings.

    The configured input dimension is checked against the
    actual feature encoder output before training proceeds.
    """

    config = load_model_config(config_path)

    model_config = config["model"]
    training_config = config["training"]
    data_config = config["data"]
    checkpoint_config = config["checkpoint"]
    device_config = config["device"]

    device_name = device_config.get("name", "auto")

    if device_name == "auto":
        selected_device = None
    else:
        selected_device = device_name

    return train_model(
        events_path=data_config["events_path"],
        manifest_path=data_config["manifest_path"],
        checkpoint_path=checkpoint_config["save_path"],
        epochs=training_config["epochs"],
        learning_rate=training_config["learning_rate"],
        weight_decay=training_config["weight_decay"],
        hidden_dim=model_config["hidden_dim"],
        dropout=model_config["dropout"],
        patience=training_config["patience"],
        random_state=training_config["random_state"],
        device=selected_device,
        expected_input_dim=model_config["input_dim"],
    )


# ---------------------------------------------------------
# Public exports
# ---------------------------------------------------------

__all__ = [
    "set_seed",
    "load_model_config",
    "train_model",
    "train_model_from_config",
]
