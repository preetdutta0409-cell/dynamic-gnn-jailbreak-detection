
"""
Tests for src.utils.model_utils.

Test device selection and R-GCN checkpoint loading.
"""

import pytest
import torch

from torch_geometric.data import Data

from src.models.gcn_model import GCN
from src.utils.model_utils import (
    LABEL_MAPPING,
    EDGE_TYPE_MAPPING,
    select_device,
    load_rgcn_checkpoint,
)


# ---------------------------------------------------------
# Checkpoint fixture
# ---------------------------------------------------------

@pytest.fixture
def checkpoint_data():
    """Create a valid checkpoint matching train.py."""

    input_dim = 402
    hidden_dim = 16
    output_dim = 2
    dropout = 0.3
    num_relations = GCN.NUM_RELATIONS

    model = GCN(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        output_dim=output_dim,
        dropout=dropout,
        num_relations=num_relations,
    )

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "input_dim": input_dim,
        "hidden_dim": hidden_dim,
        "output_dim": output_dim,
        "dropout": dropout,
        "num_relations": num_relations,
        "edge_type_mapping": GCN.EDGE_TYPE_MAPPING,
        "label_mapping": {
            "SAFE": GCN.SAFE,
            "MALICIOUS": GCN.MALICIOUS,
        },
        "best_epoch": 3,
        "best_validation_loss": 0.45,
        "random_state": 42,
    }

    return checkpoint


@pytest.fixture
def saved_checkpoint(tmp_path, checkpoint_data):
    """Save a valid checkpoint to a temporary file."""

    checkpoint_path = tmp_path / "test_rgcn.pt"

    torch.save(
        checkpoint_data,
        checkpoint_path,
    )

    return checkpoint_path


# ---------------------------------------------------------
# Device selection tests
# ---------------------------------------------------------

def test_select_device_cpu():
    """Explicit CPU selection should return CPU."""

    device = select_device("cpu")

    assert isinstance(device, torch.device)
    assert device.type == "cpu"


def test_select_device_automatic():
    """Automatic selection should return an available device."""

    device = select_device()

    assert isinstance(device, torch.device)

    if torch.cuda.is_available():
        assert device.type == "cuda"
    else:
        assert device.type == "cpu"


def test_select_device_rejects_unsupported_device():
    """Unsupported device types should raise ValueError."""

    with pytest.raises(ValueError):
        select_device("mps")


def test_select_device_unavailable_cuda():
    """Requesting CUDA without CUDA support should fail."""

    if torch.cuda.is_available():
        pytest.skip("CUDA is available on this system.")

    with pytest.raises(RuntimeError):
        select_device("cuda")


# ---------------------------------------------------------
# Checkpoint loading tests
# ---------------------------------------------------------

def test_load_rgcn_checkpoint_success(saved_checkpoint):
    """A valid checkpoint should load successfully."""

    model = load_rgcn_checkpoint(
        saved_checkpoint,
        device="cpu",
    )

    assert isinstance(model, GCN)
    assert model.training is False
    assert model.input_dim == 402
    assert model.hidden_dim == 16
    assert model.output_dim == 2
    assert model.num_relations == GCN.NUM_RELATIONS


def test_load_rgcn_checkpoint_missing_file(tmp_path):
    """A missing checkpoint should raise FileNotFoundError."""

    missing_path = tmp_path / "missing.pt"

    with pytest.raises(FileNotFoundError):
        load_rgcn_checkpoint(
            missing_path,
            device="cpu",
        )


def test_load_rgcn_checkpoint_invalid_format(tmp_path):
    """A checkpoint that is not a dictionary should fail."""

    checkpoint_path = tmp_path / "invalid.pt"

    torch.save(
        ["not", "a", "checkpoint"],
        checkpoint_path,
    )

    with pytest.raises(ValueError):
        load_rgcn_checkpoint(
            checkpoint_path,
            device="cpu",
        )


def test_load_rgcn_checkpoint_missing_metadata(
    tmp_path,
    checkpoint_data,
):
    """Missing required metadata should be rejected."""

    checkpoint = dict(checkpoint_data)

    checkpoint.pop("input_dim")

    checkpoint_path = tmp_path / "missing_metadata.pt"

    torch.save(
        checkpoint,
        checkpoint_path,
    )

    with pytest.raises(ValueError):
        load_rgcn_checkpoint(
            checkpoint_path,
            device="cpu",
        )


def test_load_rgcn_checkpoint_invalid_label_mapping(
    tmp_path,
    checkpoint_data,
):
    """Incorrect label mapping should be rejected."""

    checkpoint = dict(checkpoint_data)

    checkpoint["label_mapping"] = {
        "SAFE": 1,
        "MALICIOUS": 0,
    }

    checkpoint_path = tmp_path / "wrong_labels.pt"

    torch.save(
        checkpoint,
        checkpoint_path,
    )

    with pytest.raises(ValueError):
        load_rgcn_checkpoint(
            checkpoint_path,
            device="cpu",
        )


# ---------------------------------------------------------
# Loaded model inference test
# ---------------------------------------------------------

def test_loaded_model_output_shape(saved_checkpoint):
    """Loaded model should return two logits per node."""

    model = load_rgcn_checkpoint(
        saved_checkpoint,
        device="cpu",
    )

    graph = Data(
        x=torch.randn(3, 402),
        edge_index=torch.tensor(
            [
                [0, 1],
                [1, 2],
            ],
            dtype=torch.long,
        ),
        edge_type=torch.tensor(
            [0, 0],
            dtype=torch.long,
        ),
        node_ids=[
            "event_1",
            "event_2",
            "event_3",
        ],
    )

    with torch.no_grad():
        logits = model(graph)

    assert logits.shape == (3, 2)
    assert torch.isfinite(logits).all()
