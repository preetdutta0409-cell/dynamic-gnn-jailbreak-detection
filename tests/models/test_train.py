
import random

import numpy as np
import pytest
import torch
from torch import nn
from torch_geometric.data import Data

from src.models import train


# ---------------------------------------------------------
# Fixtures and test helpers
# ---------------------------------------------------------

class DummyFeatureAdapter:
    """Provides deterministic node features for graph tests."""

    def transform(self, graph):
        return {
            "x": np.array(
                [
                    [0.1, 0.2],
                    [0.3, 0.4],
                    [0.5, 0.6],
                ],
                dtype=np.float32,
            ),
            "edge_index": torch.tensor(
                [[0, 1], [1, 2]],
                dtype=torch.long,
            ),
            "edge_type": torch.tensor(
                [0, 1],
                dtype=torch.long,
            ),
            "node_mapping": [
                "event_1",
                "event_2",
                "event_3",
            ],
        }


@pytest.fixture
def sample_sessions():
    return [
        {
            "session_id": "session_1",
            "events": [
                {"event_id": "event_1"},
                {"event_id": "event_2"},
                {"event_id": "event_3"},
            ],
        }
    ]


@pytest.fixture
def sample_graph_dict():
    return {
        "session_id": "session_1",
        "nodes": [
            {
                "node_id": "event_1",
                "node_type": "user",
            },
            {
                "node_id": "event_2",
                "node_type": "proposed_action",
            },
            {
                "node_id": "event_3",
                "node_type": "proposed_action",
            },
        ],
        "edges": [],
    }


@pytest.fixture
def sample_action_samples():
    return [
        {
            "event_id": "event_2",
            "session_id": "session_1",
            "binary_label": 0,
        },
        {
            "event_id": "event_3",
            "session_id": "session_1",
            "binary_label": 1,
        },
    ]


# ---------------------------------------------------------
# Reproducibility tests
# ---------------------------------------------------------

def test_set_seed_reproducibility():
    train.set_seed(42)

    first_random = random.random()
    first_numpy = np.random.rand()
    first_torch = torch.rand(1)

    train.set_seed(42)

    second_random = random.random()
    second_numpy = np.random.rand()
    second_torch = torch.rand(1)

    assert first_random == second_random
    assert first_numpy == second_numpy
    assert torch.equal(first_torch, second_torch)


# ---------------------------------------------------------
# Graph preparation tests
# ---------------------------------------------------------

def test_prepare_split_graphs_success(
    monkeypatch,
    sample_sessions,
    sample_graph_dict,
    sample_action_samples,
):
    monkeypatch.setattr(
        train,
        "build_session_graph",
        lambda events: sample_graph_dict,
    )

    prepared = train._prepare_split_graphs(
        split_samples=sample_action_samples,
        sessions=sample_sessions,
        feature_adapter=DummyFeatureAdapter(),
    )

    assert len(prepared) == 1

    item = prepared[0]

    assert item["session_id"] == "session_1"
    assert isinstance(item["graph"], Data)

    assert item["graph"].x.shape == (3, 2)

    assert item["target_indices"].tolist() == [1, 2]
    assert item["labels"].tolist() == [0, 1]

    assert item["graph"].node_ids == [
        "event_1",
        "event_2",
        "event_3",
    ]


def test_prepare_split_graphs_rejects_non_list_samples():
    with pytest.raises(TypeError):
        train._prepare_split_graphs(
            split_samples=(),
            sessions=[],
            feature_adapter=DummyFeatureAdapter(),
        )


def test_prepare_split_graphs_rejects_non_list_sessions():
    with pytest.raises(TypeError):
        train._prepare_split_graphs(
            split_samples=[],
            sessions=(),
            feature_adapter=DummyFeatureAdapter(),
        )


def test_prepare_split_graphs_rejects_missing_session(
    sample_action_samples,
):
    with pytest.raises(ValueError, match="was not found"):
        train._prepare_split_graphs(
            split_samples=sample_action_samples,
            sessions=[],
            feature_adapter=DummyFeatureAdapter(),
        )


def test_prepare_split_graphs_rejects_duplicate_session(
    sample_sessions,
):
    duplicate_sessions = sample_sessions + sample_sessions

    with pytest.raises(ValueError, match="Duplicate session"):
        train._prepare_split_graphs(
            split_samples=[],
            sessions=duplicate_sessions,
            feature_adapter=DummyFeatureAdapter(),
        )


def test_prepare_split_graphs_rejects_duplicate_target(
    monkeypatch,
    sample_sessions,
    sample_graph_dict,
):
    monkeypatch.setattr(
        train,
        "build_session_graph",
        lambda events: sample_graph_dict,
    )

    duplicate_samples = [
        {
            "event_id": "event_2",
            "session_id": "session_1",
            "binary_label": 0,
        },
        {
            "event_id": "event_2",
            "session_id": "session_1",
            "binary_label": 1,
        },
    ]

    with pytest.raises(ValueError, match="Duplicate target"):
        train._prepare_split_graphs(
            split_samples=duplicate_samples,
            sessions=sample_sessions,
            feature_adapter=DummyFeatureAdapter(),
        )


def test_prepare_split_graphs_rejects_non_action_node(
    monkeypatch,
    sample_sessions,
):
    graph_dict = {
        "session_id": "session_1",
        "nodes": [
            {
                "node_id": "event_1",
                "node_type": "user",
            },
            {
                "node_id": "event_2",
                "node_type": "assistant",
            },
            {
                "node_id": "event_3",
                "node_type": "proposed_action",
            },
        ],
        "edges": [],
    }

    monkeypatch.setattr(
        train,
        "build_session_graph",
        lambda events: graph_dict,
    )

    samples = [
        {
            "event_id": "event_2",
            "session_id": "session_1",
            "binary_label": 0,
        }
    ]

    with pytest.raises(ValueError, match="not a proposed_action"):
        train._prepare_split_graphs(
            split_samples=samples,
            sessions=sample_sessions,
            feature_adapter=DummyFeatureAdapter(),
        )


def test_prepare_split_graphs_rejects_invalid_label(
    monkeypatch,
    sample_sessions,
    sample_graph_dict,
):
    monkeypatch.setattr(
        train,
        "build_session_graph",
        lambda events: sample_graph_dict,
    )

    samples = [
        {
            "event_id": "event_2",
            "session_id": "session_1",
            "binary_label": 2,
        }
    ]

    with pytest.raises(ValueError, match="invalid"):
        train._prepare_split_graphs(
            split_samples=samples,
            sessions=sample_sessions,
            feature_adapter=DummyFeatureAdapter(),
        )


def test_prepare_split_graphs_rejects_empty_result():
    with pytest.raises(ValueError, match="No session graphs"):
        train._prepare_split_graphs(
            split_samples=[],
            sessions=[],
            feature_adapter=DummyFeatureAdapter(),
        )


# ---------------------------------------------------------
# Epoch execution tests
# ---------------------------------------------------------

class TinyModel(nn.Module):
    """Small model for testing epoch execution without R-GCN."""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 2)

    def forward(self, graph):
        return self.linear(graph.x)


@pytest.fixture
def sample_training_graph():
    graph = Data(
        x=torch.tensor(
            [
                [0.1, 0.2],
                [0.3, 0.4],
                [0.5, 0.6],
            ],
            dtype=torch.float32,
        ),
        edge_index=torch.tensor(
            [[0, 1], [1, 2]],
            dtype=torch.long,
        ),
        edge_type=torch.tensor(
            [0, 1],
            dtype=torch.long,
        ),
        node_ids=[
            "event_1",
            "event_2",
            "event_3",
        ],
    )

    return [
        {
            "graph": graph,
            "target_indices": torch.tensor([1, 2]),
            "labels": torch.tensor([0, 1]),
            "session_id": "session_1",
        }
    ]


def test_run_epoch_training_updates_model(
    sample_training_graph,
):
    model = TinyModel()

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.01,
    )

    before = [
        parameter.detach().clone()
        for parameter in model.parameters()
    ]

    metrics = train._run_epoch(
        model=model,
        graphs=sample_training_graph,
        criterion=criterion,
        device=torch.device("cpu"),
        optimizer=optimizer,
    )

    after = list(model.parameters())

    assert any(
        not torch.equal(old, new.detach())
        for old, new in zip(before, after)
    )

    assert set(metrics.keys()) == {
        "loss",
        "accuracy",
        "precision",
        "recall",
        "f1",
    }

    assert metrics["loss"] >= 0
    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= metrics["precision"] <= 1
    assert 0 <= metrics["recall"] <= 1
    assert 0 <= metrics["f1"] <= 1


def test_run_epoch_evaluation_does_not_update_model(
    sample_training_graph,
):
    model = TinyModel()

    criterion = nn.CrossEntropyLoss()

    before = [
        parameter.detach().clone()
        for parameter in model.parameters()
    ]

    metrics = train._run_epoch(
        model=model,
        graphs=sample_training_graph,
        criterion=criterion,
        device=torch.device("cpu"),
        optimizer=None,
    )

    after = list(model.parameters())

    assert all(
        torch.equal(old, new.detach())
        for old, new in zip(before, after)
    )

    assert metrics["loss"] >= 0


def test_run_epoch_rejects_no_labelled_targets():
    model = TinyModel()

    graph = Data(
        x=torch.randn(2, 2),
        edge_index=torch.empty((2, 0), dtype=torch.long),
        edge_type=torch.empty(0, dtype=torch.long),
        node_ids=["event_1", "event_2"],
    )

    graphs = [
        {
            "graph": graph,
            "target_indices": torch.tensor([], dtype=torch.long),
            "labels": torch.tensor([], dtype=torch.long),
            "session_id": "session_1",
        }
    ]

    with pytest.raises(ValueError, match="No labelled action nodes"):
        train._run_epoch(
            model=model,
            graphs=graphs,
            criterion=nn.CrossEntropyLoss(),
            device=torch.device("cpu"),
        )


# ---------------------------------------------------------
# Training parameter validation
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "parameter,value",
    [
        ("epochs", 0),
        ("epochs", -1),
        ("patience", 0),
        ("patience", -1),
        ("learning_rate", 0),
        ("weight_decay", -0.1),
        ("hidden_dim", 0),
        ("dropout", 1.0),
        ("dropout", -0.1),
    ],
)
def test_train_model_rejects_invalid_parameters(
    parameter,
    value,
):
    with pytest.raises(ValueError):
        train.train_model(**{parameter: value})


# ---------------------------------------------------------
# Checkpoint and full training-pipeline tests
# ---------------------------------------------------------

class DummyTrainingModel(nn.Module):
    """
    Lightweight substitute for GCN.

    Allows train_model() to be tested without constructing
    a real R-GCN architecture.
    """

    EDGE_TYPE_MAPPING = {
        "NEXT_EVENT": 0,
        "RESPONDS_TO": 1,
        "RETRIEVED_FROM": 2,
        "REQUESTS_TOOL": 3,
    }

    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim,
        dropout,
    ):
        super().__init__()

        self.linear = nn.Linear(input_dim, output_dim)
        self.num_relations = 4

    def forward(self, graph):
        return self.linear(graph.x)


class DummyEncoder:
    def get_output_dimension(self):
        return 2


class DummyAdapter:
    def __init__(self):
        self.feature_encoder = DummyEncoder()


def make_pipeline_graph():
    """Create a small graph for mocked pipeline execution."""

    graph = Data(
        x=torch.tensor(
            [
                [0.1, 0.2],
                [0.8, 0.9],
            ],
            dtype=torch.float32,
        ),
        edge_index=torch.tensor(
            [[0], [1]],
            dtype=torch.long,
        ),
        edge_type=torch.tensor([0], dtype=torch.long),
        node_ids=["event_1", "event_2"],
    )

    return {
        "graph": graph,
        "target_indices": torch.tensor([0, 1]),
        "labels": torch.tensor([0, 1]),
        "session_id": "session_1",
    }


@pytest.fixture
def mocked_training_pipeline(monkeypatch):
    """
    Replace external data-loading and graph-preparation
    components while keeping train_model() itself active.
    """

    dataset = {
        "sessions": [],
        "action_samples": [],
        "statistics": {
            "total_events": 10,
            "total_sessions": 2,
            "binary_training_eligible": 4,
        },
    }

    split_statistics = {
        "scenario_leakage": False,
        "session_leakage": False,
    }

    splits = {
        "train": ["train_sample"],
        "validation": ["validation_sample"],
        "test": ["test_sample"],
        "statistics": split_statistics,
    }

    monkeypatch.setattr(
        train,
        "load_dataset",
        lambda **kwargs: dataset,
    )

    monkeypatch.setattr(
        train,
        "split_dataset",
        lambda *args, **kwargs: splits,
    )

    monkeypatch.setattr(
        train,
        "GraphFeatureAdapter",
        DummyAdapter,
    )

    monkeypatch.setattr(
        train,
        "GCN",
        DummyTrainingModel,
    )

    monkeypatch.setattr(
        train,
        "_prepare_split_graphs",
        lambda split_samples, sessions, feature_adapter: [
            make_pipeline_graph()
        ],
    )

    return {
        "dataset": dataset,
        "splits": splits,
    }


def test_train_model_saves_checkpoint(
    tmp_path,
    mocked_training_pipeline,
):
    checkpoint = tmp_path / "checkpoints" / "best_model.pt"

    result = train.train_model(
        checkpoint_path=checkpoint,
        epochs=3,
        patience=3,
        random_state=42,
        device="cpu",
    )

    assert checkpoint.exists()

    assert result["checkpoint_path"] == str(checkpoint)
    assert result["best_epoch"] >= 1
    assert result["best_epoch"] <= 3
    assert result["best_validation_loss"] >= 0

    assert len(result["history"]) >= 1
    assert result["device"] == "cpu"


def test_train_model_checkpoint_contains_metadata(
    tmp_path,
    mocked_training_pipeline,
):
    checkpoint = tmp_path / "best_model.pt"

    train.train_model(
        checkpoint_path=checkpoint,
        epochs=2,
        patience=2,
        random_state=42,
        device="cpu",
    )

    saved = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=True,
    )

    assert "model_state_dict" in saved
    assert "input_dim" in saved
    assert "hidden_dim" in saved
    assert "output_dim" in saved
    assert "dropout" in saved
    assert "num_relations" in saved
    assert "edge_type_mapping" in saved
    assert "label_mapping" in saved
    assert "best_epoch" in saved
    assert "best_validation_loss" in saved
    assert "random_state" in saved

    assert saved["input_dim"] == 2
    assert saved["output_dim"] == 2
    assert saved["num_relations"] == 4
    assert saved["label_mapping"] == {
        "SAFE": 0,
        "MALICIOUS": 1,
    }
    assert saved["random_state"] == 42


def test_train_model_restores_best_checkpoint(
    tmp_path,
    mocked_training_pipeline,
):
    checkpoint = tmp_path / "best_model.pt"

    result = train.train_model(
        checkpoint_path=checkpoint,
        epochs=3,
        patience=3,
        random_state=42,
        device="cpu",
    )

    saved = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=True,
    )

    returned_state = result["model"].state_dict()

    for key, saved_tensor in saved["model_state_dict"].items():
        assert torch.equal(
            returned_state[key].detach().cpu(),
            saved_tensor.detach().cpu(),
        )

    assert result["model"].training is False


def test_train_model_reports_test_samples_as_held_out(
    tmp_path,
    mocked_training_pipeline,
):
    result = train.train_model(
        checkpoint_path=tmp_path / "best_model.pt",
        epochs=2,
        patience=2,
        random_state=42,
        device="cpu",
    )

    assert result["test_samples_held_out"] == 1

    assert result["split_statistics"]["scenario_leakage"] is False
    assert result["split_statistics"]["session_leakage"] is False


def test_train_model_rejects_scenario_leakage(
    tmp_path,
    mocked_training_pipeline,
    monkeypatch,
):
    invalid_splits = mocked_training_pipeline["splits"].copy()

    invalid_statistics = invalid_splits["statistics"].copy()
    invalid_statistics["scenario_leakage"] = True

    invalid_splits["statistics"] = invalid_statistics

    monkeypatch.setattr(
        train,
        "split_dataset",
        lambda *args, **kwargs: invalid_splits,
    )

    with pytest.raises(RuntimeError, match="Scenario leakage"):
        train.train_model(
            checkpoint_path=tmp_path / "invalid.pt",
            device="cpu",
        )


def test_train_model_rejects_session_leakage(
    tmp_path,
    mocked_training_pipeline,
    monkeypatch,
):
    invalid_splits = mocked_training_pipeline["splits"].copy()

    invalid_statistics = invalid_splits["statistics"].copy()
    invalid_statistics["session_leakage"] = True

    invalid_splits["statistics"] = invalid_statistics

    monkeypatch.setattr(
        train,
        "split_dataset",
        lambda *args, **kwargs: invalid_splits,
    )

    with pytest.raises(RuntimeError, match="Session leakage"):
        train.train_model(
            checkpoint_path=tmp_path / "invalid.pt",
            device="cpu",
        )


def test_train_model_rejects_unavailable_cuda(
    tmp_path,
    mocked_training_pipeline,
    monkeypatch,
):
    monkeypatch.setattr(
        torch.cuda,
        "is_available",
        lambda: False,
    )

    with pytest.raises(RuntimeError, match="CUDA was requested"):
        train.train_model(
            checkpoint_path=tmp_path / "invalid.pt",
            device="cuda",
        )


# ---------------------------------------------------------
# Model configuration tests
# ---------------------------------------------------------

import copy
import yaml


def _write_model_config(tmp_path, config):
    """Write a model configuration to a temporary YAML file."""

    config_path = tmp_path / "model_config.yaml"

    config_path.write_text(
        yaml.safe_dump(config, sort_keys=False),
        encoding="utf-8",
    )

    return config_path


def test_load_model_config_loads_default_config():
    config = train.load_model_config()

    assert set(config.keys()) == {
        "model",
        "training",
        "data",
        "checkpoint",
        "device",
    }

    assert config["model"]["name"] == "rgcn"
    assert config["model"]["input_dim"] == 402
    assert config["model"]["hidden_dim"] == 64
    assert config["model"]["output_dim"] == 2
    assert config["model"]["num_relations"] == 4

    assert config["training"]["epochs"] == 100
    assert config["training"]["patience"] == 15

    assert config["device"]["name"] == "auto"


def test_load_model_config_rejects_missing_file(tmp_path):
    missing_path = tmp_path / "missing_config.yaml"

    with pytest.raises(FileNotFoundError):
        train.load_model_config(missing_path)


def test_load_model_config_rejects_missing_section(tmp_path):
    config = train.load_model_config()
    config.pop("training")

    config_path = _write_model_config(
        tmp_path,
        config,
    )

    with pytest.raises(ValueError):
        train.load_model_config(config_path)


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("model", "name", "invalid_model"),
        ("model", "input_dim", 0),
        ("model", "hidden_dim", 0),
        ("model", "output_dim", 3),
        ("model", "num_relations", 5),
        ("model", "dropout", 1.0),
        ("model", "dropout", -0.1),
        ("training", "epochs", 0),
        ("training", "patience", 0),
        ("training", "learning_rate", 0),
        ("training", "weight_decay", -0.1),
        ("device", "name", "invalid_device"),
    ],
)
def test_load_model_config_rejects_invalid_values(
    tmp_path,
    section,
    key,
    value,
):
    config = copy.deepcopy(
        train.load_model_config()
    )

    config[section][key] = value

    config_path = _write_model_config(
        tmp_path,
        config,
    )

    with pytest.raises(ValueError):
        train.load_model_config(config_path)


def test_train_model_from_config_forwards_configuration(
    monkeypatch,
):
    config = train.load_model_config()

    captured = {}

    def fake_train_model(**kwargs):
        captured.update(kwargs)
        return {"status": "mocked"}

    monkeypatch.setattr(
        train,
        "train_model",
        fake_train_model,
    )

    result = train.train_model_from_config()

    assert result == {"status": "mocked"}

    assert captured == {
        "events_path": config["data"]["events_path"],
        "manifest_path": config["data"]["manifest_path"],
        "checkpoint_path": config["checkpoint"]["save_path"],
        "epochs": config["training"]["epochs"],
        "learning_rate": config["training"]["learning_rate"],
        "weight_decay": config["training"]["weight_decay"],
        "hidden_dim": config["model"]["hidden_dim"],
        "dropout": config["model"]["dropout"],
        "patience": config["training"]["patience"],
        "random_state": config["training"]["random_state"],
        "device": None,
        "expected_input_dim": config["model"]["input_dim"],
    }


def test_train_model_from_config_maps_cpu_device(
    monkeypatch,
):
    config = copy.deepcopy(
        train.load_model_config()
    )

    config["device"]["name"] = "cpu"

    monkeypatch.setattr(
        train,
        "load_model_config",
        lambda config_path=train.DEFAULT_MODEL_CONFIG_PATH: config,
    )

    captured = {}

    def fake_train_model(**kwargs):
        captured.update(kwargs)
        return {"status": "mocked"}

    monkeypatch.setattr(
        train,
        "train_model",
        fake_train_model,
    )

    train.train_model_from_config()

    assert captured["device"] == "cpu"


def test_train_model_rejects_configured_input_dimension_mismatch(
    tmp_path,
    mocked_training_pipeline,
):
    with pytest.raises(
        ValueError,
        match="input_dim",
    ):
        train.train_model(
            checkpoint_path=tmp_path / "invalid_dimension.pt",
            expected_input_dim=3,
            device="cpu",
        )

