"""Configuration loading, project paths, and deterministic seeding utilities."""

from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = PROJECT_ROOT / "configs"
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
SCENARIOS_DIR = PROJECT_ROOT / "scenarios"
LOGS_DIR = PROJECT_ROOT / "logs"
DOCS_DIR = PROJECT_ROOT / "docs"
DELIVERABLES_DIR = PROJECT_ROOT / "deliverables"


def ensure_directories() -> None:
    """Ensure all required runtime, data, model, and log directories exist."""
    dirs = [
        CONFIGS_DIR,
        DATA_DIR / "raw" / "synthetic",
        DATA_DIR / "raw" / "public",
        DATA_DIR / "interim",
        DATA_DIR / "annotations",
        DATA_DIR / "processed",
        DATA_DIR / "splits",
        DATA_DIR / "rag_documents",
        DATA_DIR / "manifests",
        DATA_DIR / "reports",
        MODELS_DIR / "encoders",
        MODELS_DIR / "checkpoints" / "baselines",
        SCENARIOS_DIR / "direct_injection",
        SCENARIOS_DIR / "rag_injection",
        SCENARIOS_DIR / "tool_abuse",
        SCENARIOS_DIR / "ambiguous",
        SCENARIOS_DIR / "harmless",
        SCENARIOS_DIR / "custom",
        LOGS_DIR,
        DOCS_DIR,
        DELIVERABLES_DIR,
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)


def load_yaml_config(filename: str, root: Optional[Path] = None) -> Dict[str, Any]:
    """Load a YAML configuration file from configs/."""
    base = root or CONFIGS_DIR
    path = base / filename if not Path(filename).is_absolute() else Path(filename)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


def load_all_configs(root: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    """Load policy, risk_scoring, tools, training, and datasets configurations."""
    return {
        "policy": load_yaml_config("policy.yaml", root),
        "risk_scoring": load_yaml_config("risk_scoring.yaml", root),
        "tools": load_yaml_config("tools.yaml", root),
        "training": load_yaml_config("training.yaml", root),
        "datasets": load_yaml_config("datasets.yaml", root),
    }


def set_deterministic_seed(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch (if available)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def sha256_text(text: str) -> str:
    """Compute SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def dump_json(data: Any, path: Path, indent: int = 2) -> None:
    """Atomically write JSON data with UTF-8 encoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)
