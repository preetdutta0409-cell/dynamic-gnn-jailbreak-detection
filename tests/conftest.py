"""Shared fast fixtures for pytest suite (runs offline without network dependencies)."""

from __future__ import annotations

import os
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features.semantic_encoder import SemanticFeatureEncoder
from src.utils.config import load_all_configs


@pytest.fixture(scope="session")
def all_configs():
    os.environ["DGNN_DISABLE_OLLAMA"] = "1"
    return load_all_configs()


@pytest.fixture(scope="session")
def shared_encoder():
    """Use cached pretrained encoder if present locally; otherwise deterministic fallback."""
    return SemanticFeatureEncoder(allow_download=False)


@pytest.fixture(scope="session")
def fallback_encoder():
    """Explicitly test fallback encoder mode."""
    return SemanticFeatureEncoder(allow_download=False, force_fallback=True)
