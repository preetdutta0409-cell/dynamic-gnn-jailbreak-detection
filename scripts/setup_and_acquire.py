"""Explicit setup script to cache pretrained semantic encoder and acquire public research datasets."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.acquisition import DatasetAcquisitionManager
from src.features.semantic_encoder import SemanticFeatureEncoder
from src.utils.config import PROJECT_ROOT, ensure_directories, load_yaml_config


def main() -> None:
    ensure_directories()
    train_cfg = load_yaml_config("training.yaml")
    enc_cfg = train_cfg.get("encoder", {})
    model_name = str(enc_cfg.get("preferred_model", "sentence-transformers/all-MiniLM-L6-v2"))
    cache_dir = PROJECT_ROOT / str(enc_cfg.get("local_cache_dir", "models/encoders/all-MiniLM-L6-v2"))

    print(f"[1/2] Caching pretrained semantic encoder '{model_name}' -> {cache_dir}")
    encoder = SemanticFeatureEncoder(
        model_name=model_name,
        cache_dir=cache_dir,
        embedding_dim=int(enc_cfg.get("embedding_dim", 384)),
        allow_download=True,
    )
    print(f"      Encoder Status: mode={encoder.status.mode}, loaded={encoder.status.loaded}, reason={encoder.status.reason}")

    print("[2/2] Running reproducible public dataset acquisition...")
    mgr = DatasetAcquisitionManager()
    rep = mgr.acquire_all(dry_run=False)
    for src_id, info in rep.get("sources", {}).items():
        print(f"      - {src_id}: status={info.get('status')} (files={len(info.get('files', []))})")


if __name__ == "__main__":
    main()
