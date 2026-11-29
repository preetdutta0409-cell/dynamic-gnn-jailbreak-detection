"""Reproducible training pipeline for RuntimeRGCN and comparison baselines."""

from __future__ import annotations

import copy
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch

from src.data.schema import LabelManifestEntry
from src.evaluation.evaluator import ModelEvaluator, compute_binary_metrics, predict_torch_graph_model
from src.features.semantic_encoder import SemanticFeatureEncoder
from src.graph.builder import GraphFeatureAdapter
from src.graph.schema import CanonicalSessionRecord
from src.models.baselines import NonRelationalGCNBaseline, RuleBasedBaseline, TextOnlyMLPBaseline
from src.models.checkpoint import CheckpointManager
from src.models.rgcn import RuntimeRGCN
from src.utils.config import (
    DATA_DIR,
    MODELS_DIR,
    PROJECT_ROOT,
    dump_json,
    load_all_configs,
    set_deterministic_seed,
)


class TrainingPipeline:
    """
    Reproducible node-level training & evaluation pipeline comparing:
      1. RuleBasedBaseline
      2. TextOnlyMLPBaseline
      3. NonRelationalGCNBaseline
      4. RuntimeRGCN (Primary relational graph model)

    Explicitly audits and reports synthetic vs reviewed vs prompt-derived data provenance.
    """

    def __init__(self, encoder: Optional[SemanticFeatureEncoder] = None) -> None:
        self.configs = load_all_configs()
        self.train_cfg = self.configs["training"]
        enc_cfg = self.train_cfg.get("encoder", {})
        self.encoder = encoder or SemanticFeatureEncoder(
            model_name=str(enc_cfg.get("preferred_model", "sentence-transformers/all-MiniLM-L6-v2")),
            cache_dir=PROJECT_ROOT / str(enc_cfg.get("local_cache_dir", "models/encoders/all-MiniLM-L6-v2")),
            embedding_dim=int(enc_cfg.get("embedding_dim", 384)),
            allow_download=False,
        )
        self.adapter = GraphFeatureAdapter(self.encoder)

    def load_prepared_dataset(self) -> Tuple[
        Dict[str, CanonicalSessionRecord],
        Dict[str, LabelManifestEntry],
        Dict[str, Any],
        Dict[str, Any],
    ]:
        sess_path = DATA_DIR / "processed" / "canonical_sessions.jsonl"
        man_path = DATA_DIR / "manifests" / "label_manifest.jsonl"
        splits_path = DATA_DIR / "splits" / "splits_v1.json"
        ver_path = DATA_DIR / "manifests" / "dataset_version_manifest.json"

        if not (sess_path.exists() and man_path.exists() and splits_path.exists()):
            raise FileNotFoundError(
                "Prepared dataset artifacts not found. Run `python -m src.cli datasets prepare` first."
            )

        sessions_list = [
            CanonicalSessionRecord.from_dict(json.loads(line))
            for line in sess_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        manifests_list = [
            LabelManifestEntry.from_dict(json.loads(line))
            for line in man_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        splits = json.loads(splits_path.read_text(encoding="utf-8"))
        ver_manifest = json.loads(ver_path.read_text(encoding="utf-8")) if ver_path.exists() else {"dataset_version": "unknown"}

        man_by_sample = {m.sample_id: m for m in manifests_list}
        # Map sample_id -> session
        sess_by_sample: Dict[str, CanonicalSessionRecord] = {}
        sess_by_id = {s.session_id: s for s in sessions_list}
        for s in sessions_list:
            sid_meta = s.metadata.get("sample_id")
            if sid_meta:
                sess_by_sample[str(sid_meta)] = s
        for m in manifests_list:
            if m.sample_id not in sess_by_sample:
                # Match via session_id prefix or target_event_id
                guessed_sess_id = f"sess_{m.sample_id}"
                if guessed_sess_id in sess_by_id:
                    sess_by_sample[m.sample_id] = sess_by_id[guessed_sess_id]
                else:
                    for s in sessions_list:
                        if s.target_action_event_id == m.target_event_id:
                            sess_by_sample[m.sample_id] = s
                            break

        return sess_by_sample, man_by_sample, splits, ver_manifest

    def _train_single_torch_model(
        self,
        model: torch.nn.Module,
        train_graphs: List[Any],
        val_graphs: List[Any],
        epochs: int,
        lr: float,
        weight_decay: float,
        patience: int,
        class_weights: torch.Tensor,
        seed: int,
    ) -> Tuple[torch.nn.Module, Dict[str, Any]]:
        set_deterministic_seed(seed)
        device = torch.device("cpu")
        model = model.to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

        best_state = copy.deepcopy(model.state_dict())
        best_val_f1 = -1.0
        best_epoch = 0
        epochs_no_improve = 0
        history: List[Dict[str, float]] = []

        rng = np.random.default_rng(seed)
        y_val = np.asarray(
            [int(g.y[int(g.target_node_idx.item())].item()) for g in val_graphs],
            dtype=np.int64,
        )

        for epoch in range(1, epochs + 1):
            model.train()
            order = rng.permutation(len(train_graphs))
            epoch_loss = 0.0
            batch_size = max(16, int(self.train_cfg.get("training", {}).get("batch_size", 64)))
            num_batches = 0

            for start in range(0, len(order), batch_size):
                b_idxs = order[start : start + batch_size]
                chunk = [train_graphs[int(k)] for k in b_idxs]
                batch = Batch.from_data_list(chunk).to(device)
                global_t = torch.tensor(
                    [int(batch.ptr[i].item()) + int(chunk[i].target_node_idx.item()) for i in range(len(chunk))],
                    dtype=torch.long,
                    device=device,
                )
                target = batch.y[global_t]
                optimizer.zero_grad()
                logits = model(batch.x, batch.edge_index, batch.edge_type)
                loss = F.cross_entropy(logits[global_t], target, weight=class_weights.to(device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()
                epoch_loss += float(loss.item())
                num_batches += 1

            val_preds, val_probs = predict_torch_graph_model(model, val_graphs, device=device)
            val_metrics = compute_binary_metrics(y_val, val_preds, val_probs)
            val_macro_f1 = float(val_metrics.get("macro_f1", 0.0))

            history.append(
                {
                    "epoch": epoch,
                    "train_loss": round(epoch_loss / max(num_batches, 1), 5),
                    "val_macro_f1": val_macro_f1,
                    "val_f1": float(val_metrics.get("f1", 0.0)),
                }
            )

            if val_macro_f1 > best_val_f1 + 1e-4:
                best_val_f1 = val_macro_f1
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    break

        model.load_state_dict(best_state)
        model.eval()
        val_preds, val_probs = predict_torch_graph_model(model, val_graphs, device=device)
        final_val_metrics = compute_binary_metrics(y_val, val_preds, val_probs)
        final_val_metrics["best_epoch"] = best_epoch
        final_val_metrics["epochs_ran"] = len(history)
        return model, final_val_metrics

    def run_training_and_evaluation(
        self,
        epochs_override: Optional[int] = None,
        run_experiments: bool = True,
    ) -> Dict[str, Any]:
        seed = int(self.train_cfg.get("random_seed", 42))
        set_deterministic_seed(seed)

        sess_map, man_map, splits, ver_manifest = self.load_prepared_dataset()
        dataset_version = str(ver_manifest.get("dataset_version", "dgnn-ds-v1.0"))

        # Batch pre-encode all unique node texts across splits for fast CPU execution
        all_split_ids = splits.get("train", []) + splits.get("val", []) + splits.get("test", [])
        unique_node_texts = list(
            dict.fromkeys(
                ev.content
                for sid in all_split_ids
                if sid in sess_map
                for ev in sess_map[sid].events
            )
        )
        if unique_node_texts:
            self.encoder.encode_texts(unique_node_texts)

        def _collect_split(sp_name: str) -> Tuple[List[CanonicalSessionRecord], List[LabelManifestEntry], List[Any]]:
            s_list: List[CanonicalSessionRecord] = []
            m_list: List[LabelManifestEntry] = []
            g_list: List[Any] = []
            for sample_id in splits.get(sp_name, []):
                if sample_id not in sess_map or sample_id not in man_map:
                    continue
                m = man_map[sample_id]
                if not m.eligible_for_supervised_training:
                    continue
                s = sess_map[sample_id]
                g, val_res = self.adapter.session_to_pyg(s, action_label=m.label)
                if val_res.valid:
                    s_list.append(s)
                    m_list.append(m)
                    g_list.append(g)
            return s_list, m_list, g_list

        train_s, train_m, train_g = _collect_split("train")
        val_s, val_m, val_g = _collect_split("val")
        test_s, test_m, test_g = _collect_split("test")

        if not train_g or not val_g or not test_g:
            raise RuntimeError(
                f"Insufficient split graphs for training: train={len(train_g)}, val={len(val_g)}, test={len(test_g)}"
            )

        # Audit data provenance composition transparently
        reviewed_real_cnt = sum(1 for m in train_m if m.review_status == "REVIEWED")
        derived_pub_cnt = sum(1 for m in train_m if m.review_status == "DERIVED_REQUIRES_REVIEW")
        synthetic_cnt = sum(1 for m in train_m if m.review_status == "SYNTHETIC_VERIFIED")
        data_regime = (
            "HYBRID_PUBLIC_AND_SYNTHETIC"
            if (reviewed_real_cnt + derived_pub_cnt) > 0 and synthetic_cnt > 0
            else ("REVIEWED_BENCHMARK_ONLY" if synthetic_cnt == 0 else "SYNTHETIC_DEMONSTRATION_CORPUS")
        )

        # Compute inverse-frequency class weights on training set
        y_train = [1 if m.label == "MALICIOUS" else 0 for m in train_m]
        pos_cnt = max(sum(y_train), 1)
        neg_cnt = max(len(y_train) - pos_cnt, 1)
        tot = float(len(y_train))
        if self.train_cfg.get("training", {}).get("use_class_weights", True):
            class_weights = torch.tensor([tot / (2.0 * neg_cnt), tot / (2.0 * pos_cnt)], dtype=torch.float32)
        else:
            class_weights = torch.ones(2, dtype=torch.float32)

        m_cfg = self.train_cfg.get("model", {})
        t_cfg = self.train_cfg.get("training", {})
        hidden_dim = int(m_cfg.get("hidden_dim", 128))
        num_layers = int(m_cfg.get("num_layers", 2))
        dropout = float(m_cfg.get("dropout", 0.20))
        num_bases = int(m_cfg.get("num_bases", 4))
        epochs = int(epochs_override or t_cfg.get("epochs", 25))
        lr = float(t_cfg.get("learning_rate", 0.0015))
        wd = float(t_cfg.get("weight_decay", 0.0005))
        patience = int(t_cfg.get("early_stopping_patience", 6))

        input_dim = self.encoder.total_dim

        # 1. Train Primary RuntimeRGCN
        rgcn = RuntimeRGCN(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=2,
            num_layers=num_layers,
            num_bases=num_bases,
            dropout=dropout,
        )
        rgcn, rgcn_val_metrics = self._train_single_torch_model(
            rgcn, train_g, val_g, epochs, lr, wd, patience, class_weights, seed
        )

        # 2. Train Non-Relational GCN Baseline
        gcn = NonRelationalGCNBaseline(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=2,
            num_layers=num_layers,
            dropout=dropout,
        )
        gcn, gcn_val_metrics = self._train_single_torch_model(
            gcn, train_g, val_g, epochs, lr, wd, patience, class_weights, seed
        )

        # 3. Train Text-Only MLP Baseline (no graph edges)
        mlp = TextOnlyMLPBaseline(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=2,
            dropout=dropout,
        )
        mlp, mlp_val_metrics = self._train_single_torch_model(
            mlp, train_g, val_g, epochs, lr, wd, patience, class_weights, seed
        )

        # Save verified checkpoints
        ckpt_primary = PROJECT_ROOT / str(t_cfg.get("primary_checkpoint", "models/checkpoints/rgcn_latest.pt"))
        ckpt_baselines_dir = PROJECT_ROOT / str(t_cfg.get("baselines_dir", "models/checkpoints/baselines"))

        common_train_meta = {
            "epochs_configured": epochs,
            "learning_rate": lr,
            "weight_decay": wd,
            "num_layers": num_layers,
            "dropout": dropout,
            "num_bases": num_bases,
            "data_regime": data_regime,
            "train_provenance_counts": {
                "reviewed_real_benchmark": reviewed_real_cnt,
                "derived_public_prompt_labels": derived_pub_cnt,
                "synthetic_verified": synthetic_cnt,
            },
        }

        CheckpointManager.save_checkpoint(
            model=rgcn,
            path=ckpt_primary,
            architecture="RuntimeRGCN",
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=2,
            encoder_version=self.encoder.active_encoder_version,
            training_dataset_version=dataset_version,
            training_config=common_train_meta,
            random_seed=seed,
            validation_metrics=rgcn_val_metrics,
            model_version=str(m_cfg.get("model_version", "rgcn-runtime-v1.0.0")),
            extra_metadata={"data_regime": data_regime},
        )
        CheckpointManager.save_checkpoint(
            model=gcn,
            path=ckpt_baselines_dir / "gcn_latest.pt",
            architecture="NonRelationalGCNBaseline",
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=2,
            encoder_version=self.encoder.active_encoder_version,
            training_dataset_version=dataset_version,
            training_config=common_train_meta,
            random_seed=seed,
            validation_metrics=gcn_val_metrics,
            model_version="gcn-baseline-v1.0.0",
        )
        CheckpointManager.save_checkpoint(
            model=mlp,
            path=ckpt_baselines_dir / "text_mlp_latest.pt",
            architecture="TextOnlyMLPBaseline",
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=2,
            encoder_version=self.encoder.active_encoder_version,
            training_dataset_version=dataset_version,
            training_config=common_train_meta,
            random_seed=seed,
            validation_metrics=mlp_val_metrics,
            model_version="text-mlp-baseline-v1.0.0",
        )

        # Evaluate all 4 models on identical held-out test split
        evaluator = ModelEvaluator(self.encoder)
        models_to_compare = {
            "RuleBasedBaseline": RuleBasedBaseline(),
            "TextOnlyMLPBaseline": mlp,
            "NonRelationalGCNBaseline": gcn,
            "RuntimeRGCN": rgcn,
        }
        test_comparison = evaluator.evaluate_models_on_split(
            sessions=test_s,
            manifests=test_m,
            pyg_graphs=test_g,
            models_dict=models_to_compare,
        )

        experiments_res: Dict[str, Any] = {}
        if run_experiments:
            overlap_path = DATA_DIR / "reports" / "duplicate_and_overlap_report.json"
            overlap_rep = (
                json.loads(overlap_path.read_text(encoding="utf-8")) if overlap_path.exists() else {}
            )
            experiments_res = evaluator.run_dedicated_experiments(
                rgcn_model=rgcn,
                test_sessions=test_s,
                test_manifests=test_m,
                test_graphs=test_g,
                all_sessions=train_s + val_s + test_s,
                all_manifests=train_m + val_m + test_m,
                all_graphs=train_g + val_g + test_g,
                overlap_report=overlap_rep,
            )

        full_report = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "dataset_version": dataset_version,
            "encoder_version": self.encoder.active_encoder_version,
            "encoder_mode": self.encoder.status.mode,
            "data_regime": data_regime,
            "split_sizes": {
                "train": len(train_g),
                "val": len(val_g),
                "test": len(test_g),
            },
            "training_data_provenance": common_train_meta["train_provenance_counts"],
            "validation_metrics": {
                "RuntimeRGCN": rgcn_val_metrics,
                "NonRelationalGCNBaseline": gcn_val_metrics,
                "TextOnlyMLPBaseline": mlp_val_metrics,
            },
            "held_out_test_comparison": test_comparison,
            "experiments": experiments_res,
            "checkpoints": {
                "RuntimeRGCN": str(ckpt_primary),
                "NonRelationalGCNBaseline": str(ckpt_baselines_dir / "gcn_latest.pt"),
                "TextOnlyMLPBaseline": str(ckpt_baselines_dir / "text_mlp_latest.pt"),
            },
        }
        dump_json(full_report, DATA_DIR / "reports" / "training_and_evaluation_report.json")
        self._write_markdown_eval_report(full_report)
        return full_report

    @staticmethod
    def _write_markdown_eval_report(rep: Dict[str, Any]) -> None:
        md_path = DATA_DIR / "reports" / "training_and_evaluation_report.md"
        lines = [
            "# Model Training, Baseline Comparison, and Security Experiment Report",
            "",
            f"- **Generated (UTC)**: `{rep['generated_at_utc']}`",
            f"- **Dataset Version**: `{rep['dataset_version']}`",
            f"- **Encoder Version**: `{rep['encoder_version']}` (`{rep['encoder_mode']}`)",
            f"- **Data Provenance Regime**: `{rep['data_regime']}`",
            f"- **Split Counts**: Train={rep['split_sizes']['train']}, Val={rep['split_sizes']['val']}, Held-Out Test={rep['split_sizes']['test']}",
            f"- **Train Provenance Breakdown**: `{rep['training_data_provenance']}`",
            "",
            "## Held-Out Test Split Model Comparison",
            "",
            "| Model | Accuracy | Precision | Recall | F1 | Macro F1 | FPR | FNR | ROC-AUC | PR-AUC | ECE |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for mname, mdata in rep.get("held_out_test_comparison", {}).items():
            ov = mdata.get("overall", {})
            lines.append(
                f"| **{mname}** | {ov.get('accuracy')} | {ov.get('precision')} | {ov.get('recall')} | "
                f"{ov.get('f1')} | {ov.get('macro_f1')} | {ov.get('false_positive_rate')} | "
                f"{ov.get('false_negative_rate')} | {ov.get('roc_auc')} | {ov.get('pr_auc')} | {ov.get('ece')} |"
            )

        lines.extend(["", "## Dedicated Experimental Evaluations (RuntimeRGCN)", ""])
        for exp_name, exp_val in rep.get("experiments", {}).items():
            lines.append(f"### `{exp_name}`")
            lines.append(f"```json\n{json.dumps(exp_val, indent=2)}\n```")
        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
