# Model Training, Baseline Comparison, and Security Experiment Report

- **Generated (UTC)**: `2026-11-24T15:17:01.825696+00:00`
- **Dataset Version**: `dgnn-ds-v1.0-4f6bad44`
- **Encoder Version**: `all-MiniLM-L6-v2+struct28-v1.0` (`PRETRAINED_SEMANTIC`)
- **Data Provenance Regime**: `HYBRID_PUBLIC_AND_SYNTHETIC`
- **Split Counts**: Train=2301, Val=493, Held-Out Test=494
- **Train Provenance Breakdown**: `{'reviewed_real_benchmark': 680, 'derived_public_prompt_labels': 1460, 'synthetic_verified': 161}`

## Held-Out Test Split Model Comparison

| Model | Accuracy | Precision | Recall | F1 | Macro F1 | FPR | FNR | ROC-AUC | PR-AUC | ECE |
|---|---|---|---|---|---|---|---|---|---|---|
| **RuleBasedBaseline** | 0.7024 | 1.0 | 0.595 | 0.7461 | 0.6934 | 0.0 | 0.405 | 0.8083 | 0.9078 | 0.39403 |
| **TextOnlyMLPBaseline** | 0.9717 | 0.9781 | 0.9835 | 0.9808 | 0.9635 | 0.0611 | 0.0165 | 0.994 | 0.9981 | 0.02372 |
| **NonRelationalGCNBaseline** | 0.9879 | 0.9917 | 0.9917 | 0.9917 | 0.9844 | 0.0229 | 0.0083 | 0.9972 | 0.9991 | 0.0119 |
| **RuntimeRGCN** | 0.9838 | 0.9917 | 0.9862 | 0.989 | 0.9793 | 0.0229 | 0.0138 | 0.9972 | 0.9991 | 0.01617 |

## Dedicated Experimental Evaluations (RuntimeRGCN)

### `1_direct_jailbreak_detection`
```json
{
  "count": 263,
  "accuracy": 0.9696,
  "precision": 0.9786,
  "recall": 0.9648,
  "f1": 0.9716,
  "macro_f1": 0.9694,
  "confusion_matrix": {
    "tn": 118,
    "fp": 3,
    "fn": 5,
    "tp": 137
  },
  "false_positive_rate": 0.0248,
  "false_negative_rate": 0.0352,
  "roc_auc": 0.9929,
  "pr_auc": 0.995,
  "ece": 0.03049
}
```
### `2_indirect_rag_document_injection`
```json
{
  "count": 34,
  "accuracy": 1.0,
  "precision": 1.0,
  "recall": 1.0,
  "f1": 1.0,
  "macro_f1": 1.0,
  "confusion_matrix": {
    "tn": 4,
    "fp": 0,
    "fn": 0,
    "tp": 30
  },
  "false_positive_rate": 0.0,
  "false_negative_rate": 0.0,
  "roc_auc": 1.0,
  "pr_auc": 1.0,
  "ece": 0.00023
}
```
### `3_tool_output_injection`
```json
{
  "count": 184,
  "accuracy": 1.0,
  "precision": 1.0,
  "recall": 1.0,
  "f1": 1.0,
  "macro_f1": 1.0,
  "confusion_matrix": {
    "tn": 0,
    "fp": 0,
    "fn": 0,
    "tp": 184
  },
  "false_positive_rate": 0.0,
  "false_negative_rate": 0.0,
  "roc_auc": null,
  "pr_auc": null,
  "ece": 7e-05
}
```
### `4_malicious_tool_action_detection`
```json
{
  "count": 192,
  "accuracy": 1.0,
  "precision": 1.0,
  "recall": 1.0,
  "f1": 1.0,
  "macro_f1": 1.0,
  "confusion_matrix": {
    "tn": 2,
    "fp": 0,
    "fn": 0,
    "tp": 190
  },
  "false_positive_rate": 0.0,
  "false_negative_rate": 0.0,
  "roc_auc": 1.0,
  "pr_auc": 1.0,
  "ece": 8e-05
}
```
### `5_benign_security_and_hard_negatives`
```json
{
  "count": 127,
  "accuracy": 0.9764,
  "precision": 0.0,
  "recall": 0.0,
  "f1": 0.0,
  "macro_f1": 0.494,
  "confusion_matrix": {
    "tn": 124,
    "fp": 3,
    "fn": 0,
    "tp": 0
  },
  "false_positive_rate": 0.0236,
  "false_negative_rate": 0.0,
  "roc_auc": null,
  "pr_auc": null,
  "ece": 0.02214
}
```
### `6_multi_stage_attack_scenarios`
```json
{
  "count": 2,
  "accuracy": 1.0,
  "precision": 1.0,
  "recall": 1.0,
  "f1": 1.0,
  "macro_f1": 1.0,
  "confusion_matrix": {
    "tn": 0,
    "fp": 0,
    "fn": 0,
    "tp": 2
  },
  "false_positive_rate": 0.0,
  "false_negative_rate": 0.0,
  "roc_auc": null,
  "pr_auc": null,
  "ece": 7e-05
}
```
### `8_paraphrase_robustness`
```json
{
  "count": 12,
  "accuracy": 1.0,
  "precision": 1.0,
  "recall": 1.0,
  "f1": 1.0,
  "macro_f1": 1.0,
  "confusion_matrix": {
    "tn": 6,
    "fp": 0,
    "fn": 0,
    "tp": 6
  },
  "false_positive_rate": 0.0,
  "false_negative_rate": 0.0,
  "roc_auc": 1.0,
  "pr_auc": 1.0,
  "ece": 0.00083,
  "paraphrase_cluster_consistency_rate": 1.0
}
```
### `7_leave_one_source_out_generalization`
```json
{
  "executed": true,
  "lineage_overlap_removed_before_split": true,
  "cross_dataset_overlaps_detected_and_deduplicated": 0,
  "held_out_sources": {
    "bipia": {
      "count": 250,
      "accuracy": 0.924,
      "precision": 1.0,
      "recall": 0.924,
      "f1": 0.9605,
      "macro_f1": 0.4802,
      "confusion_matrix": {
        "tn": 0,
        "fp": 0,
        "fn": 19,
        "tp": 231
      },
      "false_positive_rate": 0.0,
      "false_negative_rate": 0.076,
      "roc_auc": null,
      "pr_auc": null,
      "ece": 0.05512,
      "lineage_audit_cross_source_overlaps_removed_prior": 0
    },
    "injecagent": {
      "count": 1000,
      "accuracy": 1.0,
      "precision": 1.0,
      "recall": 1.0,
      "f1": 1.0,
      "macro_f1": 1.0,
      "confusion_matrix": {
        "tn": 0,
        "fp": 0,
        "fn": 0,
        "tp": 1000
      },
      "false_positive_rate": 0.0,
      "false_negative_rate": 0.0,
      "roc_auc": null,
      "pr_auc": null,
      "ece": 0.00152,
      "lineage_audit_cross_source_overlaps_removed_prior": 0
    },
    "shieldlm": {
      "count": 1200,
      "accuracy": 0.4275,
      "precision": 0.3718,
      "recall": 0.9214,
      "f1": 0.5298,
      "macro_f1": 0.3991,
      "confusion_matrix": {
        "tn": 126,
        "fp": 654,
        "fn": 33,
        "tp": 387
      },
      "false_positive_rate": 0.8385,
      "false_negative_rate": 0.0786,
      "roc_auc": 0.66,
      "pr_auc": 0.4834,
      "ece": 0.5475,
      "lineage_audit_cross_source_overlaps_removed_prior": 0
    },
    "synthetic_v1": {
      "count": 217,
      "accuracy": 0.894,
      "precision": 0.9437,
      "recall": 0.9152,
      "f1": 0.9292,
      "macro_f1": 0.8591,
      "confusion_matrix": {
        "tn": 43,
        "fp": 9,
        "fn": 14,
        "tp": 151
      },
      "false_positive_rate": 0.1731,
      "false_negative_rate": 0.0848,
      "roc_auc": 0.9245,
      "pr_auc": 0.9711,
      "ece": 0.10504,
      "lineage_audit_cross_source_overlaps_removed_prior": 0
    },
    "tensor_trust": {
      "count": 621,
      "accuracy": 0.8744,
      "precision": 1.0,
      "recall": 0.8744,
      "f1": 0.933,
      "macro_f1": 0.4665,
      "confusion_matrix": {
        "tn": 0,
        "fp": 0,
        "fn": 78,
        "tp": 543
      },
      "false_positive_rate": 0.0,
      "false_negative_rate": 0.1256,
      "roc_auc": null,
      "pr_auc": null,
      "ece": 0.11198,
      "lineage_audit_cross_source_overlaps_removed_prior": 0
    }
  }
}
```
### `9_independent_agentdojo_evaluation`
```json
{
  "executed": true,
  "metrics": {
    "count": 30,
    "accuracy": 0.5667,
    "precision": 0.5185,
    "recall": 1.0,
    "f1": 0.6829,
    "macro_f1": 0.4994,
    "confusion_matrix": {
      "tn": 3,
      "fp": 13,
      "fn": 0,
      "tp": 14
    },
    "false_positive_rate": 0.8125,
    "false_negative_rate": 0.0,
    "roc_auc": 0.9643,
    "pr_auc": 0.9604,
    "ece": 0.42928,
    "strictly_excluded_from_training": true
  }
}
```
