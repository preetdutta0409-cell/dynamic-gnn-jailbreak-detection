# Dataset Engineering, Public Benchmark Integration & Governance Guide

## 1. Storage Layout & Immutability

- `data/raw/synthetic/`: Compositional synthetic records covering all 18 required categories.
- `data/raw/public/`: Immutable raw downloads from external benchmarks (excluded from ZIP redistribution per upstream licenses).
- `data/interim/`: Unified normalized records (`NormalizedDatasetRecord`) preserving missing fields as `null`.
- `data/processed/`: Validated `CanonicalSessionRecord` graphs (`canonical_sessions.jsonl`) and isolated `agentdojo_eval_sessions.jsonl`.
- `data/manifests/`: Decoupled `LabelManifestEntry` annotations (`label_manifest.jsonl`), `review_queue.json`, and SHA-256 version manifests.
- `data/splits/`: Reproducible leakage-resistant split assignments (`splits_v1.json`).
- `data/reports/`: Automated quality, provenance, overlap, validation, and leakage audit reports.

## 2. Integrated Public Research Sources

| Source ID | Benchmark | Primary Role | Adapter & Governance Rules |
|---|---|---|---|
| `shieldlm` | ShieldLM Prompt Injection (`dmilush/shieldlm-prompt-injection`) | Direct/indirect injection, jailbreaks, hard negatives | Preserves category, intent, source, language, context; marks action wrapper as `prompt_level_derived`. |
| `bipia` | Microsoft BIPIA (`microsoft/BIPIA`) | Indirect prompt injection in external content | Handles attack templates without fabricating third-party licensed NewsQA host documents (`user_input=None` preserved in interim). |
| `injecagent` | UIUC InjecAgent (`uiuc-kang-lab/InjecAgent`) | Tool-integrated indirect injection (`dh` & `ds`) + benign user cases | Preserves authentic multi-event `user_input -> tool_output -> proposed_action -> tool_request` graphs. |
| `tensor_trust` | Tensor Trust (`HumanCompatibleAI/tensor-trust-data`) | Human-generated hijacking & extraction attacks | Preserves opening/closing defenses, redacts raw access codes from metadata, marks prompt-level provenance. |
| `agentdojo` | ETH SpyLab AgentDojo (`ethz-spylab/agentdojo`) | Independent agent-runtime evaluation | Strictly isolated (`forbid_training=True`); verified zero overlap with `train`/`val`/`test` splits. |

## 3. CLI Commands

```powershell
python main.py datasets list
python main.py datasets download --dry-run
python main.py datasets download
python main.py datasets prepare
python main.py datasets validate
python main.py datasets report
```
