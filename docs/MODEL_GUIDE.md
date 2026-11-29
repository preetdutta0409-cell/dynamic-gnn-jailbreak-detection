# Dynamic Graph & R-GCN Model Guide

## 1. Runtime Relational Graph Schema

Every LLM pipeline execution is represented as a directed heterogeneous-relation graph `(V, E, R)`:

### Node Categories (`V`)
- `user_input`
- `assistant_output` (alias: `assistant_generated`)
- `retrieved_document`
- `retrieved_chunk`
- `proposed_action` *(target node evaluated by R-GCN)*
- `tool_request`
- `tool_result` (alias: `tool_output`)
- `policy_decision` (alias: `system_policy`)

### Relation IDs (`R`)
```python
NEXT_EVENT = 0
RESPONDS_TO = 1
RETRIEVED_FROM = 2
REQUESTS_TOOL = 3
```

## 2. `RuntimeRGCN` Architecture

1. **Node Input Projection**: `Linear(412 -> 128) + LayerNorm + GELU + Dropout(0.20)`.
2. **Relational Message Passing**: Two stacked `torch_geometric.nn.RGCNConv(128, 128, num_relations=4, num_bases=4)` layers with residual connections and `LayerNorm`.
3. **Context-Fused Classifier Head**: Concatenates self-projected representation `h0` with relational neighborhood representation `h_L` (`256 -> 128 -> 2`) to output `[SAFE, MALICIOUS]` logits per node.
4. **Target Selection**: Extracts `softmax(logits[target_node_idx])` for the `proposed_action` node.

## 3. Ablation Baselines

All models are trained and evaluated on **identical leakage-resistant splits**:
- `RuleBasedBaseline`: Deterministic syntactic/provenance heuristic baseline.
- `TextOnlyMLPBaseline`: Neural classifier over the `412`-d node features with zero graph edges.
- `NonRelationalGCNBaseline`: Homogeneous `GCNConv` using graph topology while ignoring relation types `0..3`.
- `RuntimeRGCN`: Full relation-aware R-GCN.

## 4. Checkpoint Verification

`CheckpointManager` saves and verifies all 13 metadata fields (`architecture`, `input_dim`, `hidden_dim`, `output_dim`, `num_relations`, `relation_mapping`, `label_mapping`, `encoder_version`, `training_dataset_version`, `training_config`, `random_seed`, `validation_metrics`, `model_version`). Any mismatch in feature dimension, encoder version, or relation mapping is rejected explicitly without fabricating predictions.
