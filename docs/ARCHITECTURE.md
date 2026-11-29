# System Architecture — Dynamic GNN Runtime Security Engine

## 1. Architectural Vision

The **Dynamic GNN Runtime Security Engine** protects Large Language Model (LLM) pipelines at runtime by representing multi-stage execution traces as typed dynamic graphs rather than treating security as a single-string keyword filter on the initial user prompt.

```mermaid
flowchart TD
    U["User Prompt / Multi-Turn History"] --> L1["Layers 1-6: Semantic, Hierarchy, Intent & Obfuscation Analysis"]
    L1 --> RAG["Local RAG Retrieval & Chunk Provenance Inspection"]
    RAG --> Q["Quarantine Poisoned Chunks / Isolate Safe Data"]
    Q --> T["Gates 1-4: Tool Identity, Schema, Auth & Context Taint"]
    T --> G["Dynamic Graph Builder (PyTorch Geometric)"]
    G --> RGCN["RuntimeRGCN Node Inference on proposed_action"]
    RGCN --> R["Decorrelated Risk Scoring Engine (0-100 Index)"]
    R --> P["Independent Policy Engine (ALLOW / DENY / HOLD)"]
    P -->|HOLD| H["Terminal Human Approval Workflow"]
    P -->|ALLOW| EX["Gate 6: Simulated Tool Execution + Safe Ollama Response"]
    P -->|DENY| B["Policy Refusal + Blocked Execution"]
    H --> EX
    H --> B
    EX --> A["Redacted JSONL Security Audit Trail"]
    B --> A
```

## 2. Core Subsystems

1. **Feature Extraction (`src/features/`)**: Combines dense 384-d embeddings from a locally cached `sentence-transformers/all-MiniLM-L6-v2` encoder with 28 engineered structural/provenance/syntactic features (total `412` dimensions). Never silently downloads weights during inference; explicitly exposes `DEGRADED_STRUCTURAL_LEXICAL_FALLBACK` when offline.
2. **10-Layer Prompt & Context Analyzer (`src/detection/layered_analyzer.py`)**: Evaluates semantic intent alignment, instruction hierarchy overrides, role-play jailbreaks, Base64/zero-width obfuscation, sensitive secret targeting, and educational/analytical cybersecurity framing.
3. **Local RAG & Provenance Engine (`src/rag/`)**: Ingests `.txt`, `.md`, `.json`, and `.pdf` documents with SHA-256 content hashes and explicit trust tiers (`TRUSTED`, `INTERNAL`, `SEMI_TRUSTED`, `UNTRUSTED`). Detects blatant overrides, subtle compliance-pretext hijacks, multi-chunk split payloads, and cross-document contradictions.
4. **6-Gate Tool Security (`src/tools/`)**: Enforces tool registration, strict argument types, SQLi/path-traversal checks, RBAC permissions (`guest`, `analyst`, `admin`), RAG/prompt taint awareness, and simulated sandbox execution.
5. **Relational Graph Neural Network (`src/models/rgcn.py`)**: Models typed edges (`NEXT_EVENT=0`, `RESPONDS_TO=1`, `RETRIEVED_FROM=2`, `REQUESTS_TOOL=3`) via `RGCNConv` layers and predicts `[SAFE, MALICIOUS]` probabilities on the designated `proposed_action` node.
6. **Decorrelated Risk Scorer & Independent Policy Engine (`src/detection/risk_scorer.py`, `src/policy/engine.py`)**: Aggregates intra-family triggers with dampened max-pooling (avoiding double-counting) and enforces mandatory policy red-lines that low model scores can never override.
