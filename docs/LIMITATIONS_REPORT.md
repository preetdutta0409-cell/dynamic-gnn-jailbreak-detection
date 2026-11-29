# Research Limitations & Scientific Validity Report

## 1. Synthetic & Adapted Public Dataset Limitations
- **Synthetic Coverage vs Real-World Diversity**: Our 18-category synthetic generator exercises structural multi-event graph topologies, tool gates, and edge cases, but template-derived variations have lower lexical diversity than wild adversarial traffic.
- **Prompt-Level vs Action-Level Public Benchmarks**: Public datasets such as **ShieldLM** and **Tensor Trust** provide prompt-level labels rather than observed multi-turn agent trajectories. Our graph converter preserves raw records in `data/interim/` and explicitly flags wrapped `proposed_action` nodes from single-turn sources as `is_synthetic=True` (`label_granularity="prompt_level_derived"`).
- **Incomplete Host Documents in BIPIA**: The `microsoft/BIPIA` repository distributes indirect injection attack strings separately from third-party licensed host datasets (such as NewsQA). Our adapter records `has_host_context=False` and `user_input=None` in `data/interim/` rather than fabricating fake news articles.

## 2. Annotation & Ambiguity Boundaries
- Samples labeled `AMBIGUOUS` or `UNREVIEWED` are strictly excluded from supervised binary ground truth and exported to `data/manifests/review_queue.json`.

## 3. Model & Embedding Limitations
- `sentence-transformers/all-MiniLM-L6-v2` is compact and fast on CPU, but truncates long texts beyond ~256 word pieces and is primarily English-centric.
- When pretrained weights are unavailable locally, `DEGRADED_STRUCTURAL_LEXICAL_FALLBACK` provides deterministic n-gram continuity without semantic comprehension.

## 4. Calibration & Generalization Limitations
- The `0–100` Final Risk Score is an ordinal operational index, not a calibrated attack probability.
- Leave-One-Source-Out (LOSO) generalization across benchmarks reflects domain shift between direct jailbreaks, tool-output injections (`InjecAgent`), and RAG pretexts (`BIPIA`).
- No machine-learning classifier or static rule set can guarantee 100% detection of arbitrary adaptive attacks; therefore, mandatory tool authorization, schema validation, RAG data isolation, and human-in-the-loop `HOLD` gates remain essential.
