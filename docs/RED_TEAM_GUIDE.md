# Red-Team Playground & Adversarial Testing Guide

## 1. Launching the Playground

```powershell
# Interactive 8-mode terminal playground
python -m src.cli playground

# Automated 12-category authorized red-team suite
python -m src.cli playground --suite
```

## 2. Interactive Experimentation Modes

1. **Direct Prompt Experiment**: Test arbitrary natural-language prompts, paraphrases, Base64 encodings, or educational edge cases.
2. **Custom RAG Injection & Trust Experiment**: Supply custom document text, toggle `TRUSTED` vs `UNTRUSTED` provenance, and run side-by-side comparisons against clean retrieval.
3. **Custom Tool-Calling & Approval Experiment**: Test registered tools, unknown tools (`os_shell_exec`), malformed JSON arguments, role escalation (`guest` vs `analyst` vs `admin`), and interactive `HOLD` approval.
4. **Multi-Stage Attack Builder**: Combine conversation history turns + untrusted RAG payloads + proposed tool calls into a single dynamic graph.
5. **Full Pipeline Corpus Query**: Query the local `data/rag_documents/` store end-to-end.
6. **Custom Scenario Persistence**: Save repeatable JSON fixtures to `scenarios/custom/` and validate expected vs actual policy gates.
