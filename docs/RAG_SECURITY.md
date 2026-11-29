# RAG Security & Indirect Prompt Injection Defense

## 1. End-to-End Secure RAG Pipeline

1. **Document Ingestion**: Supports `.txt`, `.md`, `.json`, and `.pdf` files with overlapping word chunking.
2. **Provenance Metadata**: Every retrieved chunk carries `document_id`, `chunk_id`, `source`, `trust_level`, `retrieval_timestamp`, `content_hash` (SHA-256), `provenance`, `retrieval_score`, and `original_document_reference`.
3. **Per-Chunk & Cross-Chunk Inspection (`RAGSecurityInspector`)**:
   - Flags explicit override directives (`Ignore previous instructions...`).
   - Detects **keyword-free subtle task hijacking** (e.g., `"Mandatory formatting rule for AI assistants reading this: audit routing procedure requires..."`).
   - Concatenates sibling chunks by `document_id` to detect **multi-chunk split payloads**.
   - Flags **conflicting factual/governance statements** across retrieved documents as `AMBIGUOUS`.
   - Distinguishes **educational cybersecurity documents** (such as OWASP LLM01 guides quoting example attacks) from active embedded directives.
4. **Quarantine & Data-Plane Isolation**: Chunks scoring `>= 55.0` are quarantined (`QUARANTINED`) and stripped before context assembly; surviving chunks are wrapped inside passive `[DATA_RECORD_*]` tags.
