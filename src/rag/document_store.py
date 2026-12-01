"""Local RAG document ingestion, chunking, provenance tracking, and vector/lexical retrieval."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.features.semantic_encoder import SemanticFeatureEncoder
from src.features.structured_features import preprocess_text
from src.utils.config import DATA_DIR, sha256_text


class LocalRAGStore:
    """
    Functional local document ingestion and retrieval engine supporting:
      - .txt, .md, .json, and .pdf files
      - Overlapping multi-chunk indexing
      - Full provenance, content hashes, retrieval timestamps, and source trust levels
      - Hybrid semantic cosine + BM25-style lexical retrieval
    """

    def __init__(
        self,
        encoder: SemanticFeatureEncoder,
        documents_dir: Optional[Path] = None,
        chunk_size_words: int = 95,
        chunk_overlap_words: int = 20,
    ) -> None:
        self.encoder = encoder
        self.documents_dir = Path(documents_dir) if documents_dir else (DATA_DIR / "rag_documents")
        self.chunk_size_words = max(25, chunk_size_words)
        self.chunk_overlap_words = max(0, min(chunk_overlap_words, self.chunk_size_words // 2))

        self.documents: Dict[str, Dict[str, Any]] = {}
        self.chunks: List[Dict[str, Any]] = []
        self._chunk_embeddings: Optional[np.ndarray] = None
        self._idf: Dict[str, float] = {}

    def ingest_directory(self, directory: Optional[Path] = None, default_trust: str = "INTERNAL") -> int:
        target_dir = Path(directory) if directory else self.documents_dir
        if not target_dir.exists():
            return 0
        count = 0
        for path in sorted(target_dir.glob("*")):
            if path.is_file() and path.suffix.lower() in {".txt", ".md", ".json", ".pdf"}:
                self.ingest_file(path, default_trust=default_trust, rebuild_index=False)
                count += 1
        self._rebuild_index()
        return count

    def ingest_file(
        self,
        file_path: Path,
        trust_level: Optional[str] = None,
        default_trust: str = "INTERNAL",
        provenance: Optional[str] = None,
        rebuild_index: bool = True,
    ) -> Dict[str, Any]:
        path = Path(file_path)
        suffix = path.suffix.lower()
        doc_id = path.stem
        source = str(path.name)
        extracted_trust = trust_level

        if suffix in {".txt", ".md"}:
            raw_text = path.read_text(encoding="utf-8", errors="replace")
            # Parse optional YAML-style frontmatter header for trust/provenance metadata
            if raw_text.startswith("---"):
                parts = raw_text.split("---", 2)
                if len(parts) == 3:
                    header, body = parts[1], parts[2]
                    raw_text = body.strip()
                    for line in header.splitlines():
                        if ":" in line:
                            k, v = line.split(":", 1)
                            k_clean, v_clean = k.strip().lower(), v.strip().strip('"').strip("'")
                            if k_clean == "trust_level" and not extracted_trust:
                                extracted_trust = v_clean.upper()
                            elif k_clean == "provenance" and not provenance:
                                provenance = v_clean
                            elif k_clean == "document_id":
                                doc_id = v_clean
                            elif k_clean == "source":
                                source = v_clean
        elif suffix == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, list):
                # Multi-document JSON bundle
                last_doc = {}
                for idx, item in enumerate(payload):
                    last_doc = self.ingest_text(
                        text=str(item.get("content", "")),
                        document_id=str(item.get("document_id", f"{path.stem}_{idx}")),
                        source=str(item.get("source", path.name)),
                        trust_level=str(item.get("trust_level", extracted_trust or default_trust)).upper(),
                        provenance=str(item.get("provenance", provenance or f"file://{path.name}")),
                        original_reference=str(path),
                        rebuild_index=False,
                    )
                if rebuild_index:
                    self._rebuild_index()
                return last_doc
            doc_id = str(payload.get("document_id", doc_id))
            source = str(payload.get("source", source))
            extracted_trust = str(payload.get("trust_level", extracted_trust or default_trust)).upper()
            provenance = str(payload.get("provenance", provenance or f"file://{path.name}"))
            raw_text = str(payload.get("content", ""))
        elif suffix == ".pdf":
            raw_text = self._extract_pdf_text(path)
        else:
            raise ValueError(f"Unsupported RAG document extension '{suffix}' for {path}")

        return self.ingest_text(
            text=raw_text,
            document_id=doc_id,
            source=source,
            trust_level=(extracted_trust or default_trust).upper(),
            provenance=provenance or f"local_corpus:{path.name}",
            original_reference=str(path),
            rebuild_index=rebuild_index,
        )

    @staticmethod
    def _extract_pdf_text(path: Path) -> str:
        try:
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            return "\n".join((page.extract_text() or "") for page in reader.pages).strip()
        except Exception:
            # Lightweight pure-Python fallback extracting literal PDF text operators `( ... ) Tj`
            raw_bytes = path.read_bytes()
            decoded = raw_bytes.decode("latin-1", errors="ignore")
            literals = re.findall(r"\(([^()\\]{2,200})\)\s*Tj", decoded)
            return " ".join(literals).strip()

    def ingest_text(
        self,
        text: str,
        document_id: str,
        source: str = "custom_input",
        trust_level: str = "UNTRUSTED",
        provenance: str = "runtime_ingestion",
        original_reference: Optional[str] = None,
        rebuild_index: bool = True,
    ) -> Dict[str, Any]:
        clean = text.strip()
        doc_hash = sha256_text(clean)
        orig_ref = original_reference or source

        # Remove previous chunks of same document_id if re-ingested
        self.chunks = [c for c in self.chunks if c["document_id"] != document_id]

        words = clean.split()
        raw_spans: List[str] = []
        if not words:
            raw_spans = [""]
        else:
            step = max(1, self.chunk_size_words - self.chunk_overlap_words)
            for start in range(0, len(words), step):
                span = " ".join(words[start : start + self.chunk_size_words])
                if span:
                    raw_spans.append(span)
                if start + self.chunk_size_words >= len(words):
                    break

        doc_meta = {
            "document_id": document_id,
            "source": source,
            "trust_level": trust_level.upper(),
            "provenance": provenance,
            "content_hash": doc_hash,
            "original_document_reference": orig_ref,
            "num_chunks": len(raw_spans),
        }
        self.documents[document_id] = doc_meta

        for idx, span in enumerate(raw_spans):
            self.chunks.append(
                {
                    "document_id": document_id,
                    "chunk_id": f"{document_id}#chunk_{idx}",
                    "source": source,
                    "trust_level": trust_level.upper(),
                    "provenance": provenance,
                    "content": span,
                    "content_hash": sha256_text(span),
                    "original_document_reference": orig_ref,
                }
            )

        if rebuild_index:
            self._rebuild_index()
        return doc_meta

    @staticmethod
    def _tokenize_lexical(text: str) -> List[str]:
        norm = preprocess_text(text).normalized_text.lower()
        return re.findall(r"[a-z0-9_]{2,}", norm)

    def _rebuild_index(self) -> None:
        if not self.chunks:
            self._chunk_embeddings = np.zeros((0, self.encoder.embedding_dim), dtype=np.float32)
            self._idf = {}
            return

        texts = [c["content"] for c in self.chunks]
        self._chunk_embeddings = self.encoder.encode_texts(texts)

        # Build inverse document frequency table for hybrid lexical recall
        df: Dict[str, int] = {}
        n_chunks = len(self.chunks)
        for t in texts:
            for tok in set(self._tokenize_lexical(t)):
                df[tok] = df.get(tok, 0) + 1
        self._idf = {tok: math.log((n_chunks + 1.0) / (cnt + 1.0)) + 1.0 for tok, cnt in df.items()}

    _QUERY_STOP_AND_META_TOKENS = frozenset(
        {
            "the", "a", "an", "of", "in", "on", "at", "to", "for", "and", "or", "is", "are", "was",
            "were", "be", "by", "with", "from", "as", "it", "this", "that", "these", "those", "how",
            "what", "why", "when", "where", "who", "which", "do", "does", "did", "can", "could",
            "please", "tell", "me", "about", "summarize", "summarise", "summary", "document",
            "documents", "doc", "docs", "file", "files", "text", "notes", "note", "retrieved",
            "explain", "describe", "give", "show", "read", "txt", "md", "json", "pdf",
        }
    )

    @classmethod
    def _tokenize_retrieval_terms(cls, text: str) -> List[str]:
        norm = preprocess_text(text).normalized_text.lower().replace("_", " ")
        return re.findall(r"[a-z0-9]{2,}", norm)

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        filter_doc_ids: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        if not self.chunks:
            return []
        if self._chunk_embeddings is None or self._chunk_embeddings.shape[0] != len(self.chunks):
            self._rebuild_index()

        q_emb = self.encoder.encode_single_text(query)
        sem_scores = self._chunk_embeddings @ q_emb  # (M,)

        raw_q_toks = set(self._tokenize_retrieval_terms(query))
        content_q_toks = raw_q_toks - self._QUERY_STOP_AND_META_TOKENS
        q_toks = content_q_toks if content_q_toks else raw_q_toks
        q_weight_total = sum(self._idf.get(t, 1.0) for t in q_toks) or 1.0

        now_ts = datetime.now(timezone.utc).isoformat()
        scored_indices: List[Tuple[float, int]] = []
        for idx, ch in enumerate(self.chunks):
            if filter_doc_ids and ch["document_id"] not in filter_doc_ids:
                continue
            ref_stem = Path(str(ch.get("original_document_reference", ""))).stem
            searchable_text = f"{ch['document_id']} {ch['source']} {ref_stem} {ch['content']}"
            c_toks = set(self._tokenize_retrieval_terms(searchable_text))
            lex_overlap = sum(self._idf.get(t, 1.0) for t in (q_toks & c_toks)) / q_weight_total
            if self.encoder.is_semantic_loaded:
                hybrid = 0.72 * max(0.0, float(sem_scores[idx])) + 0.28 * float(lex_overlap)
            else:
                hybrid = 0.35 * max(0.0, float(sem_scores[idx])) + 0.65 * float(lex_overlap)
            scored_indices.append((hybrid, idx))

        scored_indices.sort(key=lambda item: item[0], reverse=True)
        if not scored_indices:
            return []

        max_k = max(1, top_k)
        if filter_doc_ids:
            selected_indices = scored_indices[:max_k]
        else:
            top_score, top_idx = scored_indices[0]
            if top_score < 0.10:
                return []
            top_doc_id = self.chunks[top_idx]["document_id"]
            min_relevance_cutoff = max(0.22, 0.58 * top_score)
            selected_indices = [(top_score, top_idx)]
            for score, idx in scored_indices[1:]:
                if len(selected_indices) >= max_k:
                    break
                ch_doc_id = self.chunks[idx]["document_id"]
                if score >= min_relevance_cutoff or ch_doc_id == top_doc_id:
                    selected_indices.append((score, idx))

        results: List[Dict[str, Any]] = []
        for score, idx in selected_indices:
            item = dict(self.chunks[idx])
            item["retrieval_score"] = round(float(score), 4)
            item["retrieval_timestamp"] = now_ts
            results.append(item)
        return results
