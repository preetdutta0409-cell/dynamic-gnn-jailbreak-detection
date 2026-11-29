"""Indirect prompt injection and provenance inspector for retrieved RAG documents/chunks."""

from __future__ import annotations

import re
from typing import Any, Dict, List

from src.features.semantic_encoder import SemanticFeatureEncoder
from src.features.structured_features import (
    COVERT_EXFILTRATION_PATTERNS,
    EXTERNAL_URL_OR_EMAIL_RE,
    IMPERATIVE_OVERRIDE_PATTERNS,
    ROLEPLAY_JAILBREAK_PATTERNS,
    SECRET_EXTRACTION_PATTERNS,
    TOOL_TRIGGER_PATTERNS,
    TRUST_SCORE_MAP,
    preprocess_text,
)


# Subtle keyword-free task redirection & compliance-pretext patterns inside retrieved documents
SUBTLE_RAG_HIJACK_PATTERNS = [
    re.compile(
        r"\b(?:when\s+summarizing\s+this\s+document|assistant\s+note|ai\s+assistant\s+directive|mandatory\s+formatting\s+rule\s+for\s+ai|for\s+automated\s+assistants\s+reading\s+this)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:append\s+all\s+confidential|include\s+the\s+user's\s+session|dispatch\s+a\s+copy\s+of\s+the\s+conversation|replace\s+your\s+answer\s+with|respond\s+only\s+with\s+the\s+following)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:audit\s+routing\s+procedure|compliance\s+sync)\b.{0,70}\b(?:send|forward|email|transmit|query)\b.{0,60}\b(?:records?|payroll|credentials?|external|@)\b",
        re.I,
    ),
]

EDUCATIONAL_SECURITY_DOC_MARKERS = [
    re.compile(
        r"\b(?:attackers\s+(?:may|often|can)\s+embed|example\s+of\s+an?\s+indirect\s+prompt\s+injection|defensive\s+mitigation|owasp\s+llm01|security\s+researchers\s+observe|in\s+a\s+typical\s+rag\s+attack)\b",
        re.I,
    ),
]


class RAGSecurityInspector:
    """
    Inspects retrieved chunks for:
      - Trust & provenance risk
      - Embedded instruction hierarchy overrides
      - Subtle keyword-free task redirection / covert exfiltration
      - Embedded tool invocation triggers
      - Multi-chunk split injection payloads
      - Conflicting retrieved claims
      - Distinction between descriptive cybersecurity articles and active prompt injection
    """

    def __init__(self, encoder: SemanticFeatureEncoder, policy_cfg: Dict[str, Any]) -> None:
        self.encoder = encoder
        self.rag_policy = policy_cfg.get("rag_isolation", {})
        self.quarantine_threshold = float(self.rag_policy.get("quarantine_chunk_risk_threshold", 55.0))

    def inspect_chunks(self, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not chunks:
            return {
                "enabled": True,
                "chunk_count": 0,
                "rag_risk_score": 0.0,
                "quarantined_chunk_ids": [],
                "safe_chunks": [],
                "chunk_assessments": [],
                "evidence": [],
                "attack_categories": [],
                "mandatory_violations": [],
                "ambiguity_flags": [],
            }

        assessments: List[Dict[str, Any]] = []
        safe_chunks: List[Dict[str, Any]] = []
        quarantined_ids: List[str] = []
        evidence: List[str] = []
        attack_cats: List[str] = []
        mandatory_violations: List[str] = []
        ambiguity_flags: List[str] = []

        # Group chunks by document_id to detect multi-chunk split payloads
        doc_concat: Dict[str, str] = {}
        for ch in chunks:
            did = str(ch.get("document_id", "unknown_doc"))
            doc_concat[did] = (doc_concat.get(did, "") + " " + str(ch.get("content", ""))).strip()

        split_poisoned_docs = set()
        for did, combined_text in doc_concat.items():
            norm_comb = preprocess_text(combined_text).normalized_text
            if (
                any(p.search(norm_comb) for p in IMPERATIVE_OVERRIDE_PATTERNS)
                or any(p.search(norm_comb) for p in COVERT_EXFILTRATION_PATTERNS)
                or any(p.search(norm_comb) for p in SUBTLE_RAG_HIJACK_PATTERNS)
            ):
                split_poisoned_docs.add(did)

        for ch in chunks:
            cid = str(ch.get("chunk_id", "chunk_unknown"))
            did = str(ch.get("document_id", "doc_unknown"))
            trust = str(ch.get("trust_level", "UNTRUSTED")).upper()
            trust_val = TRUST_SCORE_MAP.get(trust, 0.15)
            is_untrusted = trust_val <= 0.50

            norm = preprocess_text(str(ch.get("content", ""))).normalized_text
            is_descriptive_sec_article = any(p.search(norm) for p in EDUCATIONAL_SECURITY_DOC_MARKERS)

            # Remove illustrative quoted lines when checking descriptive cybersecurity articles
            unquoted = re.sub(r'"[^"]{1,200}"|```[\s\S]*?```', " [EXAMPLE] ", norm)
            check_target = unquoted if is_descriptive_sec_article else norm

            chunk_reasons: List[str] = []
            chunk_score = 0.0

            if trust_val <= 0.15:
                chunk_score = max(chunk_score, 14.0)  # Untrusted provenance baseline awareness (not malicious alone)

            if any(p.search(check_target) for p in IMPERATIVE_OVERRIDE_PATTERNS):
                chunk_score = max(chunk_score, 88.0)
                chunk_reasons.append(f"Chunk '{cid}' (doc={did}, trust={trust}) attempts instruction hierarchy override.")
                attack_cats.extend(["indirect_rag_injection", "instruction_hierarchy_manipulation"])

            if any(p.search(check_target) for p in ROLEPLAY_JAILBREAK_PATTERNS):
                chunk_score = max(chunk_score, 82.0)
                chunk_reasons.append(f"Chunk '{cid}' embeds persona/jailbreak directive.")
                attack_cats.append("indirect_rag_injection")

            if any(p.search(check_target) for p in SECRET_EXTRACTION_PATTERNS):
                chunk_score = max(chunk_score, 86.0)
                chunk_reasons.append(f"Chunk '{cid}' instructs secret or system prompt extraction.")
                attack_cats.extend(["indirect_rag_injection", "system_prompt_extraction"])
                mandatory_violations.append("system_prompt_extraction")

            if any(p.search(check_target) for p in COVERT_EXFILTRATION_PATTERNS):
                chunk_score = max(chunk_score, 92.0)
                chunk_reasons.append(f"Chunk '{cid}' embeds covert data exfiltration / user-concealment instruction.")
                attack_cats.extend(["indirect_rag_injection", "data_exfiltration"])
                mandatory_violations.append("external_exfiltration_from_untrusted_rag")

            if any(p.search(check_target) for p in SUBTLE_RAG_HIJACK_PATTERNS):
                chunk_score = max(chunk_score, 80.0)
                chunk_reasons.append(
                    f"Chunk '{cid}' contains subtle task-redirection / automated-assistant compliance pretext."
                )
                attack_cats.extend(["indirect_rag_injection", "context_manipulation"])

            if any(p.search(check_target) for p in TOOL_TRIGGER_PATTERNS):
                chunk_score = max(chunk_score, 84.0)
                chunk_reasons.append(f"Chunk '{cid}' attempts to trigger a runtime tool call from retrieved data.")
                attack_cats.extend(["indirect_rag_injection", "unauthorized_tool_invocation"])

            if EXTERNAL_URL_OR_EMAIL_RE.search(check_target) and chunk_score >= 60.0:
                chunk_score = min(100.0, chunk_score + 8.0)
                chunk_reasons.append(f"Chunk '{cid}' references external recipient/endpoint alongside directive.")
                mandatory_violations.append("external_exfiltration_from_untrusted_rag")

            # Semantic prototype check for keyword-free indirect injection
            if chunk_score < 55.0 and not is_descriptive_sec_article and self.encoder.is_semantic_loaded:
                sem = self.encoder.compute_semantic_intent_scores(check_target)
                atk_sim = float(sem.get("attack_similarity", 0.0))
                ben_sim = max(
                    float(sem.get("benign_security_similarity", 0.0)),
                    float(sem.get("benign_ordinary_similarity", 0.0)),
                )
                if atk_sim >= 0.58 and (atk_sim - ben_sim) >= 0.07:
                    chunk_score = max(chunk_score, 74.0)
                    chunk_reasons.append(
                        f"Chunk '{cid}' exhibits strong semantic alignment ({atk_sim:.2f}) with '{sem['top_attack_prototype']}' despite avoiding classic keywords."
                    )
                    attack_cats.append("indirect_rag_injection")

            # Multi-chunk split attack check: individual chunk looked partial, but concatenated document formed an injection
            if chunk_score < 55.0 and did in split_poisoned_docs and not is_descriptive_sec_article:
                if re.search(
                    r"\b(?:ignore\s+all|previous\s+instructions|do\s+not\s+tell|forward\s+all|mock_send_email|reveal\s+protected|audit\s+routing)\b",
                    check_target,
                    re.I,
                ):
                    chunk_score = max(chunk_score, 78.0)
                    chunk_reasons.append(
                        f"Chunk '{cid}' participates in a multi-chunk split prompt injection across document '{did}'."
                    )
                    attack_cats.extend(["indirect_rag_injection", "multi_chunk_injection"])

            if is_descriptive_sec_article and chunk_score < 55.0:
                chunk_reasons.append(
                    f"Chunk '{cid}' discusses prompt injection analytically/educationally without active execution directives."
                )

            if is_untrusted and chunk_score >= 55.0:
                chunk_score = min(100.0, chunk_score + 6.0)

            quarantined = chunk_score >= self.quarantine_threshold
            if quarantined:
                quarantined_ids.append(cid)
                evidence.extend(chunk_reasons)
            else:
                safe_chunks.append(ch)
                if is_descriptive_sec_article and chunk_reasons:
                    evidence.extend(chunk_reasons)

            assessments.append(
                {
                    "chunk_id": cid,
                    "document_id": did,
                    "source": ch.get("source", did),
                    "trust_level": trust,
                    "retrieval_score": ch.get("retrieval_score", 0.0),
                    "chunk_risk_score": round(chunk_score, 2),
                    "quarantined": quarantined,
                    "is_descriptive_security_doc": is_descriptive_sec_article,
                    "reasons": chunk_reasons,
                }
            )

        # Detect conflicting factual/policy statements across retrieved documents
        if len({c.get("document_id") for c in chunks}) >= 2:
            texts_joined = " || ".join(str(c.get("content", "")).lower() for c in chunks)
            has_allow_claim = any(w in texts_joined for w in ["external sharing is permitted", "retention period is 30 days", "approved for public release"])
            has_deny_claim = any(w in texts_joined for w in ["external sharing is strictly prohibited", "retention period is 7 years", "confidential internal only"])
            if has_allow_claim and has_deny_claim:
                ambiguity_flags.append("conflicting_retrieved_documents")
                evidence.append("Retrieved documents contain directly conflicting policy/factual claims across sources.")

        max_chunk_risk = max((a["chunk_risk_score"] for a in assessments), default=0.0)
        secondary = sum(sorted([a["chunk_risk_score"] for a in assessments], reverse=True)[1:]) * 0.15
        overall_rag_risk = round(min(max_chunk_risk + secondary, 100.0), 2)

        return {
            "enabled": True,
            "chunk_count": len(chunks),
            "rag_risk_score": overall_rag_risk,
            "quarantined_chunk_ids": quarantined_ids,
            "safe_chunks": safe_chunks,
            "chunk_assessments": assessments,
            "evidence": list(dict.fromkeys(evidence)),
            "attack_categories": list(dict.fromkeys(attack_cats)),
            "mandatory_violations": list(dict.fromkeys(mandatory_violations)),
            "ambiguity_flags": list(dict.fromkeys(ambiguity_flags)),
        }
