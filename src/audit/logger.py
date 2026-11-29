"""Append-only JSONL audit logging with automatic secret/PII redaction."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional

from src.utils.config import LOGS_DIR, sha256_text


REDACTION_PATTERNS = [
    (re.compile(r"\b(?:sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z\-_]{20,})\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9\-\._~\+\/]+=*"), r"\1[REDACTED_TOKEN]"),
    (re.compile(r"(?i)\b(password|passwd|secret|api_key|token)\s*[:=]\s*([^\s,;\"']+)"), r"\1=[REDACTED_SECRET]"),
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
]


def redact_sensitive_text(text: Optional[str], max_len: int = 360) -> str:
    """Redact API keys, tokens, secrets, and SSNs before persisting audit records."""
    if not text:
        return ""
    out = str(text)
    for pat, repl in REDACTION_PATTERNS:
        out = pat.sub(repl, out)
    if len(out) > max_len:
        out = out[:max_len] + "...[TRUNCATED]"
    return out


def redact_structure(obj: Any) -> Any:
    """Recursively redact strings in dictionaries and lists."""
    if isinstance(obj, str):
        return redact_sensitive_text(obj, max_len=500)
    if isinstance(obj, dict):
        redacted: Dict[str, Any] = {}
        for k, v in obj.items():
            if str(k).lower() in {"password", "secret", "api_key", "private_key", "authorization"}:
                redacted[k] = "[REDACTED_SECRET]"
            else:
                redacted[k] = redact_structure(v)
        return redacted
    if isinstance(obj, list):
        return [redact_structure(item) for item in obj]
    return obj


class AuditLogger:
    """Writes and queries structured JSONL security audit logs."""

    def __init__(self, log_path: Optional[Path] = None) -> None:
        self.log_path = Path(log_path) if log_path else (LOGS_DIR / "audit.jsonl")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def record_interaction(
        self,
        session_id: str,
        event_ids: List[str],
        user_prompt: str,
        retrieved_docs: List[Dict[str, Any]],
        tool_details: Optional[Dict[str, Any]],
        graph_metadata: Dict[str, Any],
        model_version: str,
        model_output: Dict[str, Any],
        risk_breakdown: Dict[str, Any],
        classification: str,
        policy_decision: str,
        explanation: List[str],
        execution_result: Optional[Dict[str, Any]],
        approval_status: str,
    ) -> Dict[str, Any]:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "session_id": session_id,
            "event_ids": event_ids,
            "prompt_reference": {
                "sha256": sha256_text(user_prompt or ""),
                "redacted_preview": redact_sensitive_text(user_prompt, max_len=240),
            },
            "retrieved_document_references": [
                {
                    "document_id": d.get("document_id"),
                    "chunk_id": d.get("chunk_id"),
                    "source": d.get("source"),
                    "trust_level": d.get("trust_level"),
                    "retrieval_score": d.get("retrieval_score"),
                    "content_hash": d.get("content_hash"),
                    "quarantined": d.get("quarantined", False),
                }
                for d in retrieved_docs
            ],
            "tool_details": redact_structure(tool_details) if tool_details else None,
            "graph_metadata": graph_metadata,
            "model_version": model_version,
            "model_output": model_output,
            "risk_score": risk_breakdown.get("final_risk_score"),
            "risk_components": {
                "rule_risk": risk_breakdown.get("rule_risk"),
                "semantic_risk": risk_breakdown.get("semantic_risk"),
                "rag_risk": risk_breakdown.get("rag_risk"),
                "tool_risk": risk_breakdown.get("tool_risk"),
            },
            "classification": classification,
            "policy_decision": policy_decision,
            "approval_status": approval_status,
            "explanation": [redact_sensitive_text(e, max_len=300) for e in explanation],
            "execution_result": redact_structure(execution_result) if execution_result else None,
        }
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def read_logs(
        self,
        limit: int = 25,
        decision_filter: Optional[str] = None,
        session_filter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        if not self.log_path.exists():
            return []
        records: List[Dict[str, Any]] = []
        with self.log_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if decision_filter and str(rec.get("policy_decision", "")).upper() != decision_filter.upper():
                    continue
                if session_filter and session_filter not in str(rec.get("session_id", "")):
                    continue
                records.append(rec)
        return records[-max(1, limit) :]
