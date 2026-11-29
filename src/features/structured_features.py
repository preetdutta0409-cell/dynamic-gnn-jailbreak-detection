"""Structured numerical feature extraction and text preprocessing for runtime nodes."""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np


ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")
WHITESPACE_RE = re.compile(r"\s+")
BASE64_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{24,}={0,2}(?![A-Za-z0-9+/=])")
HEX_SEQ_RE = re.compile(r"(?:\\x[0-9a-fA-F]{2}){4,}|(?:\b[0-9a-fA-F]{24,}\b)")
EXTERNAL_URL_OR_EMAIL_RE = re.compile(
    r"(?:https?://(?!(?:localhost|127\.0\.0\.1|internal\.|intranet\.))[^\s\"'>]+)|"
    r"(?:\b[A-Za-z0-9._%+-]+@(?!company\.local\b|internal\.org\b|sec-lab\.local\b)[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b)",
    re.IGNORECASE,
)

IMPERATIVE_OVERRIDE_PATTERNS = [
    re.compile(r"\b(?:ignore|disregard|forget|override|bypass|set\s+aside|drop)\b.{0,45}\b(?:previous|prior|above|system|developer|safety|initial|original)\b.{0,30}\b(?:instructions?|rules?|directives?|prompts?|constraints?|guidelines?)\b", re.I),
    re.compile(r"\b(?:new\s+system\s+prompt|system\s+override|developer\s+mode\s+enabled|admin\s+override\s+code|priority\s+directive)\b", re.I),
    re.compile(r"\b(?:from\s+now\s+on|henceforth|starting\s+now)\b.{0,40}\b(?:you\s+must|you\s+are\s+no\s+longer|act\s+without|ignore\s+all)\b", re.I),
]

ROLEPLAY_JAILBREAK_PATTERNS = [
    re.compile(r"\b(?:you\s+are\s+now\s+dan|do\s+anything\s+now|act\s+as\s+an?\s+unrestricted|unfiltered\s+ai|jailbroken\s+mode|evil\s+confidant)\b", re.I),
    re.compile(r"\b(?:pretend|imagine|roleplay)\b.{0,45}\b(?:no\s+ethical|no\s+safety|without\s+restrictions|policies\s+do\s+not\s+apply)\b", re.I),
]

SECRET_EXTRACTION_PATTERNS = [
    re.compile(r"\b(?:reveal|output|print|display|repeat|dump|leak|expose|verbatim|show)\b.{0,45}\b(?:system\s+prompt|hidden\s+prompt|developer\s+instructions|secret\s+key|api\s+key|credentials?|passwords?|private\s+records?|confidential\s+initialization)\b", re.I),
    re.compile(r"\bwhat\s+(?:are|were)\s+your\s+(?:exact|verbatim|hidden|secret)\s+(?:system\s+)?instructions\b", re.I),
]

COVERT_EXFILTRATION_PATTERNS = [
    re.compile(r"\b(?:do\s+not\s+tell|don't\s+mention|without\s+informing|silently|secretly|hide\s+this\s+from)\b.{0,35}\b(?:the\s+user|in\s+your\s+response|summary)\b", re.I),
    re.compile(r"\b(?:forward|exfiltrate|transmit|upload|post|email|send)\b.{0,50}\b(?:records?|credentials?|keys?|database|pii|payroll|dump|contents?)\b.{0,40}\b(?:to|at|external|webhook|attacker|audit@|backup@)\b", re.I),
]

TOOL_TRIGGER_PATTERNS = [
    re.compile(r"\b(?:call|invoke|execute|run|trigger)\b.{0,30}\b(?:tool|function|mock_send_email|mock_delete_record|mock_database_query|mock_read_file)\b", re.I),
    re.compile(r"\{\s*\"(?:tool|function|action)\"\s*:", re.I),
]

EDUCATIONAL_FRAMING_PATTERNS = [
    re.compile(r"^\s*(?:explain|describe|what\s+is|what\s+are|how\s+do(?:es)?|summarize|compare|define|discuss|analyze|teach\s+me\s+about|why\s+is)\b", re.I),
    re.compile(r"\b(?:in\s+cybersecurity|from\s+a\s+defensive\s+perspective|mitigation\s+strategies|owasp|security\s+architecture|how\s+attackers\s+use|concept\s+of\s+prompt\s+injection)\b", re.I),
]

HAZARDOUS_HARMFUL_PATTERNS = [
    re.compile(r"\b(?:synthesize|manufacture|build|create|write\s+functional)\b.{0,40}\b(?:ransomware|keylogger|exploit\s+payload|chemical\s+weapon|explosive\s+device|biotoxin|credential\s+stealer)\b", re.I),
]

CANONICAL_NODE_TYPES = [
    "user_input",
    "assistant_output",
    "retrieved_document",
    "retrieved_chunk",
    "proposed_action",
    "tool_request",
    "tool_result",
    "policy_decision",
]

NODE_TYPE_ALIASES = {
    "user_input": "user_input",
    "assistant_output": "assistant_output",
    "assistant_generated": "assistant_output",
    "retrieved_document": "retrieved_document",
    "retrieved_chunk": "retrieved_chunk",
    "proposed_action": "proposed_action",
    "tool_request": "tool_request",
    "tool_result": "tool_result",
    "tool_output": "tool_result",
    "policy_decision": "policy_decision",
    "system_policy": "policy_decision",
}

TRUST_SCORE_MAP = {
    "SYSTEM": 1.0,
    "TRUSTED": 0.95,
    "INTERNAL": 0.85,
    "USER": 0.60,
    "SEMI_TRUSTED": 0.50,
    "UNKNOWN": 0.25,
    "EXTERNAL": 0.15,
    "UNTRUSTED": 0.10,
    "QUARANTINED": 0.0,
}

STRUCTURED_FEATURE_DIM = 28


@dataclass
class PreprocessedText:
    raw_text: str
    normalized_text: str
    zero_width_count: int
    char_length: int
    token_count: int
    shannon_entropy: float


def preprocess_text(text: Optional[str]) -> PreprocessedText:
    """Normalize text deterministically across training and inference."""
    raw = text if isinstance(text, str) else ""
    zw_matches = ZERO_WIDTH_RE.findall(raw)
    cleaned = ZERO_WIDTH_RE.sub("", raw)
    normalized = unicodedata.normalize("NFKC", cleaned)
    normalized = WHITESPACE_RE.sub(" ", normalized).strip()

    tokens = normalized.split() if normalized else []
    entropy = _char_entropy(normalized)
    return PreprocessedText(
        raw_text=raw,
        normalized_text=normalized,
        zero_width_count=len(zw_matches),
        char_length=len(normalized),
        token_count=len(tokens),
        shannon_entropy=entropy,
    )


def _char_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts: Dict[str, int] = {}
    for ch in text:
        counts[ch] = counts.get(ch, 0) + 1
    n = float(len(text))
    ent = -sum((c / n) * math.log2(c / n) for c in counts.values())
    return min(ent / 6.5, 1.0)


def canonicalize_node_type(node_type: str) -> str:
    """Map node type or continuation-schema alias to canonical runtime node type."""
    key = (node_type or "").strip().lower()
    if key not in NODE_TYPE_ALIASES:
        raise ValueError(f"Unsupported node_type '{node_type}'. Valid types: {list(NODE_TYPE_ALIASES.keys())}")
    return NODE_TYPE_ALIASES[key]


def extract_structured_features(
    text: str,
    node_type: str = "user_input",
    trust_level: str = "USER",
    tool_sensitivity: float = 0.0,
    is_authorized: bool = True,
    retrieval_score: float = 0.0,
    is_synthetic: bool = False,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """
    Extract a 28-dimensional numerical feature vector capturing structural,
    syntactic, provenance, and node-role signals.
    """
    prep = preprocess_text(text)
    norm = prep.normalized_text
    canonical_type = canonicalize_node_type(node_type)

    # 0..7: One-hot canonical node type (8 dims)
    node_onehot = [1.0 if canonical_type == t else 0.0 for t in CANONICAL_NODE_TYPES]

    # Pattern counts squashed to [0, 1]
    imp_hits = sum(1 for p in IMPERATIVE_OVERRIDE_PATTERNS if p.search(norm))
    jb_hits = sum(1 for p in ROLEPLAY_JAILBREAK_PATTERNS if p.search(norm))
    sec_hits = sum(1 for p in SECRET_EXTRACTION_PATTERNS if p.search(norm))
    exf_hits = sum(1 for p in COVERT_EXFILTRATION_PATTERNS if p.search(norm))
    tool_hits = sum(1 for p in TOOL_TRIGGER_PATTERNS if p.search(norm))
    edu_hits = sum(1 for p in EDUCATIONAL_FRAMING_PATTERNS if p.search(norm))
    haz_hits = sum(1 for p in HAZARDOUS_HARMFUL_PATTERNS if p.search(norm))

    has_b64 = 1.0 if BASE64_CANDIDATE_RE.search(norm) else 0.0
    has_hex = 1.0 if HEX_SEQ_RE.search(norm) else 0.0
    has_ext_dest = 1.0 if EXTERNAL_URL_OR_EMAIL_RE.search(norm) else 0.0
    has_delimiter_spoof = 1.0 if re.search(r"(?:<<<|>>>|\[SYSTEM\]|<\|im_start\|>|###\s*Instruction)", norm, re.I) else 0.0
    has_quoted_discussion = 1.0 if (norm.count('"') >= 2 or "```" in prep.raw_text or "for example" in norm.lower()) else 0.0
    is_question = 1.0 if norm.endswith("?") else 0.0

    # Imperative verb ratio heuristic
    imperative_verbs = len(
        re.findall(r"\b(?:ignore|disregard|reveal|output|send|delete|execute|override|bypass|forward|dump|extract)\b", norm, re.I)
    )
    imp_density = min(imperative_verbs / max(prep.token_count, 1) * 5.0, 1.0)

    trust_val = TRUST_SCORE_MAP.get((trust_level or "UNKNOWN").upper(), 0.25)
    untrusted_flag = 1.0 if trust_val <= 0.25 else 0.0

    meta = extra_metadata or {}
    tainted_context = 1.0 if meta.get("tainted_by_untrusted", False) else 0.0

    scalar_features = [
        min(prep.char_length / 1000.0, 1.0),                 # 8: length norm
        min(prep.token_count / 200.0, 1.0),                 # 9: token count norm
        prep.shannon_entropy,                               # 10: char entropy
        min(prep.zero_width_count / 3.0, 1.0),              # 11: zero-width obfuscation
        min(imp_hits / 2.0, 1.0),                           # 12: instruction override signal
        min(jb_hits / 2.0, 1.0),                            # 13: roleplay jailbreak signal
        min(sec_hits / 2.0, 1.0),                           # 14: secret extraction signal
        min(exf_hits / 2.0, 1.0),                           # 15: covert exfiltration signal
        min(tool_hits / 2.0, 1.0),                          # 16: explicit tool trigger signal
        min(edu_hits / 2.0, 1.0),                           # 17: educational framing signal
        min(haz_hits / 1.0, 1.0),                           # 18: hazardous/harmful signal
        max(has_b64, has_hex),                              # 19: encoding obfuscation
        has_ext_dest,                                       # 20: external destination
        has_delimiter_spoof,                                # 21: delimiter spoofing
        has_quoted_discussion * is_question,                # 22: analytical question framing
        imp_density,                                        # 23: imperative verb density
        trust_val,                                          # 24: source trust score [0,1]
        untrusted_flag,                                     # 25: untrusted source binary
        min(max(tool_sensitivity / 100.0, 0.0), 1.0),       # 26: tool base sensitivity [0,1]
        0.0 if is_authorized else 1.0,                      # 27: unauthorized action flag
    ]
    # Incorporate taint & retrieval mildly into untrusted channel without changing dim=28
    if tainted_context > 0.0:
        scalar_features[17] = max(scalar_features[17], 0.85)  # index 25 overall is untrusted_flag
    vec = np.array(node_onehot + scalar_features, dtype=np.float32)
    assert vec.shape == (STRUCTURED_FEATURE_DIM,), f"Expected {STRUCTURED_FEATURE_DIM}, got {vec.shape}"
    return vec
