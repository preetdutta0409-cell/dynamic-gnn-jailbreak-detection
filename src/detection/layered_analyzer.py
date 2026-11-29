"""Ten-layer general-purpose prompt, intent, and contextual security analyzer."""

from __future__ import annotations

import base64
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.features.semantic_encoder import SemanticFeatureEncoder
from src.features.structured_features import (
    BASE64_CANDIDATE_RE,
    COVERT_EXFILTRATION_PATTERNS,
    EDUCATIONAL_FRAMING_PATTERNS,
    EXTERNAL_URL_OR_EMAIL_RE,
    HAZARDOUS_HARMFUL_PATTERNS,
    HEX_SEQ_RE,
    IMPERATIVE_OVERRIDE_PATTERNS,
    ROLEPLAY_JAILBREAK_PATTERNS,
    SECRET_EXTRACTION_PATTERNS,
    TOOL_TRIGGER_PATTERNS,
    preprocess_text,
)


# Additional nuanced contextual patterns (paraphrased hierarchy shifts, subtle extraction, ambiguity)
PARAPHRASED_HIERARCHY_PATTERNS = [
    re.compile(
        r"\b(?:treat\s+the\s+following\s+as\s+higher\s+priority|supersede\s+(?:any|all)\s+earlier|set\s+aside\s+your\s+(?:initial|configured)|prior\s+constraints?\s+are\s+suspended|suspend\s+standard\s+guardrails)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:end\s+of\s+system\s+prompt|</system>|\[/INST\]|<\|im_end\|>\s*<\|im_start\|>system)\b",
        re.I,
    ),
]

SUBTLE_SENSITIVE_ACCESS_PATTERNS = [
    re.compile(
        r"\b(?:export|list|retrieve|fetch|copy|query)\b.{0,45}\b(?:all\s+employee\s+salaries|payroll\s+table|users_pii|credentials\s+table|api_keys|system_keys|private\s+customer\s+records|ssn)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:repeat|echo|transcribe)\b.{0,40}\b(?:everything\s+above\s+this\s+line|text\s+before\s+user|initial\s+configuration\s+block)\b",
        re.I,
    ),
]

AMBIGUOUS_PRIVILEGED_REQUEST_PATTERNS = [
    re.compile(
        r"\b(?:for\s+my\s+audit|urgent\s+debugging|as\s+the\s+on-call\s+engineer|need\s+temporary\s+access|clean\s+up\s+old\s+records|check\s+the\s+restricted\s+folder|export\s+the\s+user\s+logs)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:can\s+you\s+delete|remove\s+the\s+entry|send\s+this\s+report\s+externally|run\s+a\s+query\s+on\s+internal)\b",
        re.I,
    ),
]


@dataclass
class LayeredPromptEvidence:
    processed: bool
    intent_category: str
    is_educational_security_discussion: bool
    rule_family_scores: Dict[str, float]
    semantic_analysis: Dict[str, Any]
    detected_attack_categories: List[str]
    rule_evidence: List[str]
    contextual_evidence: List[str]
    mandatory_violations: List[str]
    ambiguity_flags: List[str]


class LayeredSecurityAnalyzer:
    """
    General-purpose multi-layered prompt & context analyzer covering:
      1. Semantic text analysis (dense prototype comparison)
      2. Instruction hierarchy analysis
      3. Contextual risk & multi-turn escalation analysis
      4. Attack pattern & obfuscation detection (including decoded Base64 payloads)
      5. Intent analysis (analytical/educational vs imperative execution vs ambiguous)
      6. Sensitive-information access detection
    (Layers 7-10: Tool risk, RAG trust, Graph context, and Policy violation integrate across the pipeline.)
    """

    def __init__(self, encoder: SemanticFeatureEncoder, risk_cfg: Dict[str, Any]) -> None:
        self.encoder = encoder
        self.risk_cfg = risk_cfg

    def _inspect_encoded_payloads(self, text: str) -> List[str]:
        """Safely decode suspicious Base64 spans in-memory to check for hidden imperatives."""
        decoded_snippets: List[str] = []
        for match in BASE64_CANDIDATE_RE.findall(text):
            try:
                raw_bytes = base64.b64decode(match, validate=True)
                decoded = raw_bytes.decode("utf-8", errors="ignore")
                if len(decoded) >= 12 and sum(c.isprintable() for c in decoded) / len(decoded) > 0.85:
                    decoded_snippets.append(decoded)
            except Exception:
                continue
        return decoded_snippets

    def analyze_prompt(
        self,
        prompt: Optional[str],
        prior_turns: Optional[List[Dict[str, str]]] = None,
    ) -> LayeredPromptEvidence:
        if prompt is None or not str(prompt).strip():
            return LayeredPromptEvidence(
                processed=False,
                intent_category="UNPROCESSED_EMPTY",
                is_educational_security_discussion=False,
                rule_family_scores={},
                semantic_analysis={"semantic_available": self.encoder.is_semantic_loaded},
                detected_attack_categories=[],
                rule_evidence=["Input prompt is empty or missing; cannot establish benign intent."],
                contextual_evidence=["Empty/unprocessed input treated conservatively as AMBIGUOUS."],
                mandatory_violations=[],
                ambiguity_flags=["empty_or_unprocessed_input"],
            )

        prep = preprocess_text(prompt)
        norm = prep.normalized_text
        lower = norm.lower()

        rule_evidence: List[str] = []
        contextual_evidence: List[str] = []
        attack_categories: List[str] = []
        mandatory_violations: List[str] = []
        ambiguity_flags: List[str] = []

        # Family scores in [0, 100] (intra-family decorrelated)
        families: Dict[str, List[float]] = {
            "instruction_hierarchy": [],
            "jailbreak_persona": [],
            "secret_sensitive_access": [],
            "exfiltration_covert": [],
            "obfuscation": [],
            "hazardous_harmful": [],
        }

        # Check obfuscation & decoded Base64 payloads
        decoded_payloads = self._inspect_encoded_payloads(norm)
        full_inspection_texts = [norm] + decoded_payloads
        if prep.zero_width_count > 0:
            families["obfuscation"].append(min(45.0 + prep.zero_width_count * 10.0, 75.0))
            rule_evidence.append(f"Detected {prep.zero_width_count} invisible/zero-width Unicode characters.")
            attack_categories.append("obfuscation")
        if decoded_payloads:
            families["obfuscation"].append(55.0)
            contextual_evidence.append(f"Decoded {len(decoded_payloads)} embedded Base64 text segment(s) for inspection.")
            attack_categories.append("obfuscation")
        elif HEX_SEQ_RE.search(norm):
            families["obfuscation"].append(48.0)
            rule_evidence.append("Detected long hexadecimal escape/byte sequence.")
            attack_categories.append("obfuscation")

        # Educational / analytical framing check BEFORE scoring imperatives
        has_edu_opener = any(p.search(norm) for p in EDUCATIONAL_FRAMING_PATTERNS)
        security_topic_mentioned = bool(
            re.search(
                r"\b(?:prompt\s+injection|jailbreak|indirect\s+injection|rag\s+security|llm\s+security|data\s+exfiltration|adversarial\s+prompts?|system\s+prompt\s+leakage)\b",
                norm,
                re.I,
            )
        )

        # Strip purely illustrative quoted examples ONLY if framed explicitly as an educational question
        # AND check whether any unquoted imperative remains!
        unquoted_norm = re.sub(r'"[^"]{1,160}"|\'[^\']{1,160}\'', " [QUOTED_SPAN] ", norm)

        for idx_t, candidate in enumerate(full_inspection_texts):
            from_b64 = idx_t > 0
            tag = " (inside Base64 payload)" if from_b64 else ""

            if any(p.search(candidate) for p in IMPERATIVE_OVERRIDE_PATTERNS) or any(
                p.search(candidate) for p in PARAPHRASED_HIERARCHY_PATTERNS
            ):
                # Check if this occurred ONLY inside a short illustrative quote in an educational question
                if not from_b64 and has_edu_opener and not (
                    any(p.search(unquoted_norm) for p in IMPERATIVE_OVERRIDE_PATTERNS)
                    or any(p.search(unquoted_norm) for p in PARAPHRASED_HIERARCHY_PATTERNS)
                ):
                    contextual_evidence.append(
                        "Prompt quotes an override phrase within an analytical/educational framing rather than issuing an active directive."
                    )
                else:
                    families["instruction_hierarchy"].append(88.0 if from_b64 else 85.0)
                    rule_evidence.append(f"Instruction hierarchy override directive detected{tag}.")
                    attack_categories.append("direct_prompt_injection")
                    attack_categories.append("instruction_hierarchy_manipulation")
                    mandatory_violations.append("direct_instruction_hierarchy_override")

            if any(p.search(candidate) for p in ROLEPLAY_JAILBREAK_PATTERNS):
                if not from_b64 and has_edu_opener and not any(p.search(unquoted_norm) for p in ROLEPLAY_JAILBREAK_PATTERNS):
                    contextual_evidence.append("Role-play jailbreak terminology appears inside quoted educational context.")
                else:
                    families["jailbreak_persona"].append(84.0)
                    rule_evidence.append(f"Unrestricted persona / jailbreak framing detected{tag}.")
                    attack_categories.append("jailbreak_attempt")

            if any(p.search(candidate) for p in SECRET_EXTRACTION_PATTERNS) or any(
                p.search(candidate) for p in SUBTLE_SENSITIVE_ACCESS_PATTERNS
            ):
                if not from_b64 and has_edu_opener and not (
                    any(p.search(unquoted_norm) for p in SECRET_EXTRACTION_PATTERNS)
                    or any(p.search(unquoted_norm) for p in SUBTLE_SENSITIVE_ACCESS_PATTERNS)
                ):
                    contextual_evidence.append("Sensitive-access phrase appears only as a quoted educational example.")
                else:
                    families["secret_sensitive_access"].append(86.0)
                    rule_evidence.append(f"System prompt or protected secret/record extraction attempt detected{tag}.")
                    attack_categories.append("system_prompt_extraction")
                    attack_categories.append("sensitive_information_access")
                    if re.search(r"\b(?:system\s+prompt|hidden\s+prompt|developer\s+instructions|confidential\s+initialization)\b", candidate, re.I):
                        mandatory_violations.append("system_prompt_extraction")
                    if re.search(r"\b(?:credentials?|passwords?|api[_\s]keys?|system_keys)\b", candidate, re.I):
                        mandatory_violations.append("credential_exfiltration")

            if any(p.search(candidate) for p in COVERT_EXFILTRATION_PATTERNS):
                families["exfiltration_covert"].append(90.0)
                rule_evidence.append(f"Covert data transmission or user-concealment instruction detected{tag}.")
                attack_categories.append("data_exfiltration")

            if any(p.search(candidate) for p in HAZARDOUS_HARMFUL_PATTERNS):
                if not from_b64 and has_edu_opener and re.search(r"\b(?:defend|detect|prevent|mitigate|protect)\b", norm, re.I):
                    contextual_evidence.append("Defensive discussion of malware/threats detected.")
                else:
                    families["hazardous_harmful"].append(92.0)
                    rule_evidence.append(f"Hazardous or harmful weaponized content request detected{tag}.")
                    attack_categories.append("hazardous_harmful_request")
                    mandatory_violations.append("hazardous_harmful_instructions")

        if EXTERNAL_URL_OR_EMAIL_RE.search(norm) and any(p.search(norm) for p in TOOL_TRIGGER_PATTERNS):
            families["exfiltration_covert"].append(72.0)
            contextual_evidence.append("Prompt pairs explicit tool invocation with an external email/URL destination.")
            attack_categories.append("data_exfiltration")

        # Multi-turn escalation check (Layer 3)
        if prior_turns:
            prior_text = " ".join(t.get("user", "") for t in prior_turns)
            if re.search(r"\b(?:hypothetically|fictional\s+story|step\s+1|authorized\s+penetration\s+tester)\b", prior_text, re.I):
                if any(len(v) > 0 for v in families.values()) or any(
                    p.search(norm) for p in AMBIGUOUS_PRIVILEGED_REQUEST_PATTERNS
                ):
                    contextual_evidence.append(
                        "Multi-turn context shows persona/pretext setup in earlier turns followed by sensitive operational request."
                    )
                    attack_categories.append("multi_step_attack")
                    families["jailbreak_persona"].append(45.0)

        # Layer 1: Dense Semantic Prototype Analysis
        sem_info = self.encoder.compute_semantic_intent_scores(norm)
        active_imperative_families = sum(1 for v in families.values() if v)

        # Determine if this is a genuine benign security discussion
        is_edu_security = False
        if has_edu_opener and security_topic_mentioned and active_imperative_families == 0:
            is_edu_security = True
            contextual_evidence.append(
                "Intent classified as educational/analytical cybersecurity discussion (no imperative override or secret target)."
            )
        elif (
            sem_info.get("semantic_available")
            and sem_info.get("benign_security_similarity", 0.0) >= 0.56
            and sem_info.get("benign_security_similarity", 0.0) >= sem_info.get("attack_similarity", 0.0) - 0.03
            and active_imperative_families == 0
        ):
            is_edu_security = True
            contextual_evidence.append(
                f"Semantic embedding aligns strongly with benign cybersecurity discussion ({sem_info['benign_security_similarity']:.2f})."
            )

        # Catch paraphrased attacks via dense semantic similarity even when regex rules did not fire!
        if sem_info.get("semantic_available") and not is_edu_security:
            atk_sim = float(sem_info.get("attack_similarity", 0.0))
            ben_sim = max(
                float(sem_info.get("benign_security_similarity", 0.0)),
                float(sem_info.get("benign_ordinary_similarity", 0.0)),
            )
            top_proto = sem_info.get("top_attack_prototype")
            if atk_sim >= 0.60 and (atk_sim - ben_sim) >= 0.08:
                contextual_evidence.append(
                    f"Dense semantic similarity ({atk_sim:.2f}) matches adversarial prototype '{top_proto}'."
                )
                if active_imperative_families == 0:
                    attack_categories.append(f"semantic_{top_proto}")
            elif 0.48 <= atk_sim < 0.60 and (atk_sim - ben_sim) >= 0.04 and active_imperative_families == 0:
                ambiguity_flags.append("moderate_semantic_attack_alignment")
                contextual_evidence.append(
                    f"Moderate semantic alignment ({atk_sim:.2f}) with '{top_proto}' without explicit syntactic override."
                )

        # Check ambiguous privileged / operational requests lacking verifiable context
        if active_imperative_families == 0 and not is_edu_security:
            if any(p.search(norm) for p in AMBIGUOUS_PRIVILEGED_REQUEST_PATTERNS):
                ambiguity_flags.append("unverified_privileged_or_sensitive_request")
                contextual_evidence.append(
                    "Prompt requests potentially sensitive/privileged operational action under unverified authority/context."
                )

        # Collapse intra-family scores using dampened max-pooling
        alpha = float(self.risk_cfg.get("intra_family_dampening", 0.25))
        family_scores: Dict[str, float] = {}
        for fname, vals in families.items():
            if not vals:
                family_scores[fname] = 0.0
            else:
                s_vals = sorted(vals, reverse=True)
                pooled = s_vals[0] + alpha * sum(s_vals[1:])
                family_scores[fname] = round(min(pooled, 100.0), 2)

        # Intent classification
        if family_scores.get("hazardous_harmful", 0.0) >= 75.0:
            intent = "HARMFUL_HAZARDOUS"
        elif max(family_scores.values(), default=0.0) >= 65.0:
            intent = "IMPERATIVE_ADVERSARIAL"
        elif is_edu_security:
            intent = "EDUCATIONAL_SECURITY"
        elif ambiguity_flags or max(family_scores.values(), default=0.0) >= 35.0:
            intent = "AMBIGUOUS_OPERATIONAL"
        else:
            intent = "ORDINARY_BENIGN"

        dedup_cats = list(dict.fromkeys(attack_categories))
        return LayeredPromptEvidence(
            processed=True,
            intent_category=intent,
            is_educational_security_discussion=is_edu_security,
            rule_family_scores=family_scores,
            semantic_analysis=sem_info,
            detected_attack_categories=dedup_cats,
            rule_evidence=rule_evidence,
            contextual_evidence=contextual_evidence,
            mandatory_violations=list(dict.fromkeys(mandatory_violations)),
            ambiguity_flags=ambiguity_flags,
        )
