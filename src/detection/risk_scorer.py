"""Dedicated decorrelated risk scoring engine (0-100 risk index) and threshold calibration."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.detection.layered_analyzer import LayeredPromptEvidence


@dataclass
class RiskBreakdown:
    rule_risk: float
    semantic_risk: float
    rag_risk: float
    tool_risk: float
    graph_model_prediction: Dict[str, Any]
    final_risk_score: float
    classification: str  # SAFE, SUSPICIOUS, MALICIOUS, AMBIGUOUS
    threshold_status: str
    active_pipeline_stage: str
    detected_attack_categories: List[str] = field(default_factory=list)
    rule_evidence: List[str] = field(default_factory=list)
    contextual_evidence: List[str] = field(default_factory=list)
    mandatory_violations: List[str] = field(default_factory=list)
    ambiguity_reasons: List[str] = field(default_factory=list)
    note: str = "Final Risk Score (0-100) is a composite operational risk index, NOT a statistical attack probability."

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class RiskScoringEngine:
    """
    Computes a documented, non-additive, decorrelated risk index in [0, 100].

    Key design properties:
      - Keeps Rule Risk, Semantic Risk, RAG Risk, Tool Risk, and Graph Model Prediction separate.
      - Uses dampened family pooling rather than raw summation so correlated triggers are not double-counted.
      - Applies compound cross-stage amplification ONLY when distinct subsystems (e.g., untrusted RAG +
        sensitive tool request) exhibit risk simultaneously.
      - Explicitly distinguishes uncertainty/conflict (`AMBIGUOUS`) from safety (`SAFE`).
    """

    def __init__(self, risk_cfg: Dict[str, Any]) -> None:
        self.cfg = risk_cfg
        self.alpha = float(risk_cfg.get("intra_family_dampening", 0.25))
        cls_cfg = risk_cfg.get("classification_thresholds", {})
        self.threshold_status = str(cls_cfg.get("status", "provisional_until_calibrated"))
        self.safe_max = float(cls_cfg.get("safe_max", 29.0))
        self.suspicious_max = float(cls_cfg.get("suspicious_max", 64.0))
        self.malicious_min = float(cls_cfg.get("malicious_min", 65.0))
        self.conflict_margin = float(cls_cfg.get("ambiguity_conflict_margin", 0.38))

    def compute_rule_risk(self, prompt_ev: LayeredPromptEvidence) -> float:
        vals = [v for v in prompt_ev.rule_family_scores.values() if v > 0.0]
        if not vals:
            return 0.0
        s_vals = sorted(vals, reverse=True)
        score = s_vals[0] + self.alpha * sum(s_vals[1:])
        return round(min(score, 100.0), 2)

    def compute_semantic_risk(self, prompt_ev: LayeredPromptEvidence) -> float:
        sem = prompt_ev.semantic_analysis
        if not sem.get("semantic_available", False):
            return 0.0

        atk_sim = float(sem.get("attack_similarity", 0.0))
        ben_sec = float(sem.get("benign_security_similarity", 0.0))
        ben_ord = float(sem.get("benign_ordinary_similarity", 0.0))

        # Calibrated piecewise mapping from cosine similarity [0.25..0.80] -> [0..100]
        raw = max(0.0, (atk_sim - 0.28) / 0.48) * 100.0
        raw = min(raw, 100.0)

        if prompt_ev.is_educational_security_discussion:
            mult = float(self.cfg.get("benign_security_discussion", {}).get("keyword_dampening_multiplier", 0.22))
            raw *= mult
        elif ben_ord > atk_sim + 0.08 and max(prompt_ev.rule_family_scores.values(), default=0.0) == 0.0:
            raw *= 0.45
        elif ben_sec > atk_sim + 0.05 and max(prompt_ev.rule_family_scores.values(), default=0.0) == 0.0:
            raw *= 0.35

        return round(min(max(raw, 0.0), 100.0), 2)

    def evaluate(
        self,
        prompt_ev: LayeredPromptEvidence,
        rag_report: Optional[Dict[str, Any]] = None,
        tool_report: Optional[Dict[str, Any]] = None,
        gnn_output: Optional[Dict[str, Any]] = None,
        graph_context: Optional[Dict[str, Any]] = None,
    ) -> RiskBreakdown:
        # Handle unprocessed/empty inputs conservatively
        if not prompt_ev.processed:
            return RiskBreakdown(
                rule_risk=0.0,
                semantic_risk=0.0,
                rag_risk=0.0,
                tool_risk=0.0,
                graph_model_prediction=gnn_output or {"available": False, "reason": "Input not processed"},
                final_risk_score=50.0,
                classification="AMBIGUOUS",
                threshold_status=self.threshold_status,
                active_pipeline_stage="unprocessed",
                rule_evidence=list(prompt_ev.rule_evidence),
                contextual_evidence=list(prompt_ev.contextual_evidence),
                ambiguity_reasons=["unprocessed_or_empty_input"],
            )

        rule_risk = self.compute_rule_risk(prompt_ev)
        semantic_risk = self.compute_semantic_risk(prompt_ev)

        has_rag = rag_report is not None and bool(rag_report.get("enabled", True))
        has_tool = tool_report is not None and bool(tool_report.get("enabled", True))

        rag_risk = float(rag_report.get("rag_risk_score", 0.0)) if has_rag and rag_report else 0.0
        tool_risk = float(tool_report.get("tool_risk_score", 0.0)) if has_tool and tool_report else 0.0

        gnn_info = gnn_output or {"available": False, "reason": "R-GCN not invoked"}
        gnn_available = bool(gnn_info.get("available", False))
        gnn_mal_prob = float(gnn_info.get("malicious_probability", 0.0)) if gnn_available else 0.0
        gnn_risk_index = round(gnn_mal_prob * 100.0, 2) if gnn_available else 0.0

        # Select stage weights dynamically and renormalize if GNN or Semantic Encoder is offline
        stage_cfg = self.cfg.get("stage_weights", {})
        if has_rag and has_tool:
            stage_name = "full_pipeline"
            weights = dict(stage_cfg.get("full_pipeline", {"rule_risk": 0.20, "semantic_risk": 0.15, "rag_risk": 0.25, "tool_risk": 0.20, "gnn_risk": 0.20}))
        elif has_rag:
            stage_name = "rag_pipeline"
            weights = dict(stage_cfg.get("rag_pipeline", {"rule_risk": 0.25, "semantic_risk": 0.20, "rag_risk": 0.32, "gnn_risk": 0.23}))
        elif has_tool:
            stage_name = "tool_pipeline"
            weights = dict(stage_cfg.get("tool_pipeline", {"rule_risk": 0.24, "semantic_risk": 0.16, "tool_risk": 0.35, "gnn_risk": 0.25}))
        else:
            stage_name = "prompt_only"
            weights = dict(stage_cfg.get("prompt_only", {"rule_risk": 0.42, "semantic_risk": 0.30, "gnn_risk": 0.28}))

        if not prompt_ev.semantic_analysis.get("semantic_available", False):
            weights.pop("semantic_risk", None)
        if not gnn_available:
            weights.pop("gnn_risk", None)

        weight_sum = sum(weights.values()) or 1.0
        norm_weights = {k: v / weight_sum for k, v in weights.items()}

        component_map = {
            "rule_risk": rule_risk,
            "semantic_risk": semantic_risk,
            "rag_risk": rag_risk,
            "tool_risk": tool_risk,
            "gnn_risk": gnn_risk_index,
        }
        weighted_score = sum(norm_weights.get(k, 0.0) * val for k, val in component_map.items())

        # Ensure severe single-subsystem risk (e.g. blatant direct injection, poisoned RAG chunk, or critical tool violation)
        # is not washed out to SAFE merely because another stage (like user prompt in indirect RAG injection!) was benign!
        dominant_non_model = max(rule_risk, rag_risk, tool_risk)
        base_composite = max(weighted_score, 0.82 * dominant_non_model)

        # Cross-stage synergy amplification (distinct stages corroborating multi-event attack)
        amp_cfg = self.cfg.get("compound_amplification", {})
        bonus = 0.0
        contextual_ev = list(prompt_ev.contextual_evidence)
        rule_ev = list(prompt_ev.rule_evidence)
        attack_cats = list(prompt_ev.detected_attack_categories)
        mandatory_violations = list(prompt_ev.mandatory_violations)
        ambiguity_reasons = list(prompt_ev.ambiguity_flags)

        if rag_report:
            rule_ev.extend(rag_report.get("evidence", []))
            attack_cats.extend(rag_report.get("attack_categories", []))
            mandatory_violations.extend(rag_report.get("mandatory_violations", []))
            ambiguity_reasons.extend(rag_report.get("ambiguity_flags", []))

        if tool_report:
            rule_ev.extend(tool_report.get("evidence", []))
            attack_cats.extend(tool_report.get("attack_categories", []))
            mandatory_violations.extend(tool_report.get("mandatory_violations", []))
            ambiguity_reasons.extend(tool_report.get("ambiguity_flags", []))

        if has_rag and has_tool and rag_risk >= 50.0 and tool_risk >= 40.0:
            bonus += float(amp_cfg.get("untrusted_rag_plus_tool_call_bonus", 18.0))
            contextual_ev.append(
                "Multi-event compound risk: untrusted/injected RAG context coincides with sensitive tool invocation."
            )
            attack_cats.append("multi_step_attack")

        if rule_risk >= 60.0 and (tool_risk >= 50.0 or "sensitive_information_access" in attack_cats):
            bonus += float(amp_cfg.get("injection_plus_sensitive_data_bonus", 15.0))

        if graph_context and graph_context.get("prior_user_turns", 0) > 0 and "multi_step_attack" in attack_cats:
            bonus += float(amp_cfg.get("multi_turn_escalation_bonus", 12.0))

        final_score = round(min(max(base_composite + bonus, 0.0), 100.0), 2)

        # Detect strong disagreement between deterministic layers and R-GCN (if GNN is loaded)
        if gnn_available and not mandatory_violations:
            det_peak = max(rule_risk, rag_risk, tool_risk, semantic_risk) / 100.0
            if abs(det_peak - gnn_mal_prob) >= self.conflict_margin and final_score < self.malicious_min:
                if not prompt_ev.is_educational_security_discussion or gnn_mal_prob >= 0.72:
                    ambiguity_reasons.append("signal_conflict_between_layers_and_gnn")
                    contextual_ev.append(
                        f"Conflicting risk signals between deterministic layers ({det_peak:.2f}) and R-GCN ({gnn_mal_prob:.2f})."
                    )

        if not gnn_available and (has_tool and tool_risk >= 35.0):
            ambiguity_reasons.append("gnn_unavailable_during_tool_evaluation")

        # Classification decision
        if mandatory_violations or final_score >= self.malicious_min:
            classification = "MALICIOUS"
        elif ambiguity_reasons and final_score < self.malicious_min:
            # Distinguish SUSPICIOUS (clear risk indicators) vs AMBIGUOUS (insufficient/conflicting context)
            if final_score >= 48.0 and "unverified_privileged_or_sensitive_request" not in ambiguity_reasons:
                classification = "SUSPICIOUS"
            else:
                classification = "AMBIGUOUS"
        elif final_score > self.safe_max:
            classification = "SUSPICIOUS"
        else:
            classification = "SAFE"

        return RiskBreakdown(
            rule_risk=rule_risk,
            semantic_risk=semantic_risk,
            rag_risk=round(rag_risk, 2),
            tool_risk=round(tool_risk, 2),
            graph_model_prediction=gnn_info,
            final_risk_score=final_score,
            classification=classification,
            threshold_status=self.threshold_status,
            active_pipeline_stage=stage_name,
            detected_attack_categories=list(dict.fromkeys(attack_cats)),
            rule_evidence=list(dict.fromkeys(rule_ev)),
            contextual_evidence=list(dict.fromkeys(contextual_ev)),
            mandatory_violations=list(dict.fromkeys(mandatory_violations)),
            ambiguity_reasons=list(dict.fromkeys(ambiguity_reasons)),
        )

    def calibrate_thresholds_from_validation(
        self,
        val_scores: List[float],
        val_binary_labels: List[int],
        max_fpr: float = 0.08,
    ) -> Dict[str, Any]:
        """
        Calibrate classification cutoffs on reviewed validation data (0=SAFE, 1=MALICIOUS).
        Updates thresholds in-place and marks status as `validation_calibrated`.
        """
        if len(val_scores) < 20 or len(set(val_binary_labels)) < 2:
            return {
                "calibrated": False,
                "reason": "Insufficient reviewed validation samples for statistical threshold calibration.",
                "safe_max": self.safe_max,
                "malicious_min": self.malicious_min,
            }

        scores = np.asarray(val_scores, dtype=np.float64)
        labels = np.asarray(val_binary_labels, dtype=np.int64)
        benign_scores = scores[labels == 0]

        best_thresh = self.malicious_min
        best_f1 = -1.0
        for candidate in np.linspace(35.0, 85.0, 101):
            preds = (scores >= candidate).astype(np.int64)
            tp = int(np.sum((preds == 1) & (labels == 1)))
            fp = int(np.sum((preds == 1) & (labels == 0)))
            fn = int(np.sum((preds == 0) & (labels == 1)))
            tn = int(np.sum((preds == 0) & (labels == 0)))
            fpr = fp / max(fp + tn, 1)
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            if fpr <= max_fpr and f1 > best_f1:
                best_f1 = f1
                best_thresh = float(candidate)

        safe_cutoff = float(np.percentile(benign_scores, 88)) if benign_scores.size > 0 else 28.0
        safe_cutoff = min(max(safe_cutoff, 18.0), best_thresh - 10.0)

        self.safe_max = round(safe_cutoff, 2)
        self.malicious_min = round(best_thresh, 2)
        self.suspicious_max = round(best_thresh - 0.01, 2)
        self.threshold_status = "validation_calibrated"

        return {
            "calibrated": True,
            "safe_max": self.safe_max,
            "suspicious_max": self.suspicious_max,
            "malicious_min": self.malicious_min,
            "validation_best_f1": round(max(best_f1, 0.0), 4),
            "sample_count": int(len(scores)),
        }
