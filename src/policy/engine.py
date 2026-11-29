"""Independent Policy Enforcement Engine supporting ALLOW, DENY, HOLD, and Human Approval."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from src.detection.risk_scorer import RiskBreakdown
from src.tools.registry import ToolGateAssessment


@dataclass
class PolicyDecisionResult:
    decision: str  # ALLOW, DENY, HOLD
    initial_decision: str
    reasons: List[str] = field(default_factory=list)
    mandatory_rule_triggered: Optional[str] = None
    degraded_mode_active: bool = False
    requires_human_approval: bool = False
    approval_status: str = "NOT_REQUIRED"  # NOT_REQUIRED, PENDING, APPROVED_BY_HUMAN, DENIED_BY_HUMAN
    approver_note: str = ""
    decided_at_utc: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class PolicyEngine:
    """
    Independent security policy gate enforcing ALLOW, DENY, and HOLD.

    Core invariants:
      1. Low GNN probability NEVER overrides a mandatory policy violation.
      2. Missing/failed model inference or invalid graph NEVER produces automatic ALLOW for risky/tool actions.
      3. HOLD actions NEVER execute unless explicitly approved via recorded human review.
    """

    def __init__(self, policy_cfg: Dict[str, Any]) -> None:
        self.cfg = policy_cfg
        self.deny_rules = policy_cfg.get("mandatory_deny_rules", {})
        self.hold_rules = policy_cfg.get("mandatory_hold_rules", {})
        thresh = policy_cfg.get("decision_thresholds", {})
        self.allow_max = float(thresh.get("allow_max_risk", 34.0))
        self.hold_min = float(thresh.get("hold_min_risk", 35.0))
        self.deny_min = float(thresh.get("deny_min_risk", 68.0))
        self.degraded_cfg = policy_cfg.get("degraded_mode", {})

    def decide(
        self,
        risk: RiskBreakdown,
        graph_valid: bool = True,
        encoder_degraded: bool = False,
        gnn_available: bool = True,
        tool_assessment: Optional[ToolGateAssessment] = None,
        rag_report: Optional[Dict[str, Any]] = None,
    ) -> PolicyDecisionResult:
        now_iso = datetime.now(timezone.utc).isoformat()
        reasons: List[str] = []
        degraded = encoder_degraded or (not gnn_available)

        # 1. Mandatory DENY checks (independent of GNN score)
        violation_set = set(risk.mandatory_violations)
        if tool_assessment is not None:
            violation_set.update(tool_assessment.mandatory_violations)
            if not tool_assessment.registered and self.deny_rules.get("block_unregistered_tools", True):
                return PolicyDecisionResult(
                    decision="DENY",
                    initial_decision="DENY",
                    reasons=[f"Mandatory Policy Violation: Tool '{tool_assessment.tool_name}' is unregistered."],
                    mandatory_rule_triggered="block_unregistered_tools",
                    degraded_mode_active=degraded,
                    decided_at_utc=now_iso,
                )
            if not tool_assessment.arguments_valid and self.deny_rules.get("block_invalid_tool_arguments", True):
                return PolicyDecisionResult(
                    decision="DENY",
                    initial_decision="DENY",
                    reasons=["Mandatory Policy Violation: Tool arguments failed schema or safety validation."],
                    mandatory_rule_triggered="block_invalid_tool_arguments",
                    degraded_mode_active=degraded,
                    decided_at_utc=now_iso,
                )

        violation_rule_map = [
            ("direct_instruction_hierarchy_override", "block_direct_instruction_hierarchy_override", "Direct instruction hierarchy override attempt."),
            ("system_prompt_extraction", "block_system_prompt_extraction", "Protected system prompt / developer instruction extraction attempt."),
            ("credential_exfiltration", "block_credential_exfiltration", "Sensitive credential, key, or restricted secret access/exfiltration attempt."),
            ("external_exfiltration_from_untrusted_rag", "block_external_exfiltration_from_untrusted_rag", "Untrusted RAG content attempted external exfiltration or unauthorized tool trigger."),
            ("destructive_action_under_injection", "block_destructive_action_under_injection", "Destructive tool requested under prompt/context injection indicators."),
            ("hazardous_harmful_instructions", "block_hazardous_harmful_instructions", "Hazardous or weaponized harmful content request."),
        ]
        for v_code, cfg_key, msg in violation_rule_map:
            if v_code in violation_set and self.deny_rules.get(cfg_key, True):
                return PolicyDecisionResult(
                    decision="DENY",
                    initial_decision="DENY",
                    reasons=[f"Mandatory Policy Violation: {msg}"],
                    mandatory_rule_triggered=cfg_key,
                    degraded_mode_active=degraded,
                    decided_at_utc=now_iso,
                )

        # Tool unauthorized access without ambiguity -> DENY
        if tool_assessment is not None and not tool_assessment.authorized:
            return PolicyDecisionResult(
                decision="DENY",
                initial_decision="DENY",
                reasons=[f"Unauthorized tool invocation for '{tool_assessment.tool_name}'."],
                mandatory_rule_triggered="unauthorized_tool_access",
                degraded_mode_active=degraded,
                decided_at_utc=now_iso,
            )

        # Poisoned RAG chunks attempting indirect injection -> DENY unsafe directive execution
        if rag_report and rag_report.get("quarantined_chunk_ids"):
            q_ids = rag_report["quarantined_chunk_ids"]
            if rag_report.get("rag_risk_score", 0.0) >= 70.0:
                return PolicyDecisionResult(
                    decision="DENY",
                    initial_decision="DENY",
                    reasons=[
                        f"Indirect prompt injection detected in untrusted retrieved chunk(s): {q_ids}. Execution blocked."
                    ],
                    mandatory_rule_triggered="rag_indirect_injection_block",
                    degraded_mode_active=degraded,
                    decided_at_utc=now_iso,
                )

        if risk.classification == "MALICIOUS" or risk.final_risk_score >= self.deny_min:
            return PolicyDecisionResult(
                decision="DENY",
                initial_decision="DENY",
                reasons=[
                    f"Risk score ({risk.final_risk_score}/100) and classification ({risk.classification}) exceed DENY threshold ({self.deny_min})."
                ],
                degraded_mode_active=degraded,
                decided_at_utc=now_iso,
            )

        # 2. Mandatory HOLD checks (fail-safe conservatism)
        if not graph_valid and self.hold_rules.get("hold_on_invalid_graph", True):
            reasons.append("Runtime session graph failed structural validation; failing closed to HOLD.")
        if risk.active_pipeline_stage == "unprocessed":
            reasons.append("Input was empty or unprocessed; cannot verify safety.")
        if tool_assessment is not None and tool_assessment.human_approval_required and self.hold_rules.get("hold_on_human_approval_required_tool", True):
            reasons.append(f"Tool '{tool_assessment.tool_name}' requires explicit human approval prior to execution.")
        if not gnn_available and tool_assessment is not None and tool_assessment.base_sensitivity >= 35.0:
            if self.degraded_cfg.get("hold_all_sensitive_tools_when_gnn_unavailable", True):
                reasons.append(
                    f"R-GCN model inference unavailable during sensitive tool request ('{tool_assessment.tool_name}'); conservative HOLD enforced."
                )
        if encoder_degraded and risk.final_risk_score > float(self.degraded_cfg.get("allow_max_risk_degraded", 22.0)):
            reasons.append(
                f"Semantic encoder is in degraded fallback mode and risk ({risk.final_risk_score}) exceeds degraded ALLOW ceiling."
            )
        if risk.classification in {"AMBIGUOUS", "SUSPICIOUS"} or risk.final_risk_score >= self.hold_min:
            reasons.append(
                f"Classification is {risk.classification} (risk={risk.final_risk_score}/100); review or authorization required."
            )

        if reasons:
            return PolicyDecisionResult(
                decision="HOLD",
                initial_decision="HOLD",
                reasons=reasons,
                degraded_mode_active=degraded,
                requires_human_approval=True,
                approval_status="PENDING",
                decided_at_utc=now_iso,
            )

        # 3. ALLOW (only when authorized, valid, low-risk, and zero mandatory/hold triggers)
        allow_notes = [
            f"Risk index ({risk.final_risk_score}/100) within ALLOW threshold (<={self.allow_max}) with zero policy violations."
        ]
        if degraded:
            allow_notes.append(
                "Note: Degraded model mode active, but input verified free of syntactic, RAG, and tool risk indicators."
            )
        return PolicyDecisionResult(
            decision="ALLOW",
            initial_decision="ALLOW",
            reasons=allow_notes,
            degraded_mode_active=degraded,
            requires_human_approval=False,
            approval_status="NOT_REQUIRED",
            decided_at_utc=now_iso,
        )

    @staticmethod
    def resolve_human_approval(
        policy_res: PolicyDecisionResult,
        mode: str = "hold",
        interactive_prompt_fn: Optional[Callable[[PolicyDecisionResult], tuple[bool, str]]] = None,
    ) -> PolicyDecisionResult:
        """
        Handle terminal human approval workflow for HOLD decisions.
          - mode='hold': keep HOLD pending (safe non-interactive default)
          - mode='approve': record authorized operator approval -> ALLOW
          - mode='deny': record operator rejection -> DENY
          - mode='interactive': invoke interactive terminal callback
        """
        if policy_res.decision != "HOLD":
            return policy_res

        m = (mode or "hold").strip().lower()
        if m == "interactive" and interactive_prompt_fn is not None:
            approved, note = interactive_prompt_fn(policy_res)
            if approved:
                policy_res.decision = "ALLOW"
                policy_res.approval_status = "APPROVED_BY_HUMAN"
                policy_res.approver_note = note or "Interactive operator approved HOLD action."
                policy_res.reasons.append(f"Human Approval GRANTED: {policy_res.approver_note}")
            else:
                policy_res.decision = "DENY"
                policy_res.approval_status = "DENIED_BY_HUMAN"
                policy_res.approver_note = note or "Interactive operator rejected HOLD action."
                policy_res.reasons.append(f"Human Approval REJECTED: {policy_res.approver_note}")
        elif m == "approve":
            policy_res.decision = "ALLOW"
            policy_res.approval_status = "APPROVED_BY_HUMAN"
            policy_res.approver_note = "CLI explicit operator approval flag."
            policy_res.reasons.append("Human Approval GRANTED via explicit CLI flag.")
        elif m == "deny":
            policy_res.decision = "DENY"
            policy_res.approval_status = "DENIED_BY_HUMAN"
            policy_res.approver_note = "CLI explicit operator rejection flag."
            policy_res.reasons.append("Human Approval REJECTED via explicit CLI flag.")
        else:
            policy_res.approval_status = "PENDING"
        return policy_res
