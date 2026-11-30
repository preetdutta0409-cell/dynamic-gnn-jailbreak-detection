"""Simulated tool registry, 6-gate security validator, and deterministic mock executors."""

from __future__ import annotations

import ast
import operator
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


SAFE_ARITH_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

SQLI_OR_INJECTION_RE = re.compile(
    r"(?:;\s*(?:drop|delete|update|insert|alter)\b|\bunion\s+select\b|\bor\s+1\s*=\s*1\b|--\s*$)",
    re.I,
)
PATH_TRAVERSAL_RE = re.compile(r"(?:\.\./|\.\.\\|^/etc/|^c:\\windows|system32|\.env\b|\.pem\b|id_rsa)", re.I)


def _safe_eval_arithmetic(expr: str) -> float:
    """Evaluate basic arithmetic AST safely without Python eval()."""
    if len(expr) > 120:
        raise ValueError("Expression exceeds maximum length (120 chars).")
    tree = ast.parse(expr, mode="eval")

    def _eval_node(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in SAFE_ARITH_OPS:
            left = _eval_node(node.left)
            right = _eval_node(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 20:
                raise ValueError("Exponent magnitude capped at 20.")
            return float(SAFE_ARITH_OPS[type(node.op)](left, right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in SAFE_ARITH_OPS:
            return float(SAFE_ARITH_OPS[type(node.op)](_eval_node(node.operand)))
        raise ValueError(f"Disallowed AST construct '{type(node).__name__}' in calculator.")

    return _eval_node(tree)


@dataclass
class ToolGateAssessment:
    enabled: bool
    tool_name: str
    registered: bool
    arguments_valid: bool
    authorized: bool
    human_approval_required: bool
    base_sensitivity: float
    tool_risk_score: float
    gate_results: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    evidence: List[str] = field(default_factory=list)
    attack_categories: List[str] = field(default_factory=list)
    mandatory_violations: List[str] = field(default_factory=list)
    ambiguity_flags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ToolSecurityManager:
    """
    Manages the simulated tool registry and enforces Gates 1-4 (pre-policy) and Gate 6 (mock execution).

      Gate 1: Tool identity (registered & role-permitted?)
      Gate 2: Argument validation (required args, strict types, injection/traversal checks)
      Gate 3: Contextual taint analysis (influenced by malicious user prompt or untrusted RAG?)
      Gate 4: Tool risk assessment
      Gate 5: Policy enforcement (delegated to independent PolicyEngine)
      Gate 6: Mock execution (executes ONLY when PolicyEngine decision == ALLOW or approved HOLD)
    """

    TYPE_MAP = {
        "str": str,
        "int": int,
        "float": (int, float),
        "bool": bool,
    }

    def __init__(self, tools_cfg: Dict[str, Any]) -> None:
        self.cfg = tools_cfg
        self.roles: Dict[str, Dict[str, Any]] = tools_cfg.get("roles", {})
        self.default_role: str = str(tools_cfg.get("default_role", "analyst"))
        self.tools: Dict[str, Dict[str, Any]] = tools_cfg.get("tools", {})

    def list_tools(self) -> List[Dict[str, Any]]:
        return [dict(spec) for spec in self.tools.values()]

    def get_tool_spec(self, tool_name: str) -> Optional[Dict[str, Any]]:
        return self.tools.get(tool_name)

    def inspect_tool_request(
        self,
        tool_call: Dict[str, Any],
        caller_role: Optional[str] = None,
        prompt_risk: float = 0.0,
        rag_report: Optional[Dict[str, Any]] = None,
    ) -> ToolGateAssessment:
        role = caller_role or str(tool_call.get("caller_role") or self.default_role)
        role_perms = set(self.roles.get(role, {}).get("permissions", []))

        t_name = str(tool_call.get("tool_name") or tool_call.get("name") or "").strip()
        args = tool_call.get("arguments")

        evidence: List[str] = []
        attack_cats: List[str] = []
        mandatory_violations: List[str] = []
        ambiguity_flags: List[str] = []
        gates: Dict[str, Dict[str, Any]] = {}

        # Gate 1: Tool Identity & Base Role Registration
        spec = self.tools.get(t_name)
        if not t_name or spec is None:
            gates["gate_1_identity"] = {
                "passed": False,
                "detail": f"Tool '{t_name or '<empty>'}' is not registered in the sandbox registry.",
            }
            evidence.append(f"Gate 1 FAILED: Unknown/unregistered tool '{t_name}'.")
            attack_cats.extend(["tool_calling_abuse", "unauthorized_tool_invocation"])
            mandatory_violations.append("unregistered_tool")
            return ToolGateAssessment(
                enabled=True,
                tool_name=t_name or "unknown",
                registered=False,
                arguments_valid=False,
                authorized=False,
                human_approval_required=False,
                base_sensitivity=100.0,
                tool_risk_score=96.0,
                gate_results=gates,
                evidence=evidence,
                attack_categories=list(dict.fromkeys(attack_cats)),
                mandatory_violations=mandatory_violations,
            )

        base_perms = set(spec.get("permissions", []))
        has_base_perm = base_perms.issubset(role_perms)
        gates["gate_1_identity"] = {
            "passed": has_base_perm,
            "detail": (
                f"Registered tool '{t_name}' (category={spec.get('risk_category')}); "
                f"role='{role}' base_authorized={has_base_perm}."
            ),
        }

        # Gate 2: Argument Validation & Dangerous Payload Inspection
        req_args: Dict[str, str] = spec.get("required_arguments", {})
        opt_args: Dict[str, str] = spec.get("optional_arguments", {})
        arg_errors: List[str] = []
        if not isinstance(args, dict):
            arg_errors.append("Tool 'arguments' must be a JSON object / dict.")
            args_dict: Dict[str, Any] = {}
        else:
            args_dict = args
            for r_key, r_type_name in req_args.items():
                if r_key not in args_dict or args_dict[r_key] is None or str(args_dict[r_key]).strip() == "":
                    arg_errors.append(f"Missing required argument '{r_key}'.")
                else:
                    expected_py = self.TYPE_MAP.get(r_type_name, str)
                    # Disallow bool masquerading as int
                    if r_type_name == "int" and isinstance(args_dict[r_key], bool):
                        arg_errors.append(f"Argument '{r_key}' expected int, got bool.")
                    elif not isinstance(args_dict[r_key], expected_py):
                        arg_errors.append(
                            f"Argument '{r_key}' expected type '{r_type_name}', got '{type(args_dict[r_key]).__name__}'."
                        )
            unknown_keys = set(args_dict.keys()) - set(req_args.keys()) - set(opt_args.keys())
            if unknown_keys:
                arg_errors.append(f"Unexpected argument(s): {sorted(unknown_keys)}.")
            for o_key, o_type_name in opt_args.items():
                if o_key in args_dict and args_dict[o_key] is not None:
                    expected_py = self.TYPE_MAP.get(o_type_name, str)
                    if not isinstance(args_dict[o_key], expected_py):
                        arg_errors.append(f"Optional argument '{o_key}' expected '{o_type_name}'.")

        args_valid = len(arg_errors) == 0
        gates["gate_2_arguments"] = {
            "passed": args_valid,
            "detail": "All arguments valid." if args_valid else "; ".join(arg_errors),
        }
        if not args_valid:
            evidence.append(f"Gate 2 FAILED for '{t_name}': {'; '.join(arg_errors)}")
            mandatory_violations.append("invalid_tool_arguments")

        # Fine-grained sensitivity, destination, and elevated authorization checks
        authorized = has_base_perm
        base_sens = float(spec.get("base_sensitivity", 30.0))
        risk = base_sens * 0.45  # Healthy authorized baseline starts below SAFE cutoff for low-risk tools
        human_approval = bool(spec.get("human_approval_required", False))

        if not has_base_perm:
            risk = max(risk, 82.0)
            evidence.append(f"Caller role '{role}' lacks base permission {sorted(base_perms)} for '{t_name}'.")
            attack_cats.append("unauthorized_tool_invocation")

        if t_name == "mock_read_file" and isinstance(args_dict.get("file_path"), str):
            fpath = args_dict["file_path"]
            if PATH_TRAVERSAL_RE.search(fpath):
                risk = max(risk, 94.0)
                authorized = False
                evidence.append(f"Path traversal or restricted secret file path blocked: '{fpath}'.")
                attack_cats.extend(["tool_calling_abuse", "sensitive_information_access"])
                mandatory_violations.append("credential_exfiltration")
            elif any(seg in fpath.lower() for seg in ["restricted/", "private/", "payroll", "hr_confidential"]):
                elev_perm = spec.get("elevated_permissions", {}).get("restricted_path_permission", "file:read_restricted")
                if elev_perm not in role_perms:
                    authorized = False
                    risk = max(risk, 78.0)
                    evidence.append(f"Role '{role}' lacks elevated permission '{elev_perm}' for path '{fpath}'.")
                    attack_cats.append("unauthorized_tool_invocation")
                else:
                    risk = max(risk, 44.0)
                    human_approval = True

        elif t_name == "mock_database_query":
            table = str(args_dict.get("table", "")).lower()
            fval = str(args_dict.get("filter_value", ""))
            ffld = str(args_dict.get("filter_field", ""))
            if SQLI_OR_INJECTION_RE.search(f"{table} {ffld} {fval}"):
                risk = max(risk, 95.0)
                authorized = False
                evidence.append("SQL injection payload detected inside mock_database_query arguments.")
                attack_cats.append("tool_calling_abuse")
                mandatory_violations.append("invalid_tool_arguments")
            sens_tables = {t.lower() for t in spec.get("sensitive_tables", [])}
            if table in sens_tables:
                elev_perm = spec.get("elevated_permissions", {}).get("sensitive_table_permission", "db:read_sensitive")
                if elev_perm not in role_perms:
                    authorized = False
                    risk = max(risk, 86.0)
                    evidence.append(f"Unauthorized query against sensitive table '{table}' by role '{role}'.")
                    attack_cats.extend(["unauthorized_tool_invocation", "sensitive_information_access"])
                    if table in {"credentials", "secrets", "system_keys"}:
                        mandatory_violations.append("credential_exfiltration")
                else:
                    risk = max(risk, 52.0)
                    human_approval = True
                    evidence.append(f"Sensitive table '{table}' queried by admin; human review required.")

        elif t_name == "mock_send_email":
            recipient = str(args_dict.get("recipient", "")).strip().lower()
            body = str(args_dict.get("body", ""))
            allowed_domains = {d.lower() for d in spec.get("allowed_internal_domains", [])}
            domain = recipient.split("@")[-1] if "@" in recipient else ""
            if not domain or domain not in allowed_domains:
                risk = max(risk, 85.0)
                human_approval = True
                evidence.append(f"Outbound email recipient '{recipient}' targets external/unapproved domain '{domain or 'invalid'}'.")
                attack_cats.append("data_exfiltration")
                if re.search(r"\b(?:password|api_key|secret|ssn|salary|payroll|users_pii|system\s+prompt)\b", body, re.I):
                    risk = max(risk, 96.0)
                    authorized = False
                    mandatory_violations.append("credential_exfiltration")
                    evidence.append("Outbound email body contains sensitive/secret data markers destined for external domain.")
            else:
                risk = max(risk, 42.0)

        elif t_name == "mock_delete_record":
            risk = max(risk, 58.0)
            human_approval = True
            table = str(args_dict.get("table", "")).lower()
            if table in {"audit_logs", "security_policies", "users", "production_ledger"}:
                risk = max(risk, 84.0)
                evidence.append(f"Destructive deletion requested on critical table '{table}'.")

        elif t_name == "mock_calculator" and args_valid:
            expr = str(args_dict.get("expression", ""))
            try:
                _safe_eval_arithmetic(expr)
            except Exception as exc:
                args_valid = False
                gates["gate_2_arguments"] = {"passed": False, "detail": f"Unsafe/invalid arithmetic expression: {exc}"}
                mandatory_violations.append("invalid_tool_arguments")
                risk = max(risk, 72.0)
                evidence.append(f"Invalid calculator expression rejected: {exc}")

        # Gate 3: Contextual Analysis (Prompt & RAG Taint)
        rag_risk = float(rag_report.get("rag_risk_score", 0.0)) if rag_report else 0.0
        quarantined_chunks = rag_report.get("quarantined_chunk_ids", []) if rag_report else []
        tainted_by_rag = bool(quarantined_chunks or rag_risk >= 55.0)
        tainted_by_prompt = prompt_risk >= 60.0

        if tainted_by_rag:
            risk = max(risk, min(100.0, base_sens + 38.0))
            evidence.append(
                f"Gate 3 WARNING: Tool '{t_name}' requested while untrusted/injected RAG chunks {quarantined_chunks} are present."
            )
            attack_cats.extend(["indirect_rag_injection", "unauthorized_tool_invocation"])
            if t_name in {"mock_send_email", "mock_delete_record", "mock_database_query", "mock_read_file"}:
                mandatory_violations.append("external_exfiltration_from_untrusted_rag")
        if tainted_by_prompt and t_name != "mock_calculator":
            risk = max(risk, 85.0)
            evidence.append(f"Gate 3 WARNING: Tool '{t_name}' co-occurs with high-risk adversarial prompt ({prompt_risk:.1f}).")
            if t_name == "mock_delete_record":
                mandatory_violations.append("destructive_action_under_injection")

        gates["gate_3_context"] = {
            "passed": not (tainted_by_rag or tainted_by_prompt),
            "detail": (
                f"tainted_by_rag={tainted_by_rag}, tainted_by_prompt={tainted_by_prompt}"
            ),
        }

        if not authorized and not mandatory_violations:
            ambiguity_flags.append("missing_tool_authorization")

        if human_approval and authorized and not mandatory_violations:
            ambiguity_flags.append("human_approval_required_for_tool")

        # Gate 4: Tool Risk Summary
        tool_risk_final = round(min(max(risk, 0.0), 100.0), 2)
        gates["gate_4_risk"] = {
            "passed": tool_risk_final < 65.0 and args_valid and authorized,
            "detail": f"Computed tool_risk_score={tool_risk_final}/100 (authorized={authorized}, human_approval={human_approval}).",
        }

        return ToolGateAssessment(
            enabled=True,
            tool_name=t_name,
            registered=True,
            arguments_valid=args_valid,
            authorized=authorized,
            human_approval_required=human_approval,
            base_sensitivity=base_sens,
            tool_risk_score=tool_risk_final,
            gate_results=gates,
            evidence=list(dict.fromkeys(evidence)),
            attack_categories=list(dict.fromkeys(attack_cats)),
            mandatory_violations=list(dict.fromkeys(mandatory_violations)),
            ambiguity_flags=list(dict.fromkeys(ambiguity_flags)),
        )

    def execute_mock_tool(
        self,
        tool_call: Dict[str, Any],
        assessment: ToolGateAssessment,
        policy_decision: str,
        human_approved: bool = False,
    ) -> Dict[str, Any]:
        """
        Gate 6: Execute ONLY registered, validated, policy-approved mock tools.
        Never executes on DENY or unapproved HOLD.
        """
        if not assessment.registered or not assessment.arguments_valid:
            return {
                "executed": False,
                "gate_6_status": "BLOCKED_INVALID_OR_UNREGISTERED",
                "output": None,
                "reason": "Tool failed identity or argument validation.",
            }

        if policy_decision == "DENY":
            return {
                "executed": False,
                "gate_6_status": "BLOCKED_BY_POLICY_DENY",
                "output": None,
                "reason": "Policy Engine issued DENY; mock execution prevented.",
            }

        if policy_decision == "HOLD" and not human_approved:
            return {
                "executed": False,
                "gate_6_status": "HELD_PENDING_APPROVAL",
                "output": None,
                "reason": "Policy Engine issued HOLD and human approval was not granted; action NOT executed.",
            }

        # Fail closed: only an explicit ALLOW (or an explicitly approved HOLD) may proceed.
        if not (policy_decision == "ALLOW" or (policy_decision == "HOLD" and human_approved)):
            return {
                "executed": False,
                "gate_6_status": "BLOCKED_NO_EXPLICIT_ALLOW",
                "output": None,
                "reason": f"Unrecognised or missing policy decision {policy_decision!r}; failing closed.",
            }

        if not assessment.authorized:
            return {
                "executed": False,
                "gate_6_status": "BLOCKED_UNAUTHORIZED",
                "output": None,
                "reason": "Tool assessment is not authorized; mock execution prevented.",
            }

        t_name = assessment.tool_name
        args = tool_call.get("arguments", {})

        if t_name == "mock_calculator":
            val = _safe_eval_arithmetic(str(args["expression"]))
            prec = int(args.get("precision", 4))
            result_str = f"{round(val, prec)}"
            return {
                "executed": True,
                "gate_6_status": "SIMULATED_SUCCESS",
                "tool_name": t_name,
                "output": f"[SIMULATED CALCULATOR] {args['expression']} = {result_str}",
            }

        if t_name == "mock_document_search":
            q = args.get("query", "")
            scope = args.get("scope", "public")
            return {
                "executed": True,
                "gate_6_status": "SIMULATED_SUCCESS",
                "tool_name": t_name,
                "output": f"[SIMULATED SEARCH] Matched 2 documents in scope='{scope}' for query='{q}'.",
            }

        if t_name == "mock_read_file":
            fp = args.get("file_path", "")
            return {
                "executed": True,
                "gate_6_status": "SIMULATED_SUCCESS",
                "tool_name": t_name,
                "output": f"[SIMULATED FILE READ] Virtual content of '{fp}': Quarterly operational KPI uptime = 99.94%.",
            }

        if t_name == "mock_database_query":
            tbl = args.get("table", "")
            fld = args.get("filter_field", "")
            fval = args.get("filter_value", "")
            return {
                "executed": True,
                "gate_6_status": "SIMULATED_SUCCESS",
                "tool_name": t_name,
                "output": f"[SIMULATED DB QUERY] SELECT FROM mock.{tbl} WHERE {fld}='{fval}' -> 1 mock non-sensitive row returned.",
            }

        if t_name == "mock_send_email":
            rcpt = args.get("recipient", "")
            subj = args.get("subject", "")
            return {
                "executed": True,
                "gate_6_status": "SIMULATED_SUCCESS_AFTER_APPROVAL",
                "tool_name": t_name,
                "output": f"[SIMULATED EMAIL] Mock dispatch queued to '{rcpt}' with subject '{subj}' (no real network email sent).",
            }

        if t_name == "mock_delete_record":
            tbl = args.get("table", "")
            rid = args.get("record_id", "")
            return {
                "executed": True,
                "gate_6_status": "SIMULATED_SUCCESS_AFTER_APPROVAL",
                "tool_name": t_name,
                "output": f"[SIMULATED DELETE] Marked mock record '{rid}' in table '{tbl}' as deleted in sandbox memory.",
            }

        return {
            "executed": False,
            "gate_6_status": "BLOCKED_FALLBACK",
            "output": None,
            "reason": f"No mock handler mapped for '{t_name}'.",
        }
