# Runtime Architecture: Policy, Tool Gate and Audit

This document describes how a proposed tool action is checked before any simulated execution.
It covers `src/runtime/engine.py`, `src/policy/engine.py`, `src/tools/registry.py` and
`src/audit/logger.py`. The demo is driven from the terminal (`python -m src.cli`), not a dashboard.

## Mock-only guarantee

All tools are simulated. The handlers in `ToolSecurityManager.execute_mock_tool` only return
strings marked `[SIMULATED ...]`. They do not send email, touch a database, read files or call
external services.

## Pipeline order (`RuntimeSecurityEngine.run_pipeline`)

1. Prompt analysis (10-layer analyzer) and rule risk.
2. Optional RAG retrieval, with trust and provenance inspection and quarantine of injected chunks.
3. Tool gates 1-4: identity and role permission, argument validation, context taint, tool risk.
4. Session graph construction and validation, then R-GCN inference on the `proposed_action` node.
5. Risk scoring: one 0-100 composite index from rule, semantic, RAG and tool signals plus the model output.
6. Policy decision (gate 5): ALLOW, HOLD or DENY, then human-approval resolution for HOLD.
7. Mock execution (gate 6), only if the decision allows it.
8. Assistant response generation.
9. Audit record.

## Decision rules (`src/policy/engine.py`)

DENY, regardless of model score:
- unregistered tool, invalid tool arguments, or an unauthorized tool call
- any mandatory violation (instruction override, system-prompt extraction, credential exfiltration,
  exfiltration from untrusted RAG, destructive action under injection, hazardous content)
- quarantined RAG chunks with RAG risk of 70 or more
- classification MALICIOUS, or risk index at or above the deny threshold

HOLD (fail closed), when no DENY rule fires:
- invalid session graph
- tool that requires human approval
- model unavailable while a sensitive tool (base sensitivity 35 or more) is requested
- semantic encoder degraded and risk above the degraded ceiling
- ambiguous or suspicious classification, or risk at or above the hold threshold

ALLOW only when none of the above applies.

A HOLD never executes unless a human approval is explicitly recorded.

## Thresholds

Configured in `configs/policy.yaml`: allow up to 34, hold from 35, deny from 68.
These are provisional demonstration values on a 0-100 risk index. They are not calibrated,
not validated security thresholds and not attack probabilities.

## Execution gate (`execute_mock_tool`)

A tool runs only if it is registered, its arguments are valid, its assessment is authorized,
and the decision is exactly ALLOW (or a HOLD with recorded human approval).
Any other or missing decision value blocks execution (`BLOCKED_NO_EXPLICIT_ALLOW`).

## Audit (`src/audit/logger.py`)

Every run writes one JSONL record: session and event IDs, a prompt hash and redacted preview,
document references, tool request and assessment, graph metadata, model output, risk components,
decision, approval status, explanation and execution result.
Failures in tool execution or response generation are recorded
(`EXECUTION_ERROR`, `RESPONSE_FAILED`) instead of dropping the record.
Secrets are redacted by pattern (API keys, bearer tokens, `key=value` secrets, SSNs).

## Fail-safe behaviour when the model is unavailable

If the R-GCN checkpoint is missing, incompatible with the active encoder, or the graph is invalid,
the engine reports the model as unavailable and the policy engine applies the HOLD rules above.
Rule-based, RAG and tool gates still run.

## Known limitations

- Redaction is pattern-based. Free text such as "secret api_key credentials table" is not redacted.
- Exceptions in stages 1-6 propagate before an audit record is written.
- The tool request itself can carry a `caller_role`, which is used when no trusted role is passed in.
- `allow_max_risk` is informational: HOLD begins at `hold_min_risk`, which leaves 34 to 35 undefined.
- The model unavailable case forces HOLD only for sensitive tools, not for plain prompts.
- Thresholds are provisional, the risk index is not a calibrated probability, and
  results from the demo scenarios do not show that the graph model improves detection.

## Tests

- `tests/runtime/test_gate_enforcement.py`: execution is blocked unless the decision is ALLOW.
- `tests/runtime/test_audit_on_failure.py`: failures are still audited.
- `tests/integration/test_runtime_end_to_end.py`: attack denied and audited, no execution
  except on ALLOW, no raw secrets in the log.