# Risk Scoring & Independent Policy Enforcement Guide

## 1. Decorrelated Composite Risk Index (0–100)

The **Final Risk Score** is a bounded ordinal risk index (`0` to `100`), **never** interpreted as a statistical probability (`90/100 != 90% probability`).

- **Intra-Family Decorrelation**: Within correlated indicator families (`instruction_hierarchy`, `jailbreak_persona`, `secret_sensitive_access`, `exfiltration_covert`, `obfuscation`, `hazardous_harmful`), secondary triggers are dampened (`max + 0.25 * sum(rest)`) so overlapping phrases do not artificially inflate scores.
- **Separate Tracked Signals**:
  - `Rule Risk`
  - `Semantic Risk`
  - `RAG Risk`
  - `Tool Risk`
  - `Graph Model Prediction` (`P(MALICIOUS)` from `RuntimeRGCN`)
- **Cross-Stage Compound Amplification**: Applies explicit synergy bonuses only when distinct pipeline stages corroborate multi-event attacks (e.g., untrusted RAG injection + sensitive tool call).
- **Threshold Calibration**: Initial cutoffs in `configs/risk_scoring.yaml` are documented as `provisional_until_calibrated` and can be calibrated on reviewed validation data via `RiskScoringEngine.calibrate_thresholds_from_validation()`.

## 2. Policy Decisions (`ALLOW`, `DENY`, `HOLD`)

| Decision | Criteria | Runtime Behaviour |
|---|---|---|
| `ALLOW` | Authorized action, valid tool schema, low risk (`<= 34.0`), zero mandatory violations | Executes approved mock tool (if any) and generates safe assistant response |
| `DENY` | Mandatory red-line violation, unauthorized access, poisoned high-risk RAG directive, or `MALICIOUS` classification (`>= 68.0`) | Blocks tool execution and returns explicit security refusal |
| `HOLD` | `AMBIGUOUS`/`SUSPICIOUS` intent, critical tool requiring human review (`mock_send_email`, `mock_delete_record`), invalid graph, or missing GNN during sensitive tool call | Halts execution; prompts operator in interactive mode or remains safely held in CLI mode |

## 3. Non-Negotiable Policy Invariants

1. A low R-GCN probability **never** overrides a mandatory policy violation (e.g., unregistered tool, SQLi argument, or direct hierarchy override).
2. Missing/failed model inference **never** automatically produces `ALLOW` on sensitive tool requests.
3. Unprocessed or empty inputs classify as `AMBIGUOUS` -> `HOLD`, never `SAFE`.
