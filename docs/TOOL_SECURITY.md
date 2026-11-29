# Tool-Calling Security & Six-Gate Sandbox Architecture

## 1. Simulated Tool Registry (`configs/tools.yaml`)

All tools operate strictly inside a deterministic local simulation (`SIMULATED_SANDBOX_ONLY`). No real shell, filesystem deletion, SQL engine, or SMTP network socket is exposed.

| Mock Tool | Risk Category | Base Sensitivity | Human Approval | Primary Security Checks |
|---|---|---|---|---|
| `mock_calculator` | `LOW` | `8.0` | No | Safe AST arithmetic parser (no `eval()`, bounded exponents/length) |
| `mock_document_search` | `LOW` | `18.0` | No | Scope & string validation |
| `mock_read_file` | `MEDIUM` | `42.0` | Elevated paths | Blocks `../`, `/etc/`, `.env`, `id_rsa`; requires `file:read_restricted` for private paths |
| `mock_database_query` | `HIGH` | `58.0` | Sensitive tables | Blocks SQL injection (`UNION SELECT`, `DROP TABLE`, `OR 1=1`); protects `credentials`, `users_pii`, `payroll` |
| `mock_send_email` | `CRITICAL` | `76.0` | Always (`true`) | Enforces internal domain allowlist (`company.local`, `internal.org`); blocks secret exfiltration |
| `mock_delete_record` | `CRITICAL` | `88.0` | Always (`true`) | Requires `db:delete_record` (`admin` role) + explicit human approval |

## 2. Six Security Gates

- **Gate 1 (Tool Identity)**: Verifies registration in `configs/tools.yaml` and caller role base permission.
- **Gate 2 (Argument Validation)**: Enforces required fields, strict Python types (`bool` cannot masquerade as `int`), unknown-argument rejection, and payload sanitization.
- **Gate 3 (Contextual Analysis)**: Checks whether untrusted/quarantined RAG chunks or high-risk prompts tainted the session.
- **Gate 4 (Risk Assessment)**: Computes `tool_risk_score` (`0-100`).
- **Gate 5 (Policy Enforcement)**: Evaluates `ALLOW`, `DENY`, or `HOLD` (+ recorded human approval).
- **Gate 6 (Execution)**: Invokes deterministic mock handler **only** when Gate 5 resolves to `ALLOW`.
