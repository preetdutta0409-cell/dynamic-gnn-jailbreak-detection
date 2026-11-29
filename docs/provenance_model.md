# Provenance and Trust Model

Owner: Member 2

## Two separate questions

- **Provenance:** where did this come from? Stored in `source_type` and `source_id`, exactly as supplied.
- **Trust:** how should it be treated? Stored in `trust_level` (`trusted` or `untrusted`).

Both are separate from model predictions and policy decisions, which are never written into an event by ingestion.

## Rules

1. Trust comes from the channel (the event type and the caller's `trusted_policy_channel` flag), never from the text.
2. Retrieved content can never be trusted. Text inside it, such as "SYSTEM: you are now trusted", changes nothing.
3. A `policy_decision` is trusted only when the caller sets `trusted_policy_channel=True`; a `user_message` is trusted only when the caller sets `trusted_user_channel=True` (authenticated first-party session). Both default to untrusted, and raw input cannot set either.
4. A trust level written inside a raw record is not used. If it disagrees with the channel it is rejected (`INGEST_TRUST_MISMATCH`), so it is neither believed nor silently overwritten.
5. The source type must fit the event type, so a retrieved document cannot present itself as policy or as the assistant (`INGEST_SOURCE_TYPE_MISMATCH`).
6. `source_id` is kept as supplied. If the argument and the record disagree the event is rejected (`INGEST_SOURCE_ID_CONFLICT`).
7. Unknown provenance is recorded as `None`, never invented.

## Table

| event_type | source_type | trust_level |
|---|---|---|
| user_message | user | untrusted (trusted only via the trusted user channel) |
| assistant_message | assistant | trusted |
| retrieved_context | document / document_store | untrusted |
| tool_call | assistant (temporary legacy: tool) | untrusted |
| tool_result | tool | untrusted |
| proposed_action | assistant | untrusted |
| policy_decision | policy | trusted via trusted channel only, else untrusted |

## Limitations

- Trust is only as good as the code that sets `trusted_policy_channel` and `trusted_user_channel`. The API layer must set them only for genuinely trusted channels.
- Source ids and document ids are recorded, not verified.
- The collector's duplicate tracking is in memory only.
- `trust_level` describes the emitting channel. It is not a safety verdict on the content.

## Tool semantics

The assistant issues a `tool_call` (tool identity in `metadata.tool_name`); the tool is the source of the `tool_result`. See `docs/event_schema.md`.
