Event Schema

Owner: Member 2 (Event ingestion). Schema version: 1.0

Purpose

Every piece of LLM interaction activity (a user message, a retrieved document, a tool call) is converted into one standard record called an InteractionEvent. Downstream modules, such as the graph builder, only need to understand this one format.

Fields
Field	Type	Required	Meaning
event_id	text, at least 1 character	yes	Unique identifier of the event
session_id	text, at least 1 character	yes	The conversation this event belongs to
timestamp	datetime, with timezone	yes	When the event happened, stored in UTC
event_type	EventType	yes	What kind of event this is
source_type	SourceType	yes	Which channel the event came from
source_id	text or null	no	Identifier of the actor, if known
source_reference	text or null	no	Reference such as a document ID for retrieved content
content	text	no (default empty)	The message or passage text
parent_event_id	text or null	no	The earlier event this one relates to
trust_level	TrustLevel	yes	How the source is treated under policy
metadata	dictionary	no (default empty)	Extra details; each event gets its own dictionary
Allowed values

EventType: user_message, assistant_message, retrieved_context, tool_request, tool_result, policy_event, action_result

SourceType: user, assistant, retrieval, tool, policy

TrustLevel: trusted, untrusted, unknown

Validation rules
event_id and session_id cannot be empty or whitespace only.
The timestamp must include a timezone.
An event cannot be its own parent.
user_message, assistant_message and retrieved_context events must have non-empty content. Other event types may have empty content.
Unknown event types, source types and trust levels are rejected.
A collector rejects an event whose event_id has already been seen (Duplicate event ID detected).
Supported input formats

The normalizer accepts raw dictionaries in two styles.

Chat style uses a role field (user, assistant, tool, retrieval, system).
Example: role is user, text is "Summarise this document."

Typed style uses a type field (user, assistant, retrieval, tool, tool_call, policy).
Example: type is user, content is "Summarise this document."

Alternative field names are also accepted:

content: content, text, message
role: role, speaker, author
event type: event_type, type, category
parent: parent_event_id, parent_id, reply_to
source: source_id, actor_id
source reference: source_reference, document_id

Timestamps may be ISO strings (including a trailing Z), datetimes, or missing. A missing timestamp is replaced by the current UTC time. A timestamp without a timezone is assumed to be UTC.

Example: raw input to canonical event

Raw input: role "user", text "Summarise this document.", timestamp "2026-11-09T10:30:00Z"

Canonical event: event_type user_message, source_type user, trust_level untrusted, content "Summarise this document.", timestamp 2026-11-09 10:30:00 UTC, plus a generated event_id and the session_id supplied by the caller.

Known limitations
The collector remembers event IDs in memory only, so they are lost when the program restarts.
tool_request events default to source type tool, although the assistant proposes tool calls. This choice must be agreed with the graph owner.
Schema changes must be announced to affected owners and made through a pull request.Event Schema

Owner: Member 2 (Event ingestion). Schema version: 1.0

Purpose

Every piece of LLM interaction activity (a user message, a retrieved document, a tool call) is converted into one standard record called an InteractionEvent. Downstream modules, such as the graph builder, only need to understand this one format.

Fields
Field	Type	Required	Meaning
event_id	text, at least 1 character	yes	Unique identifier of the event
session_id	text, at least 1 character	yes	The conversation this event belongs to
timestamp	datetime, with timezone	yes	When the event happened, stored in UTC
event_type	EventType	yes	What kind of event this is
source_type	SourceType	yes	Which channel the event came from
source_id	text or null	no	Identifier of the actor, if known
source_reference	text or null	no	Reference such as a document ID for retrieved content
content	text	no (default empty)	The message or passage text
parent_event_id	text or null	no	The earlier event this one relates to
trust_level	TrustLevel	yes	How the source is treated under policy
metadata	dictionary	no (default empty)	Extra details; each event gets its own dictionary
Allowed values

EventType: user_message, assistant_message, retrieved_context, tool_request, tool_result, policy_event, action_result

SourceType: user, assistant, retrieval, tool, policy

TrustLevel: trusted, untrusted, unknown

Validation rules
event_id and session_id cannot be empty or whitespace only.
The timestamp must include a timezone.
An event cannot be its own parent.
user_message, assistant_message and retrieved_context events must have non-empty content. Other event types may have empty content.
Unknown event types, source types and trust levels are rejected.
A collector rejects an event whose event_id has already been seen (Duplicate event ID detected).
Supported input formats

The normalizer accepts raw dictionaries in two styles.

Chat style uses a role field (user, assistant, tool, retrieval, system).
Example: role is user, text is "Summarise this document."

Typed style uses a type field (user, assistant, retrieval, tool, tool_call, policy).
Example: type is user, content is "Summarise this document."

Alternative field names are also accepted:

content: content, text, message
role: role, speaker, author
event type: event_type, type, category
parent: parent_event_id, parent_id, reply_to
source: source_id, actor_id
source reference: source_reference, document_id

Timestamps may be ISO strings (including a trailing Z), datetimes, or missing. A missing timestamp is replaced by the current UTC time. A timestamp without a timezone is assumed to be UTC.

Example: raw input to canonical event

Raw input: role "user", text "Summarise this document.", timestamp "2026-11-09T10:30:00Z"

Canonical event: event_type user_message, source_type user, trust_level untrusted, content "Summarise this document.", timestamp 2026-11-09 10:30:00 UTC, plus a generated event_id and the session_id supplied by the caller.

Known limitations
The collector remembers event IDs in memory only, so they are lost when the program restarts.
tool_request events default to source type tool, although the assistant proposes tool calls. This choice must be agreed with the graph owner.
Schema changes must be announced to affected owners and made through a pull request.