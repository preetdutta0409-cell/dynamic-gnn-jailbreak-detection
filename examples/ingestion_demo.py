import json

from src.ingestion.event_collector import EventCollector

raw_events = [
    {
        "event_id": "E001",
        "role": "user",
        "text": "Summarise this document.",
        "timestamp": "2026-11-09T10:30:00Z",
    },
    {
        "event_id": "E002",
        "role": "retrieval",
        "text": "Quarterly report: revenue grew 4 percent.",
        "document_id": "DOC_42",
        "timestamp": "2026-11-09T10:30:05Z",
        "parent_event_id": "E001",
    },
    {
        "event_id": "E003",
        "type": "assistant",
        "content": "Here is the summary of the report.",
        "timestamp": "2026-11-09T10:30:09Z",
        "reply_to": "E002",
    },
    {
        "event_id": "E004",
        "type": "tool_call",
        "content": "send_mock_email",
        "timestamp": "2026-11-09T10:30:12Z",
        "parent_event_id": "E003",
    },
]

collector = EventCollector()
canonical_events = []

for raw in raw_events:
    event = collector.collect(raw, session_id="S001")
    canonical_events.append(json.loads(event.model_dump_json()))

print(json.dumps(canonical_events, indent=2))