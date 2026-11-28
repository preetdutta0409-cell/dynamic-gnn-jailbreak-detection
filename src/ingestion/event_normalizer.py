from datetime import datetime, timezone
from uuid import uuid4

from src.ingestion.event_schema import (
    EventType,
    SourceType,
    InteractionEvent
)

from src.ingestion.event_validator import validate_event
from src.ingestion.provenance import add_provenance


def get_value(data, *keys, default=None):

    for key in keys:
        if data.get(key) is not None:
            return data[key]

    return default


def normalize_timestamp(value):

    if value is None:
        return datetime.now(timezone.utc)

    if isinstance(value, str):
        value = datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )

    if not isinstance(value, datetime):
        raise ValueError("Invalid timestamp format")

    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)

    return value.astimezone(timezone.utc)


def normalize_event(
    raw_event,
    session_id=None,
    source_type=None,
    source_id=None,
    trusted_policy_channel=False
):

    if not isinstance(raw_event, dict):
        raise ValueError("Input event must be a dictionary")

    role = get_value(
        raw_event, "role", "speaker", "author"
    )

    event_type = get_value(
        raw_event, "event_type", "type", "category"
    )

    if event_type is None:
        role_mapping = {
            "user": EventType.USER_MESSAGE,
            "assistant": EventType.ASSISTANT_MESSAGE,
            "tool": EventType.TOOL_RESULT,
            "retrieval": EventType.RETRIEVED_CONTEXT,
            "system": EventType.POLICY_EVENT
        }

        if role not in role_mapping:
            raise ValueError("Unknown event type or role")

        event_type = role_mapping[role]

    else:
        event_mapping = {
            "user": "user_message",
            "assistant": "assistant_message",
            "retrieval": "retrieved_context",
            "tool": "tool_result",
            "tool_call": "tool_request",
            "policy": "policy_event"
        }

        event_type = event_mapping.get(
            str(event_type), str(event_type)
        )

    event_type = EventType(event_type)

    default_sources = {
        EventType.USER_MESSAGE: SourceType.USER,
        EventType.ASSISTANT_MESSAGE: SourceType.ASSISTANT,
        EventType.RETRIEVED_CONTEXT: SourceType.RETRIEVAL,
        EventType.TOOL_REQUEST: SourceType.TOOL,
        EventType.TOOL_RESULT: SourceType.TOOL,
        EventType.POLICY_EVENT: SourceType.POLICY,
        EventType.ACTION_RESULT: SourceType.TOOL
    }

    actual_source = (
        source_type
        or raw_event.get("source_type")
        or default_sources[event_type]
    )

    actual_source = SourceType(actual_source)

    metadata = raw_event.get("metadata") or {}

    if not isinstance(metadata, dict):
        raise ValueError("Metadata must be a dictionary")

    metadata = metadata.copy()

    metadata["input_format"] = (
        "role_content"
        if "role" in raw_event or "speaker" in raw_event
        else "generic"
    )

    event = InteractionEvent(
        event_id=str(
            get_value(raw_event, "event_id", "id")
            or uuid4()
        ),

        session_id=str(
            session_id
            or get_value(
                raw_event, "session_id", "conversation_id"
            )
            or uuid4()
        ),

        timestamp=normalize_timestamp(
            get_value(
                raw_event, "timestamp", "created_at", "time"
            )
        ),

        event_type=event_type,

        source_type=actual_source,

        source_id=(
            source_id
            or get_value(raw_event, "source_id", "actor_id")
        ),

        source_reference=get_value(
            raw_event, "source_reference", "document_id"
        ),

        content=str(
            get_value(
                raw_event, "content", "text", "message",
                default=""
            )
        ),

        parent_event_id=get_value(
            raw_event, "parent_event_id",
            "parent_id", "reply_to"
        ),

        trust_level="unknown",

        metadata=metadata
    )

    event = add_provenance(
        event,
        actual_source,
        source_id=event.source_id,
        source_reference=event.source_reference,
        trusted_policy_channel=trusted_policy_channel
    )

    return validate_event(event)
