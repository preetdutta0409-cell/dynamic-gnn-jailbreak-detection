
from datetime import timezone
from pydantic import ValidationError

from src.ingestion.event_schema import (
    InteractionEvent,
    EventType
)


def validate_event(event_data):

    try:
        if isinstance(event_data, InteractionEvent):
            event = event_data

        elif hasattr(InteractionEvent, "model_validate"):
            event = InteractionEvent.model_validate(event_data)

        else:
            event = InteractionEvent.parse_obj(event_data)

    except ValidationError as error:
        raise ValueError(
            f"Invalid event data: {error}"
        ) from error

    if not event.event_id.strip():
        raise ValueError("Event ID cannot be empty")

    if not event.session_id.strip():
        raise ValueError("Session ID cannot be empty")

    if event.timestamp.tzinfo is None:
        raise ValueError("Timestamp must include timezone")

    if event.timestamp.utcoffset() is None:
        raise ValueError("Invalid timestamp timezone")

    if event.parent_event_id == event.event_id:
        raise ValueError("Event cannot be its own parent")

    message_types = [
        EventType.USER_MESSAGE,
        EventType.ASSISTANT_MESSAGE,
        EventType.RETRIEVED_CONTEXT
    ]

    if event.event_type in message_types:
        if not event.content.strip():
            raise ValueError("Message content cannot be empty")

    return event
