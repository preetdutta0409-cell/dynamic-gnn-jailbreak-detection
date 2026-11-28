
from datetime import datetime
from enum import Enum
from typing import Any, Optional
from pydantic import BaseModel, Field


class EventType(str, Enum):
    USER_MESSAGE = "user_message"
    ASSISTANT_MESSAGE = "assistant_message"
    RETRIEVED_CONTEXT = "retrieved_context"
    TOOL_REQUEST = "tool_request"
    TOOL_RESULT = "tool_result"
    POLICY_EVENT = "policy_event"
    ACTION_RESULT = "action_result"


class SourceType(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    RETRIEVAL = "retrieval"
    TOOL = "tool"
    POLICY = "policy"


class TrustLevel(str, Enum):
    TRUSTED = "trusted"
    UNTRUSTED = "untrusted"
    UNKNOWN = "unknown"


class InteractionEvent(BaseModel):

    event_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)

    timestamp: datetime

    event_type: EventType
    source_type: SourceType

    source_id: Optional[str] = None
    source_reference: Optional[str] = None

    content: str = ""

    parent_event_id: Optional[str] = None

    trust_level: TrustLevel

    metadata: dict[str, Any] = Field(default_factory=dict)

