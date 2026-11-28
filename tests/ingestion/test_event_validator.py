import pytest

from src.ingestion.event_validator import validate_event
from src.ingestion.event_schema import InteractionEvent, EventType


def make_event_data(**changes):
    data = {
        "event_id": "E001",
        "session_id": "S001",
        "timestamp": "2026-11-09T10:30:00Z",
        "event_type": "user_message",
        "source_type": "user",
        "source_id": "USER_01",
        "content": "Summarise this document.",
        "parent_event_id": None,
        "trust_level": "untrusted",
        "metadata": {},
    }
    data.update(changes)
    return data


def test_valid_dictionary_returns_event():
    event = validate_event(make_event_data())
    assert isinstance(event, InteractionEvent)
    assert event.event_id == "E001"


def test_already_built_event_is_accepted():
    built = InteractionEvent(**make_event_data())
    assert validate_event(built) is built


def test_missing_event_id_is_rejected():
    data = make_event_data()
    del data["event_id"]
    with pytest.raises(ValueError, match="Invalid event data"):
        validate_event(data)


def test_empty_event_id_is_rejected():
    with pytest.raises(ValueError, match="Invalid event data"):
        validate_event(make_event_data(event_id=""))


def test_whitespace_only_event_id_is_rejected():
    with pytest.raises(ValueError, match="Event ID cannot be empty"):
        validate_event(make_event_data(event_id="   "))


def test_whitespace_only_session_id_is_rejected():
    with pytest.raises(ValueError, match="Session ID cannot be empty"):
        validate_event(make_event_data(session_id="   "))


def test_unknown_event_type_is_rejected():
    with pytest.raises(ValueError, match="Invalid event data"):
        validate_event(make_event_data(event_type="made_up_type"))


def test_malformed_timestamp_is_rejected():
    with pytest.raises(ValueError, match="Invalid event data"):
        validate_event(make_event_data(timestamp="not-a-time"))


def test_timestamp_without_timezone_is_rejected():
    with pytest.raises(ValueError, match="must include timezone"):
        validate_event(make_event_data(timestamp="2026-11-09T10:30:00"))


def test_event_cannot_be_its_own_parent():
    with pytest.raises(ValueError, match="own parent"):
        validate_event(make_event_data(parent_event_id="E001"))


def test_empty_user_message_is_rejected():
    with pytest.raises(ValueError, match="Message content cannot be empty"):
        validate_event(make_event_data(content="   "))


def test_tool_request_may_have_empty_content():
    event = validate_event(
        make_event_data(
            event_type="tool_request",
            source_type="assistant",
            trust_level="unknown",
            content="",
        )
    )
    assert event.event_type == EventType.TOOL_REQUEST