import pytest
from pydantic import ValidationError

from src.ingestion.event_schema import (
    InteractionEvent,
    EventType,
    SourceType,
    TrustLevel,
)


def make_event_data(**changes):
    """Build a valid event as a dictionary, then apply any changes."""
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


def test_valid_event_is_accepted():
    event = InteractionEvent(**make_event_data())
    assert event.event_id == "E001"
    assert event.event_type == EventType.USER_MESSAGE
    assert event.source_type == SourceType.USER
    assert event.trust_level == TrustLevel.UNTRUSTED


def test_empty_event_id_is_rejected():
    with pytest.raises(ValidationError):
        InteractionEvent(**make_event_data(event_id=""))


def test_missing_session_id_is_rejected():
    data = make_event_data()
    del data["session_id"]
    with pytest.raises(ValidationError):
        InteractionEvent(**data)


def test_unknown_event_type_is_rejected():
    with pytest.raises(ValidationError):
        InteractionEvent(**make_event_data(event_type="made_up_type"))


def test_unknown_trust_level_is_rejected():
    with pytest.raises(ValidationError):
        InteractionEvent(**make_event_data(trust_level="super_trusted"))


def test_each_event_gets_its_own_metadata_dictionary():
    event_a = InteractionEvent(**make_event_data(event_id="E001"))
    event_b = InteractionEvent(**make_event_data(event_id="E002"))
    event_a.metadata["note"] = "only for A"
    assert event_b.metadata == {}