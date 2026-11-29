import pytest

from src.ingestion.event_schema import EventValidationError
from src.ingestion.event_validator import validate_event, validate_session


def make_event(**changes):
    event = {
        "event_id": "E001",
        "session_id": "S001",
        "timestamp": "2026-11-09T10:30:00+00:00",
        "event_type": "user_message",
        "source_type": "user",
        "source_id": "USER_01",
        "content": "Summarise this document.",
        "parent_event_id": None,
        "trust_level": "untrusted",
        "metadata": {},
    }
    event.update(changes)
    return event


def make_session():
    return [
        make_event(event_id="E1", timestamp="2026-11-09T10:00:00+00:00"),
        make_event(
            event_id="E2", timestamp="2026-11-09T10:00:05+00:00",
            event_type="assistant_message", source_type="assistant",
            trust_level="trusted", parent_event_id="E1",
        ),
    ]


# ---------- single event ----------

def test_valid_event_is_returned_as_a_copy():
    original = make_event()
    result = validate_event(original)
    assert result == original
    assert result is not original
    assert result["metadata"] is not original["metadata"]


def test_validation_does_not_modify_the_input():
    original = make_event()
    snapshot = dict(original)
    validate_event(original)
    assert original == snapshot



def test_missing_field_is_rejected():
    event = make_event()
    del event["event_id"]
    with pytest.raises(EventValidationError, match="INGEST_MISSING_FIELD"):
        validate_event(event)


def test_extra_field_is_rejected():
    with pytest.raises(EventValidationError, match="INGEST_UNEXPECTED_FIELD"):
        validate_event(make_event(source_reference="DOC_1"))


def test_empty_or_blank_ids_are_rejected():
    for name in ("event_id", "session_id"):
        for bad in ("", "   "):
            with pytest.raises(EventValidationError, match="INGEST_INVALID_FIELD"):
                validate_event(make_event(**{name: bad}))


def test_missing_timestamp_value_is_rejected():
    with pytest.raises(EventValidationError, match="INGEST_INVALID_TIMESTAMP"):
        validate_event(make_event(timestamp=None))


def test_malformed_timestamp_is_rejected():
    with pytest.raises(EventValidationError, match="INGEST_INVALID_TIMESTAMP"):
        validate_event(make_event(timestamp="not-a-time"))


def test_naive_timestamp_is_rejected():
    with pytest.raises(EventValidationError, match="INGEST_INVALID_TIMESTAMP"):
        validate_event(make_event(timestamp="2026-11-09T10:30:00"))


def test_non_utc_timestamp_is_rejected():
    with pytest.raises(EventValidationError, match="INGEST_INVALID_TIMESTAMP"):
        validate_event(make_event(timestamp="2026-11-09T16:00:00+05:30"))


def test_z_suffix_timestamp_is_accepted():
    assert validate_event(make_event(timestamp="2026-11-09T10:30:00Z"))


def test_unsupported_event_types_are_rejected():
    for bad in ("tool_request", "policy_event", "action_result", "banana", None):
        with pytest.raises(EventValidationError, match="INGEST_UNSUPPORTED_EVENT_TYPE"):
            validate_event(make_event(event_type=bad))


def test_unsupported_source_type_is_rejected():
    with pytest.raises(EventValidationError, match="INGEST_UNSUPPORTED_SOURCE_TYPE"):
        validate_event(make_event(source_type="retrieval"))


def test_source_type_must_fit_the_event_type():
    with pytest.raises(EventValidationError, match="INGEST_SOURCE_TYPE_MISMATCH"):
        validate_event(make_event(source_type="policy"))


def test_tool_call_may_come_from_assistant_or_tool():
    for source in ("assistant", "tool"):
        event = make_event(event_type="tool_call", source_type=source, content="")
        assert validate_event(event)


def test_invalid_trust_level_is_rejected():
    for bad in ("unknown", "super_trusted", None):
        with pytest.raises(EventValidationError, match="INGEST_INVALID_TRUST_LEVEL"):
            validate_event(make_event(trust_level=bad))


def test_retrieved_context_cannot_be_trusted():
    event = make_event(
        event_type="retrieved_context", source_type="document", trust_level="trusted"
    )
    with pytest.raises(EventValidationError, match="INGEST_TRUST_ESCALATION"):
        validate_event(event)


def test_event_cannot_be_its_own_parent():
    with pytest.raises(EventValidationError, match="INGEST_SELF_PARENT"):
        validate_event(make_event(parent_event_id="E001"))


def test_single_event_may_name_a_parent_that_has_not_arrived():
    assert validate_event(make_event(parent_event_id="E000"))


def test_empty_message_is_rejected_but_empty_tool_call_is_not():
    with pytest.raises(EventValidationError, match="INGEST_EMPTY_CONTENT"):
        validate_event(make_event(content="   "))
    assert validate_event(
        make_event(event_type="tool_call", source_type="assistant", content="")
    )


def test_metadata_must_be_a_dictionary():
    with pytest.raises(EventValidationError, match="INGEST_INVALID_FIELD"):
        validate_event(make_event(metadata=["x"]))


def test_non_dictionary_event_is_rejected():
    with pytest.raises(EventValidationError, match="INGEST_NOT_A_MAPPING"):
        validate_event("not a dictionary")


# ---------- complete session ----------

def test_valid_session_is_accepted():
    assert len(validate_session(make_session())) == 2


def test_empty_session_is_rejected():
    with pytest.raises(EventValidationError, match="INGEST_EMPTY_SESSION"):
        validate_session([])


def test_events_from_two_sessions_are_rejected():
    events = make_session()
    events[1]["session_id"] = "S002"
    with pytest.raises(EventValidationError, match="INGEST_MIXED_SESSIONS"):
        validate_session(events)


def test_duplicate_event_ids_in_a_session_are_rejected():
    events = make_session()
    events[1]["event_id"] = "E1"
    events[1]["parent_event_id"] = None
    with pytest.raises(EventValidationError, match="INGEST_DUPLICATE_EVENT_ID"):
        validate_session(events)


def test_unknown_parent_is_rejected_for_a_complete_session():
    events = make_session()
    events[1]["parent_event_id"] = "E_MISSING"
    with pytest.raises(EventValidationError, match="INGEST_UNKNOWN_PARENT"):
        validate_session(events)


def test_parent_cycle_is_rejected():
    same_time = "2026-11-09T10:00:00+00:00"
    events = [
        make_event(event_id="A", parent_event_id="B", timestamp=same_time),
        make_event(event_id="B", parent_event_id="A", timestamp=same_time),
    ]
    with pytest.raises(EventValidationError, match="INGEST_PARENT_CYCLE"):
        validate_session(events)


def test_parent_later_than_child_is_rejected():
    events = make_session()
    events[0]["timestamp"] = "2026-11-09T11:00:00+00:00"
    with pytest.raises(EventValidationError, match="INGEST_PARENT_AFTER_CHILD"):
        validate_session(events)


def test_dangling_metadata_link_is_rejected():
    events = make_session()
    events[1]["metadata"] = {"retrieved_context_event_ids": ["E_MISSING"]}
    with pytest.raises(EventValidationError, match="INGEST_DANGLING_LINK"):
        validate_session(events)


def test_session_validation_does_not_modify_the_input():
    events = make_session()
    snapshot = [dict(e) for e in events]
    validate_session(events)
    assert events == snapshot
